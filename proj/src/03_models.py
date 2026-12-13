"""
Step 3 - Supervised models: (a) rating regression, (b) visit-mode classification.

Protocol
  * User-grouped split 70 / 15 / 15 (train / validation / test): no user appears in two splits.
  * Models compared on validation; final numbers reported on the untouched test set.
  * Attraction popularity / mean rating come from training rows only (out-of-fold inside train, to avoid target leakage).
  * 'History' features use only a user's earlier visits (no look-ahead).
  * Final deployment models are refit on all rows.
"""
import json, time, warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error, accuracy_score,
                             precision_recall_fscore_support, f1_score, confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
import features as ft
from common import CLEAN, MODELS, FIG, REPORTS, SEED, MODE_ORDER

warnings.filterwarnings("ignore")
t0 = time.time()
M = pd.read_csv(CLEAN / "master_transactions.csv", parse_dates=["VisitDate"])
M = ft.add_user_history(M)
M = ft.add_calendar(M)
M["has_history"] = (M["prev_visits"] > 0).astype(int)
for c in ft.HIST_COLS:                       # first visits: no history -> neutral fill
    M[c] = M[c].fillna(M["Rating"].mean() if c == "prev_avg_rating" else 0)
M["VisitModeName"] = pd.Categorical(M["VisitModeName"], MODE_ORDER)
M["y_mode"] = M["VisitModeName"].cat.codes

# ------------------------------------------------------------------ split
idx = np.arange(len(M))
gss = GroupShuffleSplit(1, test_size=.30, random_state=SEED)
tr_i, rest_i = next(gss.split(idx, groups=M["UserId"]))
rest = M.iloc[rest_i]
va_rel, te_rel = next(GroupShuffleSplit(1, test_size=.5, random_state=SEED).split(rest, groups=rest["UserId"]))
tr, va, te = M.iloc[tr_i].copy(), rest.iloc[va_rel].copy(), rest.iloc[te_rel].copy()
print(f"train {len(tr)}  val {len(va)}  test {len(te)}")
split_sizes = dict(train=len(tr), validation=len(va), test=len(te))

mix = ft.attraction_visitor_mix(tr)
tr, va, te = (ft.apply_visitor_mix(d, mix) for d in (tr, va, te))
VMIX = list(mix.columns)
stats = ft.attraction_stats(tr)
gm = tr["Rating"].mean()
tr = ft.apply_attraction_stats_oof(tr, stats, global_mean=gm)
va = ft.apply_attraction_stats(va, stats, global_mean=gm)
te = ft.apply_attraction_stats(te, stats, global_mean=gm)

# ------------------------------------------------------------------ feature sets
CAL = ["VisitMonth", "month_sin", "month_cos"]
ASTAT = ["AttractionPopularity", "AttractionAvgRating"]
HIST = ft.HIST_COLS + ["has_history"]
FS = {
    "regression": {
        "base": (CAL + ASTAT, ft.CAT_COLS + ["VisitModeName"]),
        "base+year": (CAL + ASTAT + ["VisitYear"], ft.CAT_COLS + ["VisitModeName"]),
        "base+history": (CAL + ASTAT + HIST, ft.CAT_COLS + ["VisitModeName"]),
    },
    "classification": {
        "cold-start": (CAL + ASTAT, ft.CAT_COLS),
        "cold-start+year": (CAL + ASTAT + ["VisitYear"], ft.CAT_COLS),
        "cold-start+visitor-mix": (CAL + ASTAT + VMIX, ft.CAT_COLS),
        "with-history": (CAL + ASTAT + HIST, ft.CAT_COLS),
    },
}

def pipe(model, fs, scale=False):
    num, cat = fs
    return Pipeline([("prep", ft.make_preprocessor(num, cat, scale=scale)), ("model", model)])

R = {}
# =================================================================== REGRESSION
def reg_metrics(y, p):
    mse = mean_squared_error(y, p)
    return dict(R2=r2_score(y, p), MSE=mse, RMSE=np.sqrt(mse), MAE=mean_absolute_error(y, p))

reg_models = {
    "Baseline (train mean)": lambda: DummyRegressor(),
    "Ridge Regression": lambda: Ridge(alpha=10),
    "Random Forest": lambda: RandomForestRegressor(200, min_samples_leaf=10, max_features=.4, n_jobs=-1, random_state=SEED),
    "XGBoost": lambda: XGBRegressor(n_estimators=400, learning_rate=.04, max_depth=5, subsample=.8, colsample_bytree=.6,
                                    min_child_weight=5, tree_method="hist", n_jobs=2, random_state=SEED),
    "LightGBM": lambda: LGBMRegressor(n_estimators=400, learning_rate=.04, num_leaves=31, min_child_samples=30,
                                      subsample=.8, subsample_freq=1, colsample_bytree=.6, n_jobs=2, random_state=SEED, verbose=-1),
}
fs = FS["regression"]["base"]
rows = []
fitted = {}
for name, mk in reg_models.items():
    p = pipe(mk(), fs, scale=(name == "Ridge Regression")).fit(tr, tr["Rating"])
    fitted[name] = p
    for split, d in (("validation", va), ("test", te)):
        m = reg_metrics(d["Rating"], np.clip(p.predict(d), 1, 5)); rows.append(dict(Model=name, Split=split, **m))
    print("reg", name, round(time.time() - t0), "s")
reg_tbl = pd.DataFrame(rows); reg_tbl.to_csv(REPORTS / "regression_model_comparison.csv", index=False)
best_reg = reg_tbl[(reg_tbl.Split == "validation") & (reg_tbl.Model != "Baseline (train mean)")].sort_values("RMSE").iloc[0]["Model"]
print(reg_tbl.round(4).to_string()); print("best regression (by validation RMSE):", best_reg)

# feature-set ablation with the best model
abl = []
for k, f_ in FS["regression"].items():
    mdl = pipe(reg_models[best_reg](), f_, scale=(best_reg == "Ridge Regression")).fit(tr, tr["Rating"])
    abl.append(dict(FeatureSet=k, **reg_metrics(va["Rating"], np.clip(mdl.predict(va), 1, 5)), split="validation"))
pd.DataFrame(abl).to_csv(REPORTS / "regression_feature_ablation.csv", index=False)
print(pd.DataFrame(abl).round(4))
R["regression"] = dict(best=best_reg, table=reg_tbl.to_dict("records"), ablation=abl)

# plots
bp = fitted[best_reg]; pr = np.clip(bp.predict(te), 1, 5)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cmp = reg_tbl[reg_tbl.Split == "test"].set_index("Model")
ax[0].barh(cmp.index, cmp["RMSE"], color="#257de0"); ax[0].set_title("Test RMSE by model (lower is better)")
for i, v in enumerate(cmp["RMSE"]): ax[0].text(v, i, f" {v:.3f}", va="center", fontsize=8)
ax[0].set_xlim(.8, cmp["RMSE"].max() * 1.05); ax[0].grid(axis="y", visible=False)
ax[1].boxplot([pr[te["Rating"].values == r] for r in range(1, 6)], tick_labels=range(1, 6)); ax[1].set_title(f"{best_reg}: predicted rating by actual rating (test)")
ax[1].set_xlabel("actual rating"); ax[1].set_ylabel("predicted")
plt.tight_layout(); plt.savefig(FIG / "13_regression_results.png", dpi=130); plt.close()

pi = permutation_importance(bp, te.sample(6000, random_state=1), te.sample(6000, random_state=1)["Rating"], n_repeats=3,
                            random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=1)
_used = set(FS["regression"]["base"][1]) | {c for c in FS["regression"]["base"][0] if c not in ("month_sin", "month_cos")}
imp = pd.Series(pi.importances_mean, index=bp.feature_names_in_); imp = imp[[c for c in imp.index if c in _used]].sort_values()
fig, ax = plt.subplots(figsize=(6.5, 4.2)); ax.barh(imp.index, imp.values, color="#257de0"); ax.grid(axis="y", visible=False)
ax.set_title("Regression: permutation importance (RMSE increase)"); plt.tight_layout(); plt.savefig(FIG / "14_regression_importance.png", dpi=130); plt.close()
R["regression"]["importance"] = imp.sort_values(ascending=False).round(4).to_dict()

# =================================================================== CLASSIFICATION
def cls_metrics(y, p):
    pw = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
    pm = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(Accuracy=accuracy_score(y, p), Precision_w=pw[0], Recall_w=pw[1], F1_w=pw[2], Precision_macro=pm[0],
                Recall_macro=pm[1], F1_macro=pm[2])

def fit_cls(p, X, y, name):
    """XGBoost has no class_weight option, so balanced sample weights are passed at fit time."""
    if name.startswith("XGBoost"):
        return p.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
    return p.fit(X, y)

def lgbm_plain(): return LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=31, min_child_samples=30, subsample=.8, subsample_freq=1,
                                         colsample_bytree=.6, n_jobs=2, random_state=SEED, verbose=-1)
def xgb_plain(): return XGBClassifier(n_estimators=300, learning_rate=.05, max_depth=5, subsample=.8, colsample_bytree=.6, min_child_weight=3,
                                      tree_method="hist", n_jobs=2, random_state=SEED, objective="multi:softprob")

def tune_class_scales(P, y):
    """Class-wise probability multipliers (coordinate ascent) maximising macro-F1 on VALIDATION data.
    Lets an un-weighted (well-calibrated) model still recognise rare classes."""
    w = np.ones(P.shape[1]); best = f1_score(y, (P * w).argmax(1), average="macro")
    for _ in range(3):
        for c in range(P.shape[1]):
            for f in [.5, .7, 1, 1.5, 2, 3, 4, 6, 8]:
                w2 = w.copy(); w2[c] *= f; sc = f1_score(y, (P * w2).argmax(1), average="macro")
                if sc > best + 1e-4: best, w = sc, w2
    return w / w.sum() * len(w)

# name -> (builder, kind). kind: plain | balanced (class/sample weights) | tuned (plain + validation-tuned class scales)
cls_models = {
    "Baseline (majority class)": (lambda: DummyClassifier(strategy="most_frequent"), "plain"),
    "Logistic Regression (balanced)": (lambda: LogisticRegression(C=.5, max_iter=400, class_weight="balanced"), "balanced"),
    "Random Forest (balanced)": (lambda: RandomForestClassifier(250, min_samples_leaf=5, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=SEED), "balanced"),
    "XGBoost (balanced)": (xgb_plain, "balanced"),
    "LightGBM (balanced)": (lambda: LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=30, subsample=.8, subsample_freq=1,
                                                    colsample_bytree=.6, class_weight="balanced", n_jobs=2, random_state=SEED, verbose=-1), "balanced"),
    "LightGBM (unweighted)": (lgbm_plain, "plain"),
    "XGBoost (unweighted + tuned thresholds)": (xgb_plain, "tuned"),
    "LightGBM (unweighted + tuned thresholds)": (lgbm_plain, "tuned"),
}

def fit_cls(name, fs_, scale=False):
    """Fit candidate `name` on train; returns (pipeline, class_scales)."""
    mk, kind = cls_models[name]
    p = pipe(mk(), fs_, scale=name.startswith("Logistic"))
    if kind == "balanced" and name.startswith("XGBoost"):
        p.fit(tr, tr["y_mode"], model__sample_weight=compute_sample_weight("balanced", tr["y_mode"]))
    else:
        p.fit(tr, tr["y_mode"])
    w = tune_class_scales(p.predict_proba(va), va["y_mode"]) if kind == "tuned" else np.ones(5)
    return p, w

def predict_cls(p, w, d): return (p.predict_proba(d) * w).argmax(1) if p.named_steps["model"].__class__.__name__ != "DummyClassifier" else p.predict(d)

fs = FS["classification"]["cold-start"]
rows, cfit = [], {}
for name in cls_models:
    p, w = fit_cls(name, fs); cfit[name] = (p, w)
    for split, d in (("validation", va), ("test", te)):
        rows.append(dict(Model=name, Split=split, **cls_metrics(d["y_mode"], predict_cls(p, w, d))))
    print("cls", name, round(time.time() - t0), "s")
cls_tbl = pd.DataFrame(rows); cls_tbl.to_csv(REPORTS / "classification_model_comparison.csv", index=False)
print(cls_tbl.round(4).to_string())
vcl = cls_tbl[(cls_tbl.Split == "validation") & (~cls_tbl.Model.str.startswith("Baseline"))]
best_cls = vcl.sort_values("F1_macro", ascending=False).iloc[0]["Model"]
print("best classifier (validation macro-F1):", best_cls)

# feature-set ablation
abl = []
for k, f_ in FS["classification"].items():
    mdl, w_ = fit_cls(best_cls, f_)
    abl.append(dict(FeatureSet=k, **cls_metrics(va["y_mode"], predict_cls(mdl, w_, va)), split="validation"))
pd.DataFrame(abl).to_csv(REPORTS / "classification_feature_ablation.csv", index=False)
print(pd.DataFrame(abl).round(4))
R["classification"] = dict(best=best_cls, table=cls_tbl.to_dict("records"), ablation=abl)

bc, bw = cfit[best_cls]; pte = predict_cls(bc, bw, te)
cm = confusion_matrix(te["y_mode"], pte, normalize="true")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
ax[0].imshow(cm, cmap="Blues", vmin=0, vmax=1); ax[0].grid(False)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels(MODE_ORDER, rotation=30); ax[0].set_yticks(range(5)); ax[0].set_yticklabels(MODE_ORDER)
for i in range(5):
    for j in range(5): ax[0].text(j, i, f"{cm[i,j]:.0%}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > .5 else "black")
ax[0].set_xlabel("predicted"); ax[0].set_ylabel("actual (row-normalised = recall)"); ax[0].set_title(f"{best_cls}: confusion matrix (test)")
c2 = cls_tbl[cls_tbl.Split == "test"].set_index("Model")[["Accuracy", "F1_w", "F1_macro"]]
c2.plot(kind="barh", ax=ax[1], color=["#257de0", "#f47230", "#00b894"], width=.75); ax[1].set_title("Test metrics by model"); ax[1].grid(axis="y", visible=False)
ax[1].legend(["Accuracy", "F1 weighted", "F1 macro"], fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig(FIG / "15_classification_results.png", dpi=130); plt.close()
R["classification"]["per_class_test"] = classification_report(te["y_mode"], pte, target_names=MODE_ORDER, output_dict=True, zero_division=0)
R["classification"]["confusion_row_norm"] = np.round(cm, 3).tolist()

from sklearn.metrics import make_scorer
_sc = make_scorer(lambda y, p: f1_score(y, p, average="macro"))
class _Wrap:   # minimal sklearn-compatible predictor applying the tuned class scales
    def __init__(s, p, w): s.p, s.w = p, w
    def fit(s, X, y=None): return s
    def predict(s, X): return (s.p.predict_proba(X) * s.w).argmax(1)
    def get_params(s, deep=True): return {}
    def __sklearn_is_fitted__(s): return True
pi = permutation_importance(_Wrap(bc, bw), te.sample(5000, random_state=1), te.sample(5000, random_state=1)["y_mode"], n_repeats=3,
                            random_state=SEED, scoring=lambda est, X, y: f1_score(y, est.predict(X), average="macro"), n_jobs=1)
_used = set(FS["classification"]["cold-start"][1]) | {c for c in FS["classification"]["cold-start"][0] if c not in ("month_sin", "month_cos")}
imp = pd.Series(pi.importances_mean, index=bc.feature_names_in_); imp = imp[[c for c in imp.index if c in _used]].sort_values()
fig, ax = plt.subplots(figsize=(6.5, 4.2)); ax.barh(imp.index, imp.values, color="#257de0"); ax.grid(axis="y", visible=False)
ax.set_title("Classification: permutation importance (macro-F1 drop)"); plt.tight_layout(); plt.savefig(FIG / "16_classification_importance.png", dpi=130); plt.close()
R["classification"]["importance"] = imp.sort_values(ascending=False).round(4).to_dict()

# =================================================================== refit on ALL data & save for the app
allM = ft.apply_attraction_stats_oof(M.copy(), ft.attraction_stats(M), global_mean=M["Rating"].mean())
stats_all = ft.attraction_stats(M)
reg_final = pipe(reg_models[best_reg](), FS["regression"]["base"], scale=(best_reg == "Ridge Regression")).fit(allM, allM["Rating"])
# classification: cold-start and with-history variants (same model family), class scales re-used from validation tuning
def refit_cls(fs_, w):
    mk, kind = cls_models[best_cls]; p = pipe(mk(), fs_, scale=best_cls.startswith("Logistic"))
    if kind == "balanced" and best_cls.startswith("XGBoost"):
        p.fit(allM, allM["y_mode"], model__sample_weight=compute_sample_weight("balanced", allM["y_mode"]))
    else: p.fit(allM, allM["y_mode"])
    return p
hist_model, hist_w = fit_cls(best_cls, FS["classification"]["with-history"])
hist_te = cls_metrics(te["y_mode"], predict_cls(hist_model, hist_w, te))
sub = {}
for h in (0, 1):
    k = (te["has_history"].values == h)
    sub[f"has_history={h}"] = dict(n=int(k.sum()), **cls_metrics(te["y_mode"][k], predict_cls(hist_model, hist_w, te)[k]))
R["classification"]["with_history_test"] = hist_te; R["classification"]["with_history_by_subgroup"] = sub
print("with-history test", hist_te, sub)
cls_final = refit_cls(FS["classification"]["cold-start"], bw)
cls_hist_final = refit_cls(FS["classification"]["with-history"], hist_w)
joblib.dump(dict(model=reg_final, name=best_reg, stats=stats_all, global_mean=float(M["Rating"].mean()),
                 features=FS["regression"]["base"]), MODELS / "rating_regressor.joblib", compress=3)
joblib.dump(dict(model=cls_final, name=best_cls, stats=stats_all, global_mean=float(M["Rating"].mean()), class_scales=bw,
                 classes=MODE_ORDER, features=FS["classification"]["cold-start"]), MODELS / "visit_mode_classifier.joblib", compress=3)
joblib.dump(dict(model=cls_hist_final, name=best_cls, stats=stats_all, global_mean=float(M["Rating"].mean()), class_scales=hist_w,
                 classes=MODE_ORDER, features=FS["classification"]["with-history"]), MODELS / "visit_mode_classifier_history.joblib", compress=3)
R["split_sizes"] = split_sizes
(REPORTS / "model_results.json").write_text(json.dumps(R, indent=2, default=float))
print("done", round(time.time() - t0), "s")
