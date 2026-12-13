"""
Step 4 - Recommendation system: build, tune and evaluate.

Protocol A (warm users)  : users with >=2 distinct rated attractions. One attraction per user is hidden;
                           the model ranks the attractions the user has not seen. Relevant = hidden item rated >= 4.
Protocol B (cold start)  : user-disjoint split; the test user is unknown (only continent / region / country and
                           visit mode are used) and the model ranks all attractions.
Metrics: RMSE / MAE (rating prediction), HitRate@5, Precision@5, Recall@5, MAP@5, NDCG@5.
With one hidden relevant item per user, MAP@5 equals MRR@5 and Recall@5 equals HitRate@5.
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import recsys as rs
from common import CLEAN, MODELS, FIG, REPORTS, SEED

K = 5
rng = np.random.default_rng(SEED)
M = pd.read_csv(CLEAN / "master_transactions.csv", parse_dates=["VisitDate"])
cat = pd.read_csv(CLEAN / "attractions_catalog.csv")
items = cat[cat.HasRatings].copy()
user_geo = M.drop_duplicates("UserId").set_index("UserId")[["UserContinent", "UserRegion", "UserCountry"]]

def rank_metrics(scores, relevant_idx, seen_mask, k=K):
    """scores: n x items; relevant_idx: column of the hidden relevant item per user; seen items are masked out."""
    sc = np.where(seen_mask, -np.inf, scores + 1e-9 * rng.standard_normal(scores.shape))   # random tie-break
    order = np.argsort(-sc, axis=1)[:, :k]
    hit = order == relevant_idx[:, None]
    anyhit = hit.any(1); rank = hit.argmax(1) + 1
    ap = np.where(anyhit, 1.0 / rank, 0); ndcg = np.where(anyhit, 1 / np.log2(rank + 1), 0)
    return dict(HitRate=anyhit.mean(), Precision=anyhit.mean() / k, Recall=anyhit.mean(), MAP=ap.mean(), NDCG=ndcg.mean())

# =============================================================== Protocol A: warm users
cnt = M.groupby("UserId").AttractionId.nunique()
warm = cnt[cnt >= 2].index.values
pair = M[M.UserId.isin(warm)].groupby(["UserId", "AttractionId"]).Rating.mean().reset_index()
hold = pair.groupby("UserId").sample(1, random_state=SEED)                    # one hidden attraction per user
hidden = set(zip(hold.UserId, hold.AttractionId))
is_hidden = np.array([(u, a) in hidden for u, a in zip(M.UserId, M.AttractionId)])
Ttrain = M[~is_hidden]
art = rs.build_artifacts(Ttrain, items)
item_ids = art["item_ids"]; col = {a: i for i, a in enumerate(item_ids)}
uid_row = {u: i for i, u in enumerate(art["user_ids"])}

hold = hold.copy(); hold["col"] = hold.AttractionId.map(col)
rows_idx = hold.UserId.map(uid_row).values
Xq, Bq = art["X"][rows_idx], art["B"][rows_idx]
print("warm eval users:", len(hold), " relevant (rating>=4):", int((hold.Rating >= 4).sum()))
mode_of = M.groupby(["UserId", "AttractionId"]).VisitModeName.first()   # for the optional mode-aware variant (not used for warm)

# component scores
ctxs = user_geo.loc[hold.UserId]
demo_cache = {}
def demo_row(c):
    key = (c.UserContinent, c.UserRegion, c.UserCountry)
    if key not in demo_cache:
        demo_cache[key] = rs.demo_quality(art, dict(continent=key[0], region=key[1], country=key[2]))
    return demo_cache[key]
DEMO = np.vstack([demo_row(r) for r in ctxs.itertuples()])
POP = np.tile(art["item_pop"], (len(hold), 1))
ICF_r = rs.item_cf(art, Xq, Bq, return_rating=True)               # explicit (rating prediction)
_, UCF_r = rs.user_cf(art, Xq, Bq, k=50, exclude_self_idx=rows_idx)
SVD_r = rs.svd_scores(art, Xq, Bq)
ICF_s = rs.item_cf_rank(art, Bq)                                   # implicit (ranking)
UCF_s = rs.user_cf_rank(art, Bq, k=50, exclude_self_idx=rows_idx)
SVD = rs.svd_rank(art, Bq); CONT = rs.content_scores(art, Xq, Bq)

# split warm users into validation (weight tuning) / test (reporting)
vi, ti = train_test_split(np.arange(len(hold)), test_size=.5, random_state=SEED)
rel = hold.Rating.values >= 4
def evalset(S, idx):
    idx = idx[rel[idx]]
    return rank_metrics(S[idx], hold.col.values[idx], Bq[idx])

# hybrid weight search on validation users
best, grid = None, []
for wd in [0, .5, 1, 1.5]:
    for wi in [0, .5, 1]:
        for wc in [0, .25, .5]:
            for ws in [0, .5]:
                if wd + wi + wc + ws == 0: continue
                w = dict(demo=wd, icf=wi, content=wc, svd=ws)
                H = rs.hybrid(art, Xq[vi], Bq[vi], DEMO[vi], w)
                m = rank_metrics(H[rel[vi]], hold.col.values[vi][rel[vi]], Bq[vi][rel[vi]])
                grid.append(dict(w, MAP=m["MAP"])); 
                if best is None or m["MAP"] > best[0]: best = (m["MAP"], w)
print("best hybrid weights (validation MAP@5):", best)
W = best[1]
HYB = rs.hybrid(art, Xq, Bq, DEMO, W)

methods = {"Random": np.zeros_like(POP), "Popularity": POP, "Demographic popularity+quality": DEMO,
           "Item-based CF": ICF_s, "User-based CF (k=50)": UCF_s, "SVD matrix factorisation (k=5)": SVD,
           "Content-based": CONT, "Hybrid (tuned)": HYB}
rankrows = []
for n, S in methods.items():
    rankrows.append(dict(Method=n, Protocol="Warm users (>=2 attractions)", n_users=int(rel[ti].sum()), **evalset(S, ti)))
# rating prediction (all hidden ratings, test half)
y = hold.Rating.values
gm = art["gm"]; im = art["item_mean"][hold.col.values]
def fill(r): return np.where(np.isnan(r), im, r)
pred = {"Global mean": np.full(len(y), gm), "Item mean": im,
        "Item-based CF": fill(ICF_r[np.arange(len(y)), hold.col.values]),
        "User-based CF (k=50)": fill(UCF_r[np.arange(len(y)), hold.col.values]),
        "SVD matrix factorisation (k=5)": np.clip(SVD_r[np.arange(len(y)), hold.col.values], 1, 5)}
pred["Blend (item mean + item CF + SVD)"] = (pred["Item mean"] + pred["Item-based CF"] + pred["SVD matrix factorisation (k=5)"]) / 3
rmse_rows = [dict(Method=n, RMSE=float(np.sqrt(np.mean((p[ti] - y[ti]) ** 2))), MAE=float(np.mean(np.abs(p[ti] - y[ti]))), n=len(ti)) for n, p in pred.items()]
print(pd.DataFrame(rmse_rows).round(4))

# =============================================================== Protocol B: cold start (user-disjoint)
users = M.UserId.unique()
tr_u, te_u = train_test_split(users, test_size=.2, random_state=SEED)
Mtr = M[M.UserId.isin(tr_u)]; Mte = M[M.UserId.isin(te_u)]
artB = rs.build_artifacts(Mtr, items)
colB = {a: i for i, a in enumerate(artB["item_ids"])}
probe = Mte[Mte.Rating >= 4].groupby("UserId").sample(1, random_state=SEED)            # one liked visit per test user
cB = probe.AttractionId.map(colB).values
def ctx_scores(mode_aware):
    out, cache = [], {}
    for r in probe.itertuples():
        key = (r.UserContinent, r.UserRegion, r.UserCountry, r.VisitModeName if mode_aware else None)
        if key not in cache:
            cache[key] = rs.demo_quality(artB, dict(continent=key[0], region=key[1], country=key[2]), mode=key[3])
        out.append(cache[key])
    return np.vstack(out)
noseen = np.zeros((len(probe), len(colB)), dtype=bool)
Pq = np.tile(artB["item_pop"], (len(probe), 1))
def demo_prob_only(mode_aware):
    out, cache = [], {}
    for r in probe.itertuples():
        key = (r.UserContinent, r.UserRegion, r.UserCountry, r.VisitModeName if mode_aware else None)
        if key not in cache: cache[key] = rs.demo_probs(artB, dict(continent=key[0], region=key[1], country=key[2]), mode=key[3])
        out.append(cache[key])
    return np.vstack(out)
cold = {"Random": np.zeros_like(Pq), "Popularity": Pq, "Demographic popularity": demo_prob_only(False),
        "Demographic popularity+quality": ctx_scores(False), "Demographic + visit-mode + quality": ctx_scores(True)}
for n, S in cold.items():
    rankrows.append(dict(Method=n, Protocol="Cold start (new user, demographics only)", n_users=len(probe),
                         **rank_metrics(S, cB, noseen)))
rank_tbl = pd.DataFrame(rankrows); rmse_tbl = pd.DataFrame(rmse_rows)
rank_tbl.to_csv(REPORTS / "recommender_ranking_metrics.csv", index=False); rmse_tbl.to_csv(REPORTS / "recommender_rating_metrics.csv", index=False)
print(rank_tbl.round(4).to_string())

# chart
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for a, proto in zip(ax, rank_tbl.Protocol.unique()):
    d = rank_tbl[rank_tbl.Protocol == proto].set_index("Method")[["HitRate", "MAP", "NDCG"]]
    d.plot(kind="barh", ax=a, color=["#257de0", "#f47230", "#00b894"], width=.75); a.set_title(proto + f" - @{K}"); a.grid(axis="y", visible=False); a.set_ylabel("")
plt.tight_layout(); plt.savefig(FIG / "17_recommender_results.png", dpi=130); plt.close()

# =============================================================== final artifacts on ALL data (for the app)
final = rs.build_artifacts(M, items)
final["hybrid_weights"] = W
joblib.dump(final, MODELS / "recommender.joblib", compress=3)
(REPORTS / "recommender_results.json").write_text(json.dumps(dict(
    hybrid_weights=W, ranking=rank_tbl.to_dict("records"), rating=rmse_rows,
    warm_users=int(len(hold)), cold_users=int(len(probe))), indent=2, default=float))
print("saved")
