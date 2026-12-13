"""
Step 2 - Exploratory data analysis. Saves PNG charts to reports/figures and key numbers to
reports/eda_findings.json (quoted in the report).
Palette: validated categorical order (blue, orange, aqua, yellow, magenta); sequential = single blue ramp.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from common import CLEAN, FIG, REPORTS, MODE_ORDER

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BLUE = "#257de0"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True,
                     "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold"})
M = pd.read_csv(CLEAN / "master_transactions.csv", parse_dates=["VisitDate"])
cat = pd.read_csv(CLEAN / "attractions_catalog.csv")
F = {}   # findings

def save(name):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png", bbox_inches="tight"); plt.close()

def hbar(ax, s, color=BLUE, fmt="{:,.0f}"):
    s = s.sort_values()
    ax.barh(s.index, s.values, color=color)
    for i, v in enumerate(s.values):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=8)
    ax.grid(axis="y", visible=False)

# 1. user geography ----------------------------------------------------------
users = M.drop_duplicates("UserId")
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
hbar(ax[0], users["UserContinent"].value_counts()); ax[0].set_title("Rated users by continent")
hbar(ax[1], users["UserRegion"].value_counts().head(10)); ax[1].set_title("Top 10 regions")
hbar(ax[2], users["UserCountry"].value_counts().head(10)); ax[2].set_title("Top 10 countries")
save("01_user_geography")
F["users_with_visits"] = len(users)
F["top_continent_share"] = users["UserContinent"].value_counts(normalize=True).round(3).to_dict()
F["top_countries"] = users["UserCountry"].value_counts().head(5).to_dict()

# 2. rating distribution -----------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
rc = M["Rating"].value_counts().sort_index()
ax[0].bar(rc.index, rc.values, color=BLUE); ax[0].set_title("Rating distribution"); ax[0].set_xlabel("Rating")
for x, v in rc.items(): ax[0].text(x, v, f"{v/len(M):.0%}", ha="center", va="bottom", fontsize=8)
ax[1].boxplot([M.loc[M.VisitModeName == m, "Rating"] for m in MODE_ORDER], tick_labels=MODE_ORDER)
ax[1].set_title("Rating by visit mode"); 
save("02_rating_distribution")
F["rating_mean"] = round(M.Rating.mean(), 3); F["rating_pct_4plus"] = round((M.Rating >= 4).mean(), 3)
F["rating_pct_1_2"] = round((M.Rating <= 2).mean(), 3)
kw = stats.kruskal(*[M.loc[M.VisitModeName == m, "Rating"] for m in MODE_ORDER])
F["kruskal_rating_by_mode_p"] = float(kw.pvalue)
F["rating_by_mode"] = M.groupby("VisitModeName").Rating.mean().round(3).to_dict()

# 3. attractions -------------------------------------------------------------
rated = M.groupby(["Attraction", "AttractionType", "AttractionCity"]).Rating.agg(["count", "mean"]).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(14, 7))
s = rated.set_index("Attraction")["count"].sort_values(); ax[0].barh(s.index, s.values, color=BLUE)
ax[0].set_title("Visits per attraction (popularity)"); ax[0].grid(axis="y", visible=False)
r2 = rated.set_index("Attraction")["mean"].reindex(s.index)
ax[1].barh(r2.index, r2.values, color=BLUE); ax[1].set_xlim(3.4, 4.8); ax[1].set_title("Average rating per attraction")
ax[1].grid(axis="y", visible=False); ax[1].set_yticklabels([])
for i, v in enumerate(r2.values): ax[1].text(v, i, f" {v:.2f}", va="center", fontsize=8)
save("03_attraction_popularity_rating")
F["top5_attractions_visits"] = rated.nlargest(5, "count")[["Attraction", "count"]].set_index("Attraction")["count"].to_dict()
F["top5_attractions_rating_min100"] = rated[rated["count"] >= 100].nlargest(5, "mean").set_index("Attraction")["mean"].round(3).to_dict()
F["bottom3_attractions_rating_min100"] = rated[rated["count"] >= 100].nsmallest(3, "mean").set_index("Attraction")["mean"].round(3).to_dict()

# 4. attraction types --------------------------------------------------------
ty = M.groupby("AttractionType").Rating.agg(["count", "mean"]).sort_values("count")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].barh(ty.index, ty["count"], color=BLUE); ax[0].set_title("Visits by attraction type"); ax[0].grid(axis="y", visible=False)
ty2 = ty["mean"]; ax[1].barh(ty2.index, ty2.values, color=BLUE); ax[1].set_xlim(3.4, 4.8)
ax[1].set_title("Average rating by attraction type"); ax[1].set_yticklabels([]); ax[1].grid(axis="y", visible=False)
for i, v in enumerate(ty2.values): ax[1].text(v, i, f" {v:.2f}", va="center", fontsize=8)
save("04_attraction_types")
F["type_visits"] = ty["count"].sort_values(ascending=False).to_dict()
F["type_rating"] = ty["mean"].round(3).sort_values(ascending=False).to_dict()
F["kruskal_rating_by_type_p"] = float(stats.kruskal(*[g.Rating.values for _, g in M.groupby("AttractionType")]).pvalue)

# 5. visit mode vs demographics ---------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
mc = M["VisitModeName"].value_counts().reindex(MODE_ORDER)
ax[0].bar(mc.index, mc.values, color=CAT)
for i, v in enumerate(mc.values): ax[0].text(i, v, f"{v/len(M):.1%}", ha="center", va="bottom", fontsize=8)
ax[0].set_title("Visit mode distribution (class imbalance)")
ct = pd.crosstab(M["UserContinent"], M["VisitModeName"], normalize="index")[MODE_ORDER]
im = ax[1].imshow(ct.values, cmap="Blues", aspect="auto")
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(MODE_ORDER); ax[1].set_yticks(range(len(ct))); ax[1].set_yticklabels(ct.index)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        ax[1].text(j, i, f"{ct.values[i,j]:.0%}", ha="center", va="center", fontsize=8,
                   color="white" if ct.values[i, j] > .35 else "black")
ax[1].set_title("Visit mode mix by user continent (row %)"); ax[1].grid(False)
save("05_visit_mode_vs_continent")
def cramers_v(a, b):
    t = pd.crosstab(a, b); chi2, p, dof, _ = stats.chi2_contingency(t)
    return float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))), float(p)
for col in ["UserContinent", "UserRegion", "UserCountry", "AttractionType", "AttractionCity", "VisitMonth", "VisitYear"]:
    v, p = cramers_v(M[col], M["VisitModeName"]); F[f"cramersV_mode_vs_{col}"] = round(v, 4); F[f"chi2_p_mode_vs_{col}"] = p
F["mode_mix_by_continent"] = ct.round(3).to_dict("index")

# 6. attraction city / type x mode ------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ct2 = pd.crosstab(M["AttractionCity"], M["VisitModeName"], normalize="index")[MODE_ORDER]
ct2.plot(kind="bar", stacked=True, ax=ax[0], color=CAT, width=.7, edgecolor="white"); ax[0].set_title("Visit mode mix by destination")
ax[0].legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.15)); ax[0].set_xlabel(""); ax[0].tick_params(axis="x", rotation=0)
ct3 = pd.crosstab(M["AttractionType"], M["VisitModeName"], normalize="index")[MODE_ORDER]
ct3.plot(kind="barh", stacked=True, ax=ax[1], color=CAT, width=.7, edgecolor="white", legend=False); ax[1].set_title("Visit mode mix by attraction type")
ax[1].set_ylabel("")
save("06_mode_by_destination_type")
F["mode_mix_by_type"] = ct3.round(3).to_dict("index")
F["mode_mix_by_destination"] = ct2.round(3).to_dict("index")

# 7. time trends -------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
yr = M.groupby("VisitYear").size(); ax[0].plot(yr.index, yr.values, color=BLUE, lw=2, marker="o", ms=5)
ax[0].set_title("Visits per year"); ax[0].set_xticks(yr.index); ax[0].tick_params(axis="x", rotation=45)
ax[0].annotate("2020: COVID-19 collapse", (2020, yr[2020]), xytext=(2017.3, 2500), arrowprops=dict(arrowstyle="->"), fontsize=8)
mo = M.groupby("VisitMonth").size(); ax[1].bar(mo.index, mo.values, color=BLUE); ax[1].set_title("Seasonality: visits by month"); ax[1].set_xticks(range(1, 13))
ar = M.groupby("VisitYear").Rating.mean(); ax[2].plot(ar.index, ar.values, color=CAT[1], lw=2, marker="o", ms=5); ax[2].set_title("Average rating per year")
ax[2].set_xticks(ar.index); ax[2].tick_params(axis="x", rotation=45)
save("07_time_trends")
F["visits_per_year"] = yr.to_dict(); F["peak_months"] = mo.nlargest(3).to_dict(); F["low_months"] = mo.nsmallest(3).to_dict()
F["rating_by_year"] = ar.round(3).to_dict()

# 8. origin vs destination ---------------------------------------------------
top_c = M["UserCountry"].value_counts().head(8).index
od = pd.crosstab(M["UserCountry"].where(M["UserCountry"].isin(top_c), "Other"), M["AttractionCity"])
od = od.loc[od.sum(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(8, 4.6))
od.plot(kind="barh", stacked=True, ax=ax, color=CAT[:3], width=.7, edgecolor="white"); ax.set_title("Where do visitors come from? (by destination)")
ax.set_ylabel(""); ax.legend(title="Destination", fontsize=8); ax.grid(axis="y", visible=False)
save("08_origin_by_destination")
F["destination_visits"] = M["AttractionCity"].value_counts().to_dict()

# 9. engagement + outliers ---------------------------------------------------
uv = M.groupby("UserId").agg(n=("Rating", "size"), avg=("Rating", "mean"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
vc = uv["n"].clip(upper=10).value_counts().sort_index(); ax[0].bar(vc.index, vc.values, color=BLUE)
ax[0].set_title("Visits per user (10 = 10 or more)"); ax[0].set_xticks(range(1, 11))
ax[1].scatter(uv["n"], uv["avg"], s=6, alpha=.3, color=BLUE); ax[1].set_xscale("log"); ax[1].set_title("User avg rating vs number of visits")
ax[1].set_xlabel("visits (log)")
save("09_user_engagement")
q1, q3 = uv.n.quantile([.25, .75]); iqr_hi = q3 + 3 * (q3 - q1)
F["users_single_visit_pct"] = round((uv.n == 1).mean(), 3); F["max_visits_user"] = int(uv.n.max())
F["heavy_users_outliers_gt"] = float(iqr_hi); F["heavy_users_count"] = int((uv.n > iqr_hi).sum())
F["heavy_user_share_of_visits"] = round(uv[uv.n > iqr_hi].n.sum() / len(M), 3)
F["users_with_2plus_attractions"] = int((M.groupby("UserId").AttractionId.nunique() >= 2).sum())

# 10. correlations -----------------------------------------------------------
num = M[["VisitYear", "VisitMonth", "VisitMode", "Rating"]].copy()
num["UserVisitCount"] = M.groupby("UserId")["Rating"].transform("size")
num["AttractionPopularity"] = M.groupby("AttractionId")["Rating"].transform("size")
num["AttractionAvgRating"] = M.groupby("AttractionId")["Rating"].transform("mean")
cm = num.corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.4, 5.2)); ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=40, ha="right"); ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.columns)
for i in range(len(cm)):
    for j in range(len(cm)): ax.text(j, i, f"{cm.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_title("Spearman correlation"); save("10_correlation")
F["spearman_with_rating"] = cm["Rating"].round(3).to_dict()

# 11. rating by continent + top attractions per destination -----------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
rc2 = M.groupby("UserContinent").Rating.mean().sort_values(); ax[0].barh(rc2.index, rc2.values, color=BLUE); ax[0].set_xlim(3.8, 4.5)
ax[0].set_title("Average rating by user continent"); ax[0].grid(axis="y", visible=False)
for i, v in enumerate(rc2.values): ax[0].text(v, i, f" {v:.2f}", va="center", fontsize=8)
rr = M.groupby("UserRegion").Rating.agg(["mean", "count"]); rr = rr[rr["count"] >= 300]["mean"].sort_values().tail(10)
ax[1].barh(rr.index, rr.values, color=BLUE); ax[1].set_xlim(3.8, 4.5); ax[1].set_title("Avg rating by region (n>=300)"); ax[1].grid(axis="y", visible=False)
save("11_rating_by_geography")
F["rating_by_continent"] = M.groupby("UserContinent").Rating.mean().round(3).to_dict()
F["kruskal_rating_by_continent_p"] = float(stats.kruskal(*[g.Rating.values for _, g in M.groupby("UserContinent")]).pvalue)

# 12. user segments (behavioural clusters on user profile) -------------------
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
ug = M.groupby("UserId").agg(visits=("Rating", "size"), avg_rating=("Rating", "mean"),
                              n_attr=("AttractionId", "nunique"), n_types=("AttractionType", "nunique"))
for m in MODE_ORDER: ug[f"share_{m}"] = M[M.VisitModeName == m].groupby("UserId").size().reindex(ug.index).fillna(0) / ug["visits"]
Z = StandardScaler().fit_transform(ug)
km = KMeans(4, n_init=10, random_state=42).fit(Z); ug["segment"] = km.labels_
prof = ug.groupby("segment").mean().round(2); prof["users"] = ug.groupby("segment").size()
def name(r):
    if r.visits >= 3: return "Explorers (repeat, many attractions)"
    top = r[[f"share_{m}" for m in MODE_ORDER]].idxmax().replace("share_", "")
    return f"{top}-led" + (" high-raters" if r.avg_rating >= 4.6 else (" critical raters" if r.avg_rating < 3.8 else ""))
prof["label"] = prof.apply(name, axis=1)
ug["SegmentLabel"] = ug["segment"].map(prof["label"])
ug.reset_index().to_csv(CLEAN / "user_segments.csv", index=False)
prof.to_csv(REPORTS / "user_segments_profile.csv")
F["segments"] = prof.reset_index().to_dict("records")
sc = ug["SegmentLabel"].value_counts()
fig, ax = plt.subplots(figsize=(7.5, 3.6)); hbar(ax, sc, color=BLUE); ax.set_title("User segments (K-Means, k=4) - users per segment")
save("12_user_segments")

# 13. user-level profile table (aggregated features per traveller) --------------
prof_u = M.groupby("UserId").agg(UserContinent=("UserContinent", "first"), UserRegion=("UserRegion", "first"),
                                  UserCountry=("UserCountry", "first"), total_visits=("Rating", "size"),
                                  avg_rating=("Rating", "mean"), rating_std=("Rating", "std"),
                                  n_attractions=("AttractionId", "nunique"), n_attraction_types=("AttractionType", "nunique"),
                                  first_year=("VisitYear", "min"), last_year=("VisitYear", "max"))
for m in MODE_ORDER:
    sub = M[M.VisitModeName == m].groupby("UserId")
    prof_u[f"visits_{m}"] = sub.size().reindex(prof_u.index).fillna(0).astype(int)
    prof_u[f"avg_rating_{m}"] = sub.Rating.mean().reindex(prof_u.index).round(3)      # NaN = never travelled in that mode
prof_u["main_mode"] = prof_u[[f"visits_{m}" for m in MODE_ORDER]].idxmax(axis=1).str.replace("visits_", "")
prof_u["favourite_type"] = M.groupby("UserId").AttractionType.agg(lambda x: x.value_counts().index[0])
prof_u = prof_u.join(ug[["SegmentLabel"]]).round(3)
prof_u.reset_index().to_csv(CLEAN / "user_profiles.csv", index=False)
F["user_profile_rows"] = len(prof_u)

(REPORTS / "eda_findings.json").write_text(json.dumps(F, indent=2, default=str))
print(json.dumps(F, indent=1, default=str)[:6000])
