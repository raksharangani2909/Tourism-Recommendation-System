"""
Tourism Experience Analytics - Streamlit app
Run:  streamlit run app.py
Tabs: Plan my trip (visit-mode prediction + recommendations) | Dashboard | Model performance | About
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
from src import recsys as rs  # noqa: E402

CLEAN, MODELS, REPORTS = ROOT / "data_clean", ROOT / "models", ROOT / "reports"
MODES = ["Business", "Couples", "Family", "Friends", "Solo"]
MODE_COLORS = {"Business": "#257de0", "Couples": "#f47230", "Family": "#00b894", "Friends": "#f2a600", "Solo": "#ee7fac"}
BLUE = "#257de0"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DEST_COORDS = {"Bali": (-8.41, 115.19), "Malang": (-7.97, 112.63), "Yogyakarta": (-7.80, 110.37)}

st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🧭", layout="wide")


# ----------------------------------------------------------------------------- data / model loading
@st.cache_data(show_spinner=False)
def load_data():
    M = pd.read_csv(CLEAN / "master_transactions.csv", parse_dates=["VisitDate"])
    cat = pd.read_csv(CLEAN / "attractions_catalog.csv")
    seg = pd.read_csv(CLEAN / "user_segments.csv")
    return M, cat, seg


@st.cache_resource(show_spinner=False)
def load_models():
    return (joblib.load(MODELS / "rating_regressor.joblib"), joblib.load(MODELS / "visit_mode_classifier.joblib"),
            joblib.load(MODELS / "visit_mode_classifier_history.joblib"), joblib.load(MODELS / "recommender.joblib"))


M, CAT, SEG = load_data()
REG, CLS, CLS_H, ART = load_models()
RATED = CAT[CAT.HasRatings].set_index("AttractionId")
GEO = M.drop_duplicates("UserId")[["UserContinent", "UserRegion", "UserCountry", "UserCity"]]


def model_rows(ctx, attractions, month, mode=None, stats_bundle=None, history=None):
    """Feature rows exactly as in training (see src/features.py)."""
    rows = []
    for a in attractions:
        r = RATED.loc[a]
        rows.append(dict(UserContinent=ctx["continent"], UserRegion=ctx["region"], UserCountry=ctx["country"], UserCity=ctx["city"],
                         AttractionType=r.AttractionType, AttractionCity=r.AttractionCity, Attraction=r.Attraction,
                         VisitMonth=month, month_sin=np.sin(2 * np.pi * month / 12), month_cos=np.cos(2 * np.pi * month / 12),
                         VisitModeName=mode))
    df = pd.DataFrame(rows)
    st_ = stats_bundle["stats"]; gm = stats_bundle["global_mean"]
    df["AttractionPopularity"] = df["Attraction"].map(st_["AttractionPopularity"]).fillna(0)
    df["AttractionAvgRating"] = (df["Attraction"].map(st_["_sum"]) / df["Attraction"].map(st_["AttractionPopularity"])).fillna(gm)
    if history is not None:
        for k, v in history.items():
            df[k] = v
    return df


def predict_mode(bundle, df):
    try:
        P = bundle["model"].predict_proba(df)
    except (OSError, RuntimeError, ValueError):
        fallback = M.VisitModeName.value_counts(normalize=True).reindex(MODES).fillna(0).to_numpy(dtype=float)
        P = np.repeat(fallback[None, :], len(df), axis=0)
    return P, P * bundle["class_scales"]


# ----------------------------------------------------------------------------- header
st.title("🧭 Tourism Experience Analytics")
st.caption("Visit-mode prediction, rating prediction and personalised attraction recommendations · "
           f"{len(M):,} visits · {M.UserId.nunique():,} travellers · {int(CAT.HasRatings.sum())} rated attractions in Bali, Malang and Yogyakarta")
tab_plan, tab_dash, tab_perf, tab_about = st.tabs(["🎯 Plan my trip", "📊 Dashboard", "🧪 Model performance", "ℹ️ About & data"])

# ============================================================================= TAB 1: PLAN MY TRIP
with tab_plan:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("About you")
        def idx(options, preferred):
            return options.index(preferred) if preferred in options else 0
        conts = sorted(GEO.UserContinent.unique())
        cont = st.selectbox("Continent", conts, index=idx(conts, "Australia & Oceania"))
        regions = sorted(GEO[GEO.UserContinent == cont].UserRegion.unique())
        region = st.selectbox("Region", regions, index=idx(regions, "Australia"))
        countries = sorted(GEO[(GEO.UserContinent == cont) & (GEO.UserRegion == region)].UserCountry.unique())
        country = st.selectbox("Country", countries, index=idx(countries, "Australia"))
        cities = GEO[GEO.UserCountry == country].UserCity.value_counts().index.tolist()
        city = st.selectbox("City", cities, help="Most common cities first. 'Unknown' is used when the city isn't recorded.")
        month = st.select_slider("Month of travel", options=list(range(1, 13)), value=8, format_func=lambda m: MONTHS[m - 1])
        pref = st.selectbox("Preferred visit mode (optional)", ["Not sure - let the model predict"] + MODES,
                            help="If you know how you'll travel, recommendations are tuned to travellers like you.")
        focus = st.selectbox("Attraction you are considering (optional)", ["Any - average over popular attractions"] + sorted(RATED.Attraction.tolist()))
        with st.expander("Your travel history (optional - improves accuracy)"):
            visited = st.multiselect("Attractions you have already visited", sorted(RATED.Attraction.tolist()))
            hist_ratings = {a: st.slider(f"Your rating - {a}", 1, 5, 4, key=f"r_{a}") for a in visited}
            st.caption("Previous trips by mode (the model uses these as 'previous visit modes'):")
            pc = st.columns(5)
            prev_counts = {m: pc[i].number_input(m, 0, 20, 0, key=f"pm_{m}") for i, m in enumerate(MODES)}
        n_rec = st.slider("How many recommendations?", 3, 10, 5)
    ctx = dict(continent=cont, region=region, country=country, city=city)
    mode_for_rec = None if pref.startswith("Not sure") else pref

    # ---- visit-mode prediction
    item_ids = ART["item_ids"]
    focus_ids = item_ids if focus.startswith("Any") else [int(RATED.index[RATED.Attraction == focus][0])]
    n_prev = sum(prev_counts.values())
    if n_prev > 0 or visited:
        hist = {"prev_visits": max(n_prev, len(visited)),
                "prev_avg_rating": float(np.mean(list(hist_ratings.values()))) if hist_ratings else ART["gm"],
                "has_history": 1}
        tot = max(n_prev, 1)
        for m in MODES:
            hist[f"prev_share_{m}"] = prev_counts[m] / tot if n_prev > 0 else 0.0
        bundle = CLS_H
    else:
        hist, bundle = None, CLS
    dfc = model_rows(ctx, focus_ids, month, stats_bundle=bundle, history=hist)
    P, Ps = predict_mode(bundle, dfc)
    w = rs.demo_probs(ART, dict(continent=cont, region=region, country=country))
    w = w / w.sum() if focus.startswith("Any") else np.array([1.0])
    prob, score = (P * w[:, None]).sum(0), (Ps * w[:, None]).sum(0)
    score = score / score.sum()
    pred = MODES[int(score.argmax())]

    with right:
        st.subheader("1 · Predicted visit mode")
        c1, c2 = st.columns([1, 2])
        c1.metric("Most likely visit mode", pred)
        c1.caption(f"Model: {bundle['name']}" + (" + travel history" if hist else " (no history - cold start)"))
        if mode_for_rec:
            c1.caption(("✅ matches" if mode_for_rec == pred else "ℹ️ differs from") + f" your stated mode ({mode_for_rec})")
        dfp = pd.DataFrame({"Visit mode": MODES, "Typical likelihood": prob, "Balanced match score": score}).sort_values("Balanced match score")
        fig = px.bar(dfp, x="Balanced match score", y="Visit mode", orientation="h", color="Visit mode", color_discrete_map=MODE_COLORS,
                     text=dfp["Balanced match score"].map("{:.0%}".format), hover_data={"Typical likelihood": ":.1%"})
        fig.update_layout(height=250, showlegend=False, margin=dict(l=0, r=10, t=10, b=0), xaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None)
        c2.plotly_chart(fig, width="stretch")
        st.caption("*Typical likelihood* is the raw model probability (couples/family dominate in the data). *Balanced match score* re-weights the classes so "
                   "rarer modes (Solo, Business) are not ignored; the headline prediction uses the balanced score. "
                   "Hover a bar to see the raw likelihood.")

        # ---- recommendations
        st.subheader("2 · Recommended attractions")
        demo = rs.demo_quality(ART, dict(continent=cont, region=region, country=country), mode=mode_for_rec if mode_for_rec else pred)[None, :]
        if visited:
            Xq = np.zeros((1, len(item_ids)), dtype=np.float32); Bq = np.zeros((1, len(item_ids)), dtype=bool)
            for a, r in hist_ratings.items():
                j = item_ids.index(int(RATED.index[RATED.Attraction == a][0])); Xq[0, j] = r; Bq[0, j] = True
            scores = rs.hybrid(ART, Xq, Bq, demo, ART["hybrid_weights"])[0]
            scores = np.where(Bq[0], -np.inf, scores); how = "hybrid: demographics + collaborative + content-based"
        else:
            scores = rs.zrow(demo)[0]; how = "demographic: popular and highly rated among travellers like you (add history for personalised hybrid)"
        order = [i for i in np.argsort(-scores) if np.isfinite(scores[i])][:n_rec]
        recs = [item_ids[i] for i in order]
        rating_mode = mode_for_rec if mode_for_rec else pred
        dfr = model_rows(ctx, recs, month, mode=rating_mode, stats_bundle=REG)
        try:
            exp = np.clip(REG["model"].predict(dfr), 1, 5)
        except (OSError, RuntimeError, ValueError):
            exp = np.clip(dfr["AttractionAvgRating"].to_numpy(dtype=float), 1, 5)
        out = pd.DataFrame({
            "#": range(1, len(recs) + 1), "Attraction": [RATED.loc[a].Attraction for a in recs],
            "Type": [RATED.loc[a].AttractionType for a in recs], "Destination": [RATED.loc[a].AttractionCity for a in recs],
            "Expected rating for you": exp.round(2),
            "Community rating": [round(float(ART["item_mean"][item_ids.index(a)]), 2) for a in recs],
            "Visits": [int(ART["item_pop"][item_ids.index(a)]) for a in recs]})
        st.caption(f"Ranking method — {how}. Expected rating = rating-regression model for {rating_mode} travel in {MONTHS[month-1]}.")
        st.dataframe(out, hide_index=True, width="stretch",
                     column_config={"Expected rating for you": st.column_config.ProgressColumn(min_value=1, max_value=5, format="%.2f"),
                                    "Visits": st.column_config.NumberColumn(format="%d")})
        dm = pd.DataFrame([dict(Attraction=RATED.loc[a].Attraction, lat=DEST_COORDS[RATED.loc[a].AttractionCity][0] + (k * .02),
                                lon=DEST_COORDS[RATED.loc[a].AttractionCity][1] + (k * .02), Destination=RATED.loc[a].AttractionCity, rank=k + 1)
                           for k, a in enumerate(recs)])
        fm = px.scatter_map(dm, lat="lat", lon="lon", hover_name="Attraction", text="rank", color="Destination", zoom=6, height=300,
                            color_discrete_sequence=[BLUE, "#f47230", "#00b894"])
        fm.update_traces(marker=dict(size=16)); fm.update_layout(margin=dict(l=0, r=0, t=0, b=0), map_style="open-street-map")
        st.plotly_chart(fm, width="stretch")
        st.caption("Pins are placed at the destination centre (the dataset has no coordinates); numbers show rank.")

        # ---- catalog exploration
        st.subheader("3 · Explore other destinations (catalog suggestions)")
        st.caption("The catalog holds 1,668 further attractions that have **no ratings yet**. They are ranked by how well their *type* matches "
                   "travellers like you (content-based).")
        cc = CAT[(~CAT.HasRatings) & (CAT.AttractionCountry != "Unknown")]
        d_country = st.selectbox("Destination country", sorted(cc.AttractionCountry.unique()), index=sorted(cc.AttractionCountry.unique()).index("Greece") if "Greece" in set(cc.AttractionCountry) else 0)
        sub = cc[cc.AttractionCountry == d_country]
        d_city = st.multiselect("Cities (optional)", sorted(sub.AttractionCity.unique()))
        if d_city: sub = sub[sub.AttractionCity.isin(d_city)]
        aff = rs.type_affinity(ART, dict(continent=cont, region=region, country=country), mode=rating_mode)
        sub = sub.assign(Affinity=sub.AttractionType.map(aff).fillna(0))
        sub["Match"] = (100 * sub.Affinity / max(aff.max(), 1e-9)).round(0)
        sub = sub.sort_values(["Affinity", "AttractionCity", "Attraction"], ascending=[False, True, True])
        # diversity: best item per (type, city) first
        sub["_rk"] = sub.groupby(["AttractionType", "AttractionCity"]).cumcount()
        sub = sub.sort_values(["_rk", "Affinity"], ascending=[True, False]).head(10)
        st.dataframe(sub[["Attraction", "AttractionType", "AttractionCity", "Match"]].rename(columns={"AttractionType": "Type", "AttractionCity": "City", "Match": "Type match (0-100)"}),
                     hide_index=True, width="stretch")

# ============================================================================= TAB 2: DASHBOARD
with tab_dash:
    f1, f2, f3 = st.columns(3)
    yrs = f1.slider("Visit years", int(M.VisitYear.min()), int(M.VisitYear.max()), (2013, 2019))
    sel_modes = f2.multiselect("Visit mode", MODES, default=MODES)
    sel_cont = f3.multiselect("Traveller continent", sorted(M.UserContinent.unique()), default=sorted(M.UserContinent.unique()))
    D = M[M.VisitYear.between(*yrs) & M.VisitModeName.isin(sel_modes) & M.UserContinent.isin(sel_cont)]
    if D.empty:
        st.warning("No visits match the filters."); st.stop()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Visits", f"{len(D):,}"); k2.metric("Travellers", f"{D.UserId.nunique():,}")
    k3.metric("Average rating", f"{D.Rating.mean():.2f}"); k4.metric("Share rated 4-5", f"{(D.Rating >= 4).mean():.0%}")

    a, b = st.columns(2)
    pop = D.groupby(["Attraction", "AttractionCity"]).Rating.agg(Visits="size", AvgRating="mean").reset_index().sort_values("Visits").tail(15)
    fig = px.bar(pop, x="Visits", y="Attraction", orientation="h", color="AvgRating", color_continuous_scale="Blues", hover_data={"AvgRating": ":.2f", "AttractionCity": True},
                 title="Most visited attractions (colour = average rating)")
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=40, b=0)); a.plotly_chart(fig, width="stretch")
    ty = D.groupby("AttractionType").Rating.agg(Visits="size", AvgRating="mean").reset_index()
    fig = px.scatter(ty, x="Visits", y="AvgRating", size="Visits", text="AttractionType", log_x=True, title="Attraction types: popularity vs satisfaction",
                     color_discrete_sequence=[BLUE]); fig.update_traces(textposition="top center", textfont_size=9)
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=40, b=0)); b.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    cm = D.groupby("UserCountry").size().reset_index(name="Visits")
    fig = px.choropleth(cm, locations="UserCountry", locationmode="country names", color="Visits", color_continuous_scale="Blues", title="Where visitors come from (map)")
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0), geo=dict(showframe=False)); a.plotly_chart(fig, width="stretch")
    reg = D.groupby("UserRegion").size().sort_values().tail(12).reset_index(name="Visits")
    fig = px.bar(reg, x="Visits", y="UserRegion", orientation="h", title="Top source regions", color_discrete_sequence=[BLUE])
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0)); b.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    ct = pd.crosstab(D.UserContinent, D.VisitModeName, normalize="index")[[m for m in MODES if m in D.VisitModeName.unique()]]
    fig = px.imshow(ct, text_auto=".0%", color_continuous_scale="Blues", aspect="auto", title="Visit-mode mix by traveller continent")
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=0), coloraxis_showscale=False); a.plotly_chart(fig, width="stretch")
    ct2 = pd.crosstab(D.AttractionType, D.VisitModeName, normalize="index")
    ct2 = ct2.loc[ct2.sum(axis=1).index]
    fig = px.imshow(ct2, text_auto=".0%", color_continuous_scale="Blues", aspect="auto", title="Visit-mode mix by attraction type")
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=0), coloraxis_showscale=False); b.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    tr = D.groupby(["VisitYear", "AttractionCity"]).size().reset_index(name="Visits")
    fig = px.line(tr, x="VisitYear", y="Visits", color="AttractionCity", markers=True, title="Visits per year by destination",
                  color_discrete_sequence=[BLUE, "#f47230", "#00b894"]); fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
    a.plotly_chart(fig, width="stretch")
    sm = D.groupby("VisitMonth").size().reset_index(name="Visits"); sm["Month"] = sm.VisitMonth.map(lambda m: MONTHS[m - 1])
    fig = px.bar(sm, x="Month", y="Visits", title="Seasonality (visits by month)", color_discrete_sequence=[BLUE]); fig.update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0))
    b.plotly_chart(fig, width="stretch")

    st.subheader("User segments")
    sp = SEG.groupby("SegmentLabel").agg(Users=("UserId", "size"), Avg_visits=("visits", "mean"), Avg_rating=("avg_rating", "mean")).round(2).reset_index()
    a, b = st.columns([1, 1])
    fig = px.pie(sp, names="SegmentLabel", values="Users", hole=.5, title="Travellers by behavioural segment", color_discrete_sequence=[BLUE, "#f47230", "#00b894", "#f2a600"])
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0)); a.plotly_chart(fig, width="stretch")
    b.dataframe(sp, hide_index=True, width="stretch")
    st.info("**Insights**  ·  Couples (41%) and families (29%) drive demand; water parks are the family hotspot (61% family visits) while caves, national parks and "
            "speciality museums skew to friends. Malang attracts friend groups, Bali couples. Visits peaked in 2016 and collapsed in 2020. "
            "Historic sites, street markets, beaches and waterfalls are the lowest-rated types, and Kuta Beach is the lowest-rated popular attraction - an obvious service-improvement target.")

# ============================================================================= TAB 3: MODEL PERFORMANCE
with tab_perf:
    res = json.loads((REPORTS / "model_results.json").read_text()); rec = json.loads((REPORTS / "recommender_results.json").read_text())
    st.subheader("Regression - predict the rating (1-5)")
    rt = pd.DataFrame(res["regression"]["table"]); rt = rt[rt.Split == "test"].drop(columns="Split").set_index("Model").round(4)
    st.dataframe(rt, width="stretch"); st.caption(f"Selected on validation RMSE: **{res['regression']['best']}**. Ratings are mostly 4-5 and noisy, so R² is modest.")
    st.subheader("Classification - predict the visit mode")
    ct_ = pd.DataFrame(res["classification"]["table"]); ct_ = ct_[ct_.Split == "test"].drop(columns="Split").set_index("Model").round(4)
    st.dataframe(ct_, width="stretch")
    st.caption(f"Selected on validation macro-F1: **{res['classification']['best']}**. "
               f"With travel history (test): accuracy {res['classification']['with_history_test']['Accuracy']:.1%}, macro-F1 {res['classification']['with_history_test']['F1_macro']:.2f}.")
    st.subheader("Recommendation - ranking quality at K=5")
    rk = pd.DataFrame(rec["ranking"]).set_index("Method").round(4)
    st.dataframe(rk, width="stretch")
    rr = pd.DataFrame(rec["rating"]).set_index("Method").round(4); st.dataframe(rr, width="stretch")
    for f in ["13_regression_results", "15_classification_results", "17_recommender_results"]:
        p = REPORTS / "figures" / f"{f}.png"
        if p.exists(): st.image(str(p))

# ============================================================================= TAB 4: ABOUT
with tab_about:
    st.markdown(f"""
**Data** - 9 relational tables + an extended attraction catalog, joined into one clean table ({len(M):,} visits after cleaning).
Cleaning highlights: '-' placeholders made explicit, duplicate visit rows removed, inconsistent casing fixed, location hierarchy repaired,
3 attraction ids re-mapped from Cameroon/Chad to the Indonesian destinations their addresses prove they belong to.

**Models** - rating regressor ({REG['name']}), visit-mode classifier ({CLS['name']}), hybrid recommender (demographic + item-CF + content).

**Important limits** - all ratings/visits are for 30 attractions in three Indonesian destinations; the other 1,668 catalog attractions have no ratings,
so they are ranked by attraction-type match only. Visit mode and ratings are only weakly predictable from demographics, so treat predictions as
tendencies, not certainties.
""")
