"""Feature engineering shared by training scripts and the Streamlit app."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

GEO = ["UserContinent", "UserRegion", "UserCountry", "UserCity"]
ATTR = ["AttractionType", "AttractionCity", "Attraction"]
CAT_COLS = GEO + ATTR
HIST_COLS = ["prev_visits", "prev_avg_rating"] + [f"prev_share_{m}" for m in ["Business", "Couples", "Family", "Friends", "Solo"]]


def add_calendar(df):
    df = df.copy()
    df["month_sin"] = np.sin(2 * np.pi * df["VisitMonth"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["VisitMonth"] / 12)
    return df


def add_user_history(M):
    """Features from a user's PRIOR visits only (sorted by date, then TransactionId) - no look-ahead."""
    M = M.sort_values(["VisitDate", "TransactionId"]).copy()
    g = M.groupby("UserId")
    M["prev_visits"] = g.cumcount()
    cum_rating = g["Rating"].cumsum() - M["Rating"]
    M["prev_avg_rating"] = np.where(M["prev_visits"] > 0, cum_rating / M["prev_visits"].replace(0, np.nan), np.nan)
    for m in ["Business", "Couples", "Family", "Friends", "Solo"]:
        ind = (M["VisitModeName"] == m).astype(int)
        cum = ind.groupby(M["UserId"]).cumsum() - ind
        M[f"prev_share_{m}"] = np.where(M["prev_visits"] > 0, cum / M["prev_visits"].replace(0, np.nan), np.nan)
    return M.sort_index()


def attraction_stats(train):
    """Per-attraction popularity (visit count) and mean rating from TRAIN rows only."""
    s = train.groupby("Attraction").Rating.agg(["count", "sum"])
    s.columns = ["AttractionPopularity", "_sum"]
    return s


def apply_attraction_stats(df, stats, loo=False, global_mean=4.15):
    """Adds AttractionPopularity and AttractionAvgRating. loo=True removes the row's own rating
    (leave-one-out) so the training feature does not leak the target."""
    df = df.copy()
    pop = df["Attraction"].map(stats["AttractionPopularity"]).fillna(0)
    tot = df["Attraction"].map(stats["_sum"]).fillna(0)
    if loo:
        tot = tot - df["Rating"]; cnt = pop - 1
    else:
        cnt = pop
    df["AttractionPopularity"] = pop
    df["AttractionAvgRating"] = np.where(cnt > 0, tot / cnt.replace(0, np.nan), global_mean)
    return df


def make_preprocessor(num_cols, cat_cols, scale=False, min_freq=30):
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq, sparse_output=True)
    num = StandardScaler(with_mean=False) if scale else "passthrough"
    return ColumnTransformer([("cat", cat, cat_cols), ("num", num, num_cols)], sparse_threshold=1.0)


def apply_attraction_stats_oof(df, stats, k=5, seed=42, global_mean=4.15):
    """Training-time version: AttractionAvgRating for each row comes from the OTHER user-folds only
    (out-of-fold target encoding). Leave-one-out would let trees decode the row's own rating."""
    from sklearn.model_selection import GroupKFold
    df = df.copy()
    df["AttractionPopularity"] = df["Attraction"].map(stats["AttractionPopularity"]).fillna(0)
    avg = pd.Series(global_mean, index=df.index, dtype=float)
    for a, b in GroupKFold(k).split(df, groups=df["UserId"]):
        s = df.iloc[a].groupby("Attraction").Rating.mean()
        avg.iloc[b] = df.iloc[b]["Attraction"].map(s).fillna(global_mean).values
    df["AttractionAvgRating"] = avg
    return df


def attraction_visitor_mix(train):
    """'Previous visitor demographics': share of an attraction's TRAIN visitors coming from each continent.
    (Continent is not the target, so this does not leak the visit mode.)"""
    mix = pd.crosstab(train["Attraction"], train["UserContinent"], normalize="index")
    mix.columns = [f"vm_{c}" for c in mix.columns]
    return mix


def apply_visitor_mix(df, mix):
    df = df.copy()
    for c in mix.columns:
        df[c] = df["Attraction"].map(mix[c]).fillna(0.0)
    return df
