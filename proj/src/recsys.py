"""
Recommendation engine (used by the evaluation script and by the Streamlit app).

Approaches
  * popularity                     - global visit counts
  * demographic popularity         - hierarchical (continent -> region -> country) smoothed visit propensity,
                                     optionally conditioned on visit mode  (cold-start users)
  * item-based collaborative filtering (cosine on the user-item rating matrix)
  * user-based collaborative filtering (top-k cosine neighbours)
  * SVD matrix factorisation (truncated SVD of item-mean-centred ratings)
  * content-based filtering        - attraction type + destination features vs. the user's liked items
  * hybrid                         - weighted blend of z-scored component scores
"""
import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd

LEVELS = [("continent", "UserContinent"), ("region", "UserRegion"), ("country", "UserCountry")]


def build_artifacts(T, items, alpha=20, svd_k=5, quality_k=20):
    """T = transactions (cleaned master rows); items = rated attractions (HasRatings)."""
    item_ids = sorted(items["AttractionId"].tolist())
    ui = T.groupby(["UserId", "AttractionId"]).Rating.mean().unstack().reindex(columns=item_ids)
    X = ui.fillna(0).values.astype(np.float32); B = ui.notna().values
    gm = float(T["Rating"].mean())
    g = T.groupby("AttractionId").Rating.agg(["sum", "count", "mean"]).reindex(item_ids)
    item_mean = g["mean"].fillna(gm).values
    shrunk = ((g["sum"].fillna(0) + quality_k * gm) / (g["count"].fillna(0) + quality_k)).values
    # item-item cosine (raw ratings)
    norms = np.sqrt((X ** 2).sum(0)) + 1e-9
    S = (X.T @ X) / np.outer(norms, norms); np.fill_diagonal(S, 0)
    # implicit-feedback (visited / not visited) versions used for RANKING
    Xb = B.astype(np.float32); nb = np.sqrt((Xb ** 2).sum(0)) + 1e-9
    Sb = (Xb.T @ Xb) / np.outer(nb, nb); np.fill_diagonal(Sb, 0)
    _, _, Vtb = randomized_svd(Xb, n_components=svd_k, random_state=42)
    # SVD on item-mean-centred residuals
    R = np.where(B, X - item_mean[None, :], 0).astype(np.float32)
    _, _, Vt = randomized_svd(R, n_components=svd_k, random_state=42)
    # content features: attraction type + destination (L2-normalised one-hot)
    it = items.set_index("AttractionId").loc[item_ids]
    F = pd.concat([pd.get_dummies(it["AttractionType"]), pd.get_dummies(it["AttractionCity"])], axis=1).astype(float)
    Fm = F.values / np.linalg.norm(F.values, axis=1, keepdims=True)
    # demographic visit tables
    tables = {}
    for lvl, col in LEVELS:
        tables[lvl] = T.groupby([col, "VisitModeName", "AttractionId"]).size().unstack(fill_value=0).reindex(columns=item_ids, fill_value=0)
    tables["global"] = T.groupby(["VisitModeName", "AttractionId"]).size().unstack(fill_value=0).reindex(columns=item_ids, fill_value=0)
    # type-level tables (for catalog recommendations): visits + rating sums by type under each context
    type_tables = {}
    for lvl, col in LEVELS:
        type_tables[lvl] = T.groupby([col, "VisitModeName", "AttractionType"]).Rating.agg(["count", "sum"])
    type_tables["global"] = T.groupby(["VisitModeName", "AttractionType"]).Rating.agg(["count", "sum"])
    return dict(item_ids=item_ids, user_ids=ui.index.values, X=X, B=B, Xb=Xb, Sb=Sb, Vtb=Vtb, gm=gm, item_mean=item_mean, shrunk=shrunk, S=S, Vt=Vt,
                Fm=Fm, feat_names=list(F.columns), tables=tables, type_tables=type_tables, alpha=alpha,
                items=it.reset_index(), item_pop=g["count"].fillna(0).values)


# ------------------------------------------------------------------ demographic scoring
def demo_probs(art, ctx, mode=None):
    """Smoothed P(item | continent, region, country[, mode]) - visit propensity for a user like this."""
    tb = art["tables"]; a = art["alpha"]
    def vec(df, key, m):
        try:
            sub = df.loc[key] if key is not None else df
        except KeyError:
            return None
        if m is None:
            return sub.sum(axis=0).values.astype(float) if sub.index.nlevels >= 1 and isinstance(sub, pd.DataFrame) else None
        try:
            return sub.loc[m].values.astype(float)
        except KeyError:
            return np.zeros(len(art["item_ids"]))
    g = tb["global"]
    p = (g.sum(axis=0).values if mode is None else g.loc[mode].values).astype(float); p = p / p.sum()
    for lvl, _ in LEVELS:
        key = ctx.get(lvl)
        if key is None or key not in tb[lvl].index.get_level_values(0):
            continue
        c = vec(tb[lvl], key, mode)
        if c is None: continue
        p = (c + a * p) / (c.sum() + a)
    return p


def demo_quality(art, ctx, mode=None, gamma=3.0):
    """Visit propensity x (shrunk average rating / global mean)^gamma: popular AND well rated."""
    p = demo_probs(art, ctx, mode)
    return p * (art["shrunk"] / art["gm"]) ** gamma


# ------------------------------------------------------------------ CF scoring (vectors: n x items matrices)
def item_cf(art, X, B, return_rating=False):
    S = art["S"]
    num = X @ S; den = B.astype(float) @ np.abs(S)
    score = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
    return score if return_rating else np.nan_to_num(score, nan=0.0)


def svd_scores(art, X, B):
    Vt = art["Vt"]; R = np.where(B, X - art["item_mean"][None, :], 0)
    return art["item_mean"][None, :] + R @ Vt.T @ Vt


def item_cf_rank(art, B):
    """Implicit item-based CF: 'users who visited j also visited i' (cosine co-occurrence)."""
    return B.astype(np.float32) @ art["Sb"]


def svd_rank(art, B):
    Vt = art["Vtb"]; Bf = B.astype(np.float32)
    return Bf @ Vt.T @ Vt


def user_cf_rank(art, B, k=50, chunk=1500, exclude_self_idx=None):
    s, _ = user_cf(art, B.astype(np.float32), B, k=k, chunk=chunk, exclude_self_idx=exclude_self_idx, implicit=True)
    return s


def user_cf(art, X, B, k=50, chunk=1500, exclude_self_idx=None, implicit=False):
    """Top-k cosine neighbours over the training matrix. exclude_self_idx: row index of each query user
    inside art['X'] (to drop the user's own row), or None for new users."""
    XA, BA = (art["Xb"] if implicit else art["X"]), art["B"].astype(np.float32)
    nA = np.linalg.norm(XA, axis=1) + 1e-9
    out_score = np.zeros(X.shape, dtype=np.float32); out_rate = np.full(X.shape, np.nan, dtype=np.float32)
    for s in range(0, len(X), chunk):
        q = X[s:s + chunk]; qn = np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
        sim = (q @ XA.T) / qn / nA[None, :]
        if exclude_self_idx is not None:
            sim[np.arange(len(q)), exclude_self_idx[s:s + chunk]] = 0
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        W = np.zeros_like(sim); rows = np.arange(len(q))[:, None]; W[rows, top] = sim[rows, top]
        num = W @ XA; den = W @ BA
        out_rate[s:s + chunk] = np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)
        out_score[s:s + chunk] = np.nan_to_num(out_rate[s:s + chunk], nan=0.0)
    return out_score, out_rate


def content_scores(art, X, B):
    Fm = art["Fm"]; w = np.where(B, np.maximum(X - 2, 0.5), 0)         # liked items weigh more
    prof = w @ Fm; pn = np.linalg.norm(prof, axis=1, keepdims=True)
    sc = (prof / np.maximum(pn, 1e-9)) @ Fm.T
    return sc


def zrow(M):
    mu = np.nanmean(M, axis=1, keepdims=True); sd = np.nanstd(M, axis=1, keepdims=True) + 1e-9
    return np.nan_to_num((M - mu) / sd)


def hybrid(art, X, B, demo, weights, ucf_self=None):
    """weights = dict(demo, icf, content, svd). demo: n x items matrix of demographic quality scores."""
    comp = {"demo": zrow(demo), "icf": zrow(item_cf_rank(art, B)), "content": zrow(content_scores(art, X, B)),
            "svd": zrow(svd_rank(art, B))}
    if weights.get("ucf"): comp["ucf"] = zrow(user_cf_rank(art, B, exclude_self_idx=ucf_self))
    return sum(w * comp[k] for k, w in weights.items() if w)


# ------------------------------------------------------------------ catalog (unrated attractions) - type affinity
def type_affinity(art, ctx, mode=None, k=20):
    """Preference score per attraction TYPE in a context: smoothed visit share x smoothed avg rating."""
    tt = art["type_tables"]
    def agg(df, key):
        try:
            sub = df.loc[key] if key is not None else df
        except KeyError:
            return None
        if mode is not None:
            try: sub = sub.loc[mode]
            except KeyError: return None
        else:
            sub = sub.groupby(level=-1).sum()
        return sub
    base = agg(tt["global"], None)
    share = base["count"] / base["count"].sum(); mrat = (base["sum"] / base["count"])
    gm = art["gm"]
    cnt, sm = base["count"].astype(float), base["sum"].astype(float)
    for lvl, _ in LEVELS:
        key = ctx.get(lvl)
        if key is None: continue
        s = agg(tt[lvl], key)
        if s is None: continue
        s = s.reindex(base.index).fillna(0)
        share = (s["count"] + 20 * share) / (s["count"].sum() + 20)
        mrat = (s["sum"] + k * mrat) / (s["count"] + k)
    return (share * (mrat / gm) ** 3).rename("affinity")
