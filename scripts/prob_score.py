"""Probabilistic comparison at 30 days: SFI's forecast cloud vs boosted trees given a spread by quantile regression.
Scores: energy score (the multivariate CRPS, km, lower is better; rewards clouds that are both sharp and honest)
and coverage of the 90% area. Same forecasts as experiments.py allends and models_compare.py.
Trees: tuned settings from models_compare.py; centre = the point model, spread per axis = (q90 - q10) / 2.563 (normal).
Usage: prob_score.py OUT_DIR WIN SFI_NAME     (SFI_NAME's detail file must hold the clouds, key cl)
"""
import sys
import numpy as np, pandas as pd
from bathy import grid_at
from sklearn.ensemble import HistGradientBoostingRegressor
SRC, WIN, SFI = sys.argv[1], sys.argv[2], sys.argv[3]
TRAIN_END, V0Y, V1Y = {"A": (2013, 2014, 2017), "B": (2009, 2010, 2013)}[WIN]
DAYS, STEP = 30, 15
Bz = np.load(f"{SRC}/../../raw/bathy/depth_3031_10km.npz"); GRID = {k: Bz[k].astype(np.float64) for k in Bz.files}
allfx = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = lambda d: (pd.Timestamp("1976-01-01") + pd.to_timedelta(d, "D")).dt.year.values
PAST = "past" in sys.argv                    # every start, grounded or not (as experiments.py starts=past); trees then also train on stuck bergs
fx = allfx if PAST else allfx[~allfx.grounded.values].reset_index(drop=True)
Xv = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values; yv = yr(fx.day)
end = {(s_, d_): k_ for k_, (s_, d_) in enumerate(zip(allfx.seg.values, allfx.day.values))}
XA = allfx[["x", "y"]].values

def v0(i, n=4):
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(Xv[j] - Xv[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)
def feats(I):
    m = (pd.Timestamp("1976-01-01") + pd.to_timedelta(day[I], "D")).month.values
    return np.c_[Xv[I], np.array([v0(i) for i in I]), np.cos(2 * np.pi * m / 12), np.sin(2 * np.pi * m / 12), grid_at(np, GRID, "hs", Xv[I])]
def pairs(mask, step):
    S = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[mask].groupby("seg") for a in gg.index.values[::step] if (seg[a], day[a] + DAYS) in end]
    a, b = np.array([p[0] for p in S]), np.array([p[1] for p in S]); return a, XA[b] - Xv[a], XA[b]

tra, Ytr, _ = pairs(yv <= TRAIN_END, 1); Ftr = feats(tra); ytr = yv[tra]
tea, _, tey = pairs((yv >= V0Y) & (yv <= V1Y), STEP); Fte = feats(tea)
fit_m, val_m = ytr <= TRAIN_END - 4, ytr > TRAIN_END - 4        # inner split for tuning: last 4 training years
val_every = np.zeros(len(tra), bool); val_every[np.flatnonzero(val_m)[::STEP]] = True   # one start per 15 days, like the test
med = lambda P, F, Y: float(np.median(np.hypot(*(P - Y).T)))


LR, LEAF = {"A": (0.1, 15), "B": (0.03, 63)}[WIN]          # picked by models_compare.py on the training years
hgb = lambda **kw: HistGradientBoostingRegressor(max_iter=600, learning_rate=LR, max_leaf_nodes=LEAF, l2_regularization=1.0, random_state=0, **kw)
P = np.c_[[hgb(loss="absolute_error").fit(Ftr, Ytr[:, a]).predict(Fte) for a in range(2)]].T
Q = {q: np.c_[[hgb(loss="quantile", quantile=q).fit(Ftr, Ytr[:, a]).predict(Fte) for a in range(2)]].T for q in (0.1, 0.9)}
sd = np.maximum((Q[0.9] - Q[0.1]) / 2.563, 1.0)
# recalibrate the trees' spread on the training years only: fit on the early years, pick the scale that puts 90% inside on the last 4
Fv, Yv = Ftr[val_every], Ytr[val_every]
Pv = np.c_[[hgb(loss="absolute_error").fit(Ftr[fit_m], Ytr[fit_m, a]).predict(Fv) for a in range(2)]].T
Sv = np.maximum((np.c_[[hgb(loss="quantile", quantile=0.9).fit(Ftr[fit_m], Ytr[fit_m, a]).predict(Fv) for a in range(2)]].T
                 - np.c_[[hgb(loss="quantile", quantile=0.1).fit(Ftr[fit_m], Ytr[fit_m, a]).predict(Fv) for a in range(2)]].T) / 2.563, 1.0)
CAL = float(np.sqrt(np.quantile((((Yv - Pv) / Sv) ** 2).sum(1), 0.9) / 4.605))
print(f"[{WIN}] trees spread scale from training years: x{CAL:.2f}")
z = np.load(f"{SRC}/detail_x_{WIN}_{SFI}.npz", allow_pickle=True)
assert len(z["err"]) == len(tea) and np.allclose(z["xe"], tey), "different forecast set"
rng = np.random.default_rng(0)
def energy(X, y):                            # E|X - y| - 0.5 E|X - X'|, from samples
    return np.hypot(*(X - y).T).mean() - 0.5 * np.hypot(*(X[:, None] - X[None]).reshape(-1, 2).T).mean()
mt = Xv[tea] + P
es_s = np.array([energy(z["cl"][k].astype(float), tey[k]) for k in range(len(tea))])
es_t = np.array([energy(mt[k] + sd[k] * rng.standard_normal((200, 2)), tey[k]) for k in range(len(tea))])
es_c = np.array([energy(mt[k] + CAL * sd[k] * rng.standard_normal((200, 2)), tey[k]) for k in range(len(tea))])
in_s, in_t = (z["d2"] <= 4.605), ((((tey - mt) / sd) ** 2).sum(1) <= 4.605)
sz_s = np.array([np.sqrt(np.linalg.det(np.cov(c.astype(float).T))) for c in z["cl"]]); sz_t = sd.prod(1)
d, segs = es_t - es_s, seg[tea]; us = np.unique(segs); g = {s: np.flatnonzero(segs == s) for s in us}
bs = [np.mean(d[np.concatenate([g[s] for s in rng.choice(us, len(us))])]) for _ in range(2000)]
print(f"[{WIN}] {len(tea)} forecasts | energy score (km, mean): SFI {es_s.mean():.1f}, trees {es_t.mean():.1f}; trees - SFI {d.mean():+.1f} ({np.percentile(bs, 2.5):+.1f} to {np.percentile(bs, 97.5):+.1f})")
dc = es_c - es_s; bc = [np.mean(dc[np.concatenate([g[s] for s in rng.choice(us, len(us))])]) for _ in range(2000)]
in_c = ((((tey - mt) / (CAL * sd)) ** 2).sum(1) <= 4.605)
print(f"[{WIN}] recalibrated trees: energy {es_c.mean():.1f}; trees - SFI {dc.mean():+.1f} ({np.percentile(bc, 2.5):+.1f} to {np.percentile(bc, 97.5):+.1f}); in 90% area {in_c.mean():.0%}")
print(f"[{WIN}] median error: SFI {np.median(z['err']):.1f}, trees {np.median(np.hypot(*(tey - mt).T)):.1f} km | in 90% area: SFI {in_s.mean():.0%}, trees {in_t.mean():.0%} | cloud size sqrt(sx*sy) median: SFI {np.median(np.sqrt(sz_s)):.0f}, trees {np.median(np.sqrt(sz_t)):.0f} km")
