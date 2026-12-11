"""Black-box baseline: predict where a berg is 30 days later, directly, with no equation of motion.

Same windows, same test starts and ends as experiments.py with allends (moving starts; the end may be grounded),
written as detail_x_{WIN}_ml_{MODEL}.npz so eval_runs.py gives paired error bars against SFI.
Features at the start: position, mean daily motion over the last 4 days, month (cos, sin), smoothed seabed depth.
Training pairs: every moving start in the training years (one per day, not every 15th) with a real position 30 days on.
Usage: ml_baseline.py OUT_DIR WIN   (WIN = A, B or F)
"""
import sys, time
import numpy as np, pandas as pd
from bathy import grid_at
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SRC, WIN = sys.argv[1], sys.argv[2]
DROP = sys.argv[3].split(",") if len(sys.argv) > 3 else []   # inputs to leave out (ablation): motion, month, depth, pos
TRAIN_END, V0Y, V1Y = {"A": (2013, 2014, 2017), "B": (2009, 2010, 2013), "F": (2017, 2018, 2026)}[WIN]
DAYS, STEP = 30, 15
Bz = np.load(f"{SRC}/../../raw/bathy/depth_3031_10km.npz"); GRID = {k: Bz[k].astype(np.float64) for k in Bz.files}
allfx = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = lambda d: (pd.Timestamp("1976-01-01") + pd.to_timedelta(d, "D")).dt.year.values
fx = allfx[~allfx.grounded.values].reset_index(drop=True)
Xv = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values; yv = yr(fx.day)
end = {(s_, d_): k_ for k_, (s_, d_) in enumerate(zip(allfx.seg.values, allfx.day.values))}
XA = allfx[["x", "y"]].values

def v0(i, n=4):                               # same as experiments.py
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(Xv[j] - Xv[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)

def feats(I):
    I = np.asarray(I); m = (pd.Timestamp("1976-01-01") + pd.to_timedelta(day[I], "D")).month.values
    cols = {"pos": Xv[I], "motion": np.array([v0(i) for i in I]), "month": np.c_[np.cos(2 * np.pi * m / 12), np.sin(2 * np.pi * m / 12)], "depth": grid_at(np, GRID, "hs", Xv[I])[:, None]}
    return np.concatenate([c for k, c in cols.items() if k not in DROP], 1)

def pairs(mask, step):
    S = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[mask].groupby("seg") for a in gg.index.values[::step] if (seg[a], day[a] + DAYS) in end]
    a, b = np.array([p[0] for p in S]), np.array([p[1] for p in S]); return a, XA[b] - Xv[a], XA[b]

tra, try_, _ = pairs(yv <= TRAIN_END, 1)
tea, _, tey = pairs((yv >= V0Y) & (yv <= V1Y), STEP)          # identical order to experiments.py allends
Ftr, Fte = feats(tra), feats(tea)
print(f"[{WIN}] train {len(tra)} pairs, test {len(tea)} forecasts", flush=True)
models = {"gbt": lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0),
          "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=300, early_stopping=True, random_state=0))}
for name, mk in ([("gbt", models["gbt"])] if DROP else models.items()):
    t0 = time.time(); pred = np.zeros((len(tea), 2))
    if name == "mlp":
        m = mk().fit(Ftr, try_); pred = m.predict(Fte)
    else:
        for k in range(2): pred[:, k] = mk().fit(Ftr, try_[:, k]).predict(Fte)
    err = np.hypot(*(Xv[tea] + pred - tey).T)
    np.savez(f"{SRC}/detail_x_{WIN}_ml_{name}{'_no' + '_'.join(DROP) if DROP else ''}.npz", err=err, d2=np.full(len(err), np.nan), x0=Xv[tea], seg=seg[tea])
    print(f"{name}: median 30-day error {np.median(err):.1f} km ({time.time() - t0:.0f}s)", flush=True)
