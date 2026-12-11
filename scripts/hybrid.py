"""SFI + trees: gradient-boosted trees learn SFI's leftover 30-day error (real end minus SFI's mean forecast).

Inputs: the same start features as ml_baseline.py plus SFI's own predicted 30-day displacement. Trained on SFI's
in-sample forecasts for training starts (trainpred_*.npz from experiments.py ... trainpred), applied to the test
forecasts (detail_x_*.npz with mu). Writes detail_x_{WIN}_hyb_{NAME}.npz for eval_runs.py and prints which inputs matter.
Usage: hybrid.py OUT_DIR WIN NAME
"""
import sys
import numpy as np, pandas as pd
from bathy import grid_at
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

SRC, WIN, NAME = sys.argv[1:4]
Bz = np.load(f"{SRC}/../../raw/bathy/depth_3031_10km.npz"); GRID = {k: Bz[k].astype(np.float64) for k in Bz.files}
allfx = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
fx = allfx[~allfx.grounded.values].reset_index(drop=True)
Xv = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values
key = {(s, d): i for i, (s, d) in enumerate(zip(seg, day))}

def v0(i, n=4):
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(Xv[j] - Xv[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)

NAMES = ["x", "y", "vx 4 d", "vy 4 d", "month cos", "month sin", "depth", "SFI dx", "SFI dy"]
def feats(I, mu):
    m = (pd.Timestamp("1976-01-01") + pd.to_timedelta(day[I], "D")).month.values
    return np.c_[Xv[I], np.array([v0(i) for i in I]), np.cos(2 * np.pi * m / 12), np.sin(2 * np.pi * m / 12), grid_at(np, GRID, "hs", Xv[I]), mu - Xv[I]]

tp = np.load(f"{SRC}/trainpred_{WIN}_{NAME}.npz", allow_pickle=True)
te = np.load(f"{SRC}/detail_x_{WIN}_{NAME}.npz", allow_pickle=True)
ta = tp["a"]
tea = np.array([key[(s, None)] if False else np.flatnonzero((seg == s) & (Xv[:, 0] == x0[0]) & (Xv[:, 1] == x0[1]))[0] for s, x0 in zip(te["seg"], te["x0"])])
Ftr, Fte = feats(ta, tp["mu"]), feats(tea, te["mu"])
Ytr = tp["xe"] - tp["mu"]
models = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(Ftr, Ytr[:, k]) for k in range(2)]
corr = np.c_[models[0].predict(Fte), models[1].predict(Fte)]
err = np.hypot(*(te["mu"] + corr - te["xe"]).T)
np.savez(f"{SRC}/detail_x_{WIN}_hyb_{NAME}.npz", err=err, d2=np.full(len(err), np.nan), x0=te["x0"], seg=te["seg"])
print(f"[{WIN}] {len(ta)} training starts, {len(tea)} test forecasts; SFI {np.median(te['err']):.1f} km -> SFI + trees {np.median(err):.1f} km; "
      f"train-set SFI error {np.median(np.hypot(*Ytr.T)):.1f} km (in-sample)", flush=True)
class Both:                                   # permutation importance on the test error of the combined forecast
    def fit(self, X, y): return self
    def predict(self, X): return np.hypot(*(te["mu"] + np.c_[models[0].predict(X), models[1].predict(X)] - te["xe"]).T)
imp = permutation_importance(Both(), Fte, np.zeros(len(tea)), scoring=lambda est, X, y: -np.median(est.predict(X)), n_repeats=10, random_state=0)
for i in np.argsort(-imp.importances_mean):
    print(f"  {NAMES[i]:10s} shuffling it adds {imp.importances_mean[i]:+.1f} km", flush=True)
