"""Does knowing the ocean currents improve the underdamped wind model's 30-day forecasts? (2014-2017, no refit)

Drag on a berg is Gamma (u_c - v), so a current the mean drift map cannot know adds Gamma (u_c - u_mean):
the month's GLORYS anomaly, scaled by the fitted friction Gamma = -G.  Variants, all on the same 377 forecasts:
  clim   learned drift map, monthly-mean wind                     (the plain forecast)
  anom   + current anomaly, monthly-mean wind                     (known currents)
  anomw  + current anomaly, real wind                              (known currents and wind: best case)
  phys   no learned map: Gamma u_c + real wind (currents do all the steering)
Usage: score_currents.py OUT_DIR
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wind import Wind
from currents import Currents
from drift_grid import DriftGrid

SRC = sys.argv[1]; RAW = os.path.join(SRC, "..", "..", "raw")
DAYS, NP, SUB = 30, 300, 4
f = np.load(f"{SRC}/fit_ud_upto2013_wind_noerr.npz")
CF, c, D, SIGV, A = f["CF"], f["c"], f["D"], f["sF"], f["A"]; K = len(CF)
G = c[2 * K:2 * K + 4].reshape(2, 2); GAM = -G
wind = Wind(RAW); wind.climatology(2013); cur = Currents(RAW)
fx = pd.read_parquet(f"{SRC}/fixes.parquet")
fx = fx[~fx.grounded].sort_values(["seg", "day"]).reset_index(drop=True)
year = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day, "D")).dt.year
X = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values

drift = DriftGrid(CF, SIGV, c[:K], c[K:2 * K])

def force(mode, x, v, d):
    w = (wind.at if mode in ("anomw", "phys") else wind.clim_at)(x[:, 0], x[:, 1], np.full(len(x), d))
    f = v @ G.T + w @ A.T
    if mode == "phys":
        return f + cur.at(x[:, 0], x[:, 1], d) @ GAM.T
    f = f + drift(x)
    return f + cur.anomaly(x[:, 0], x[:, 1], d) @ GAM.T if mode != "clim" else f

def starts(mask):                      # same starts as underdamped.py
    out = []
    for _, g in fx[mask].groupby("seg"):
        d = g.day.values; idx = g.index.values
        for i in range(0, len(g), 45):
            j = np.searchsorted(d, d[i] + DAYS)
            if j < len(g) and d[j] == d[i] + DAYS:
                out.append((idx[i], idx[j]))
    return out
def v0(i, n=4):
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(X[j] - X[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)
L = np.linalg.cholesky(2 * D + 1e-9 * np.eye(2)); h = 1.0 / SUB
S = starts(year.between(2014, 2017).values); assert len(S) == 377, len(S)
i0s = np.array([a for a, _ in S])
for mode in ("clim", "anom", "anomw", "phys"):
    t0 = time.time(); rng = np.random.default_rng(1); err, d2 = [], []
    for i0, i1 in S:
        x = np.repeat(X[i0][None], NP, 0).astype(float); v = np.repeat(v0(i0)[None], NP, 0)
        for k in range(DAYS * SUB):
            v = v + force(mode, x, v, day[i0] + k // SUB) * h + np.sqrt(h) * rng.standard_normal(x.shape) @ L.T
            x = x + v * h
        mu, C = x.mean(0), np.cov(x.T) + 1e-6 * np.eye(2); r = X[i1] - mu
        err.append(np.hypot(*r)); d2.append(r @ np.linalg.solve(C, r))
    err, d2 = np.array(err), np.array(d2)
    np.savez(f"{SRC}/detail_currents_{mode}.npz", err=err, d2=d2, x0=X[i0s], seg=seg[i0s])
    print(f"{mode}: err {np.median(err):6.1f}  in90 {(d2 <= 4.605).mean():.0%}  ({time.time() - t0:.0f}s)", flush=True)
