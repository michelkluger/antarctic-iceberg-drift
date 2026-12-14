"""Score a PASTIS selection saved by a search on the saved inputs (no refit), exactly like underdamped.py.

Usage: score_pastis.py OUT_DIR SEARCH.npz     (SEARCH.npz: support + coeffs on the support; D, centres from fit_ud_upto2013.npz)
Writes fit_ud_upto2013_pastis.npz, pastis_result.npz and underdamped_sel_constant-noise_pastis.json like underdamped.py pastis.
"""
import sys, json
import numpy as np, pandas as pd
SRC, SEARCH = sys.argv[1:3]
TAG, PRESET = "_pastis", "constant-noise"
DAYS, NP, SUB = 30, 300, 4
fx = pd.read_parquet(f"{SRC}/fixes.parquet")
fx = fx[~fx.grounded].sort_values(["seg", "day"]).reset_index(drop=True)
year = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day, "D")).dt.year
f = np.load(f"{SRC}/fit_ud_upto2013.npz"); CF, D, SIG = f["CF"], f["D"], float(f["sF"]); K = len(CF)
s = np.load(SEARCH); sup = np.asarray(s["support"], int)
c = np.zeros(2 * K + 4); c[sup] = s["coeffs"]
kept = sorted({int(i) % K for i in sup if i < 2 * K})
print(f"PASTIS selection: kept {len(kept)} of {K} bumps", flush=True)
np.savez(f"{SRC}/pastis_result.npz", support=sup, c=c, kept=np.array(kept))
G = c[2 * K:].reshape(2, 2)
print("friction matrix (1/day):", G.round(3).tolist(), "-> memory", (-1 / np.real(np.linalg.eigvals(G))).round(1).tolist(), "days", flush=True)
np.savez(f"{SRC}/fit_ud_upto2013{TAG}.npz", CF=CF, c=c, D=D, sF=SIG)

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from drift_grid import DriftGrid
drift = DriftGrid(CF, SIG, c[:K], c[K:2 * K])
def force(x, v):
    return drift(x) + v @ G.T

X = fx[["x", "y"]].values; seg, day = fx.seg.values, fx.day.values
def starts(mask):                      # same starts as spread_experiments.py
    out = []
    for _, g in fx[mask].groupby("seg"):
        d = g.day.values; idx = g.index.values
        for i in range(0, len(g), 45):
            j = np.searchsorted(d, d[i] + DAYS)
            if j < len(g) and d[j] == d[i] + DAYS:
                out.append((idx[i], idx[j]))
    return out
def v0(i, n):                          # mean daily step over up to n earlier days
    st, j = [], i
    while len(st) < n and j - 1 >= 0 and seg[j - 1] == seg[i] and day[j - 1] == day[j] - 1:
        st.append(X[j] - X[j - 1]); j -= 1
    return np.mean(st, 0) if st else np.zeros(2)
L = np.linalg.cholesky(2 * D + 1e-9 * np.eye(2)); h = 1.0 / SUB
def score(S, n, seed=1):
    rng = np.random.default_rng(seed); err, d2 = [], []
    for i0, i1 in S:
        x = np.repeat(X[i0][None], NP, 0).astype(float); v = np.repeat(v0(i0, n)[None], NP, 0)
        for _ in range(DAYS * SUB):
            v = v + force(x, v) * h + np.sqrt(h) * rng.standard_normal(x.shape) @ L.T
            x = x + v * h
        mu, C = x.mean(0), np.cov(x.T) + 1e-6 * np.eye(2); r = X[i1] - mu
        err.append(np.hypot(*r)); d2.append(r @ np.linalg.solve(C, r))
    d2 = np.array(d2)
    return dict(err_km=float(np.median(err)), in50=float((d2 <= 1.386).mean()), in90=float((d2 <= 4.605).mean()))
S = starts(year.between(2014, 2017).values)
assert len(S) == 377, len(S)           # identical forecast set to the overdamped screening
res = {}
for n in (1, 4):
    res[f"underdamped, start speed = mean of last {n} day(s)"] = s = score(S, n)
    print(f"underdamped v0 {n}-day mean: err {s['err_km']:6.1f}  in50 {s['in50']:.0%}  in90 {s['in90']:.0%}", flush=True)
json.dump(res, open(f"{SRC}/underdamped_sel_{PRESET}{TAG}.json", "w"), indent=1)
