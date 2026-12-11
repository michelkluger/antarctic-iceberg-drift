"""Does depth predict grounding? Logistic model of "stuck" (moved < 15 km in the next 30 days) from seabed depth,
trained on 1978-2013 positions, tested on 2014-2017 (AUC). Usage: grounding.py OUT_DIR RAW_DIR"""
import sys, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bathy import grid_at
src, raw = sys.argv[1:3]
fx = pd.read_parquet(f"{src}/fixes.parquet")
B = np.load(os.path.join(raw, "bathy", "depth_3031_10km.npz")); G = {k: B[k].astype(float) for k in B.files}
P = fx[["x", "y"]].values; h = grid_at(np, G, "h", P); hs = grid_at(np, G, "hs", P)
yr = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day, "D")).dt.year.values
y = fx.grounded.values.astype(float)
X = np.c_[np.ones(len(fx)), np.log10(np.clip(h, 50, None)), np.log10(np.clip(hs, 50, None))]
def nll(b, X, y):
    z = X @ b; return np.mean(np.logaddexp(0, z) - y * z)
tr, te = yr <= 2013, (yr >= 2014) & (yr <= 2017)
b = minimize(nll, np.zeros(X.shape[1]), args=(X[tr], y[tr])).x
def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(len(s)); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)
p = X[te] @ b
print(f"positions: train {tr.sum()}, test {te.sum()}; grounded share train {y[tr].mean():.0%}, test {y[te].mean():.0%}")
print(f"test AUC from depth alone: {auc(p, y[te]):.2f}  (0.5 = no skill, 1 = perfect)")
bins = [0, 200, 400, 600, 1000, 2000, 9000]
t = pd.DataFrame({"depth": pd.cut(np.clip(h[te], 0, 8999), bins), "stuck": y[te]}).groupby("depth", observed=True).stuck.agg(["mean", "size"])
print("test years, share stuck by seabed depth (m):"); print(t.round(2).to_string())
