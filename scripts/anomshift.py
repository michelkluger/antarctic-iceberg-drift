"""Persistent current anomaly: push each forecast cloud by the berg's recent velocity anomaly, fading with time scale tau.

a = berg's 10-day velocity - mean velocity of training bergs within 100 km. Shift = alpha * a * tau * (1 - exp(-30 / tau)).
Optionally on top of mobility scaling (beta 0.25). alpha, tau chosen on 2010-13 + 2014-17; 2018-26 scored once.
Usage: anomshift.py OUT_DIR NAME
"""
import numpy as np, pandas as pd, sys
from scipy.spatial import cKDTree
SRC, NAME = sys.argv[1], sys.argv[2]
f = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = 1976 + f.day.values / 365.25; g = f.groupby("seg")
dd = g.day.diff(10).values; vx, vy = g.x.diff(10).values / dd, g.y.diff(10).values / dd; sp_ = np.hypot(vx, vy)
segv, fxv, fyv = f.seg.values, f.x.values, f.y.values
D = {}
for w, TE in (("A", 2013), ("B", 2009), ("F", 2017)):
    a = np.load(f"{SRC}/detail_x_{w}_{w}_{NAME}.npz", allow_pickle=True)
    x0, xe, seg, cl = a["x0"], a["xe"], a["seg"], a["cl"].astype(float)
    J = np.array([(lambda rows: rows[np.argmin(np.hypot(fxv[rows] - x0[i, 0], fyv[rows] - x0[i, 1]))])(np.where(segv == seg[i])[0]) for i in range(len(x0))])
    tr = (yr <= TE) & ~f.grounded.values & np.isfinite(sp_); kd = cKDTree(f[["x", "y"]].values[tr])
    nb = kd.query_ball_point(x0, 100)
    mv = np.array([[vx[tr][n].mean(), vy[tr][n].mean()] if len(n) > 20 else [np.nan, np.nan] for n in nb])
    sl = np.array([max(np.median(sp_[tr][n]), 0.5) if len(n) > 20 else np.nan for n in nb])
    v = np.c_[vx[J], vy[J]]
    an = np.nan_to_num(v - mv)
    r = np.clip(np.nan_to_num(sp_[J] / sl, nan=1.0), 0.2, 3)
    lon = (np.degrees(np.arctan2(x0[:, 0], x0[:, 1])) + 360) % 360
    D[w] = dict(x0=x0, xe=xe, seg=seg, cl=cl, ok=a["err"] < 1e4, err=a["err"], an=an, r=r, east=(lon >= 90) & (lon < 135), e045=lon < 45)
def score(d, alpha, tau, beta):
    m = d["r"][:, None, None] ** beta
    c2 = d["x0"][:, None, :] + m * (d["cl"] - d["x0"][:, None, :]) + (alpha * tau * (1 - np.exp(-30 / tau)) * d["an"])[:, None, :]
    mu = c2.mean(1); e = np.hypot(*(mu - d["xe"]).T); e[~d["ok"]] = 1e4
    dv = c2 - mu[:, None, :]; Cv = np.einsum("nki,nkj->nij", dv, dv) / (dv.shape[1] - 1) + 1e-6 * np.eye(2)
    z = d["xe"] - mu; d2 = np.einsum("ni,nij,nj->n", z, np.linalg.inv(Cv), z)
    return e, d2
grid = [(al, ta) for al in (0.25, 0.5, 1.0) for ta in (5, 10, 20, 40)]
rng = np.random.default_rng(0)
for beta in (0.0, 0.25):
    pick = min(grid, key=lambda p: np.median(np.r_[score(D["A"], *p, beta)[0], score(D["B"], *p, beta)[0]]))
    print(f"mobility beta {beta}: chosen on 2010-17: alpha {pick[0]}, tau {pick[1]} days")
    for w in "ABF":
        d = D[w]; e0 = score(d, 0, 10, 0)[0]; e, d2 = score(d, *pick, beta)
        us = np.unique(d["seg"]); idx = {s: np.where(d["seg"] == s)[0] for s in us}
        bs = [np.median(e[k]) - np.median(e0[k]) for k in (np.concatenate([idx[s] for s in rng.choice(us, len(us))]) for _ in range(1000))]
        print(f"  {w}: {np.median(e0):.1f} -> {np.median(e):.1f} km, change {np.median(e) - np.median(e0):+.1f} ({np.percentile(bs, 2.5):+.1f} to {np.percentile(bs, 97.5):+.1f}), in90 {np.mean(d2[d['ok']] <= 4.605):.0%}; 90-135E {np.median(e0[d['east']]):.1f} -> {np.median(e[d['east']]):.1f}; 0-45E {np.median(e0[d['e045']]):.1f} -> {np.median(e[d['e045']]):.1f}")
