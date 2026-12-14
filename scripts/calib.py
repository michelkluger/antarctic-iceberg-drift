"""Is the forecast cloud too narrow? Scale its spread around its mean by s, pick s on one window, check on the other.

s is chosen by the mean energy score (a proper score: rewards clouds that are both sharp and honest) on the tuning
window, then applied unchanged to the check window. Also reports 90%-area coverage per satellite on moving starts
(not stuck in the past 30 days): if one satellite's starts are much worse covered, its position noise matters.
Usage: calib.py OUT_DIR RUN_A RUN_B    (detail_x_A_{RUN_A}.npz and detail_x_B_{RUN_B}.npz, with clouds)
"""
import sys
import numpy as np
SRC, RA, RB = sys.argv[1:4]
S = np.round(np.arange(0.7, 1.81, 0.05), 2); rng = np.random.default_rng(0)
def load(w, r):
    z = np.load(f"{SRC}/detail_x_{w}_{r}.npz", allow_pickle=True)
    cl = z["cl"].astype(float)[:, rng.choice(z["cl"].shape[1], 100, replace=False)]   # 100 paths: energy score cost
    return dict(cl=cl, mu=z["mu"].astype(float), xe=z["xe"].astype(float), gp=z["gpast"].astype(bool), sen=np.array([str(s).split("/")[-1] for s in z["seg"]]))
def energy(c, y):                             # chunks of 200 forecasts keep the pairwise array small (~30 MB)
    out = []
    for i in range(0, len(c), 200):
        a, b = c[i:i + 200], y[i:i + 200]
        out.append(np.hypot(*(a - b[:, None]).transpose(2, 0, 1)).mean(1) - 0.5 * np.hypot(*(a[:, :, None] - a[:, None]).transpose(3, 0, 1, 2)).mean((1, 2)))
    return np.concatenate(out)
def scaled(d, s): return d["mu"][:, None] + s * (d["cl"] - d["mu"][:, None])
def cover(d, s, m):                            # Gaussian 90% area from the scaled cloud
    c = scaled(d, s)[m]; mu = c.mean(1); dd = c - mu[:, None]; C = np.einsum("nki,nkj->nij", dd, dd) / (c.shape[1] - 1) + 1e-6 * np.eye(2)
    z = d["xe"][m] - mu; return np.mean(np.einsum("ni,nij,nj->n", z, np.linalg.inv(C), z) <= 4.605)
D = {"A": load("A", RA), "B": load("B", RB)}
ES = {w: np.array([energy(scaled(d, s), d["xe"]).mean() for s in S]) for w, d in D.items()}
for tune, check in (("A", "B"), ("B", "A")):
    s = S[np.argmin(ES[tune])]; d = D[check]; mv = ~d["gp"]
    print(f"tune on {tune}: s = {s:.2f} | check {check}: energy {ES[check][S == 1.0][0]:.1f} -> {ES[check][S == s][0]:.1f} km; "
          f"moving starts in 90% area {cover(d, 1.0, mv):.0%} -> {cover(d, s, mv):.0%}")
for w, d in D.items():
    mv = ~d["gp"]
    print(f"{w} moving starts, 90% area by satellite: " + ", ".join(f"{k} {cover(d, 1.0, mv & (d['sen'] == k)):.0%} (n={(mv & (d['sen'] == k)).sum()})" for k in np.unique(d["sen"][mv])))
