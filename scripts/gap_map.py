"""Where do boosted trees beat SFI? Paired 30-day error difference (trees - SFI, km; negative = trees better)
by region: 8 longitude sectors x coastal (< 300 km from the coastline) / open ocean, with 95% intervals over
whole tracks, plus a polar map of the local median difference. Uses the detail files of both models.
Usage: gap_map.py OUT_DIR SFI_A TREES_A [SFI_B TREES_B ...] PNG
"""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SRC, PNG, pairs = sys.argv[1], sys.argv[-1], sys.argv[2:-1]
from pyproj import Transformer
from shapely.geometry import shape
from scipy.spatial import cKDTree
tr = Transformer.from_crs(4326, 3031, always_xy=True); coast = []          # same coastline as eval_runs.py
for f in json.load(open(os.path.join(SRC, "..", "coast.geojson")))["features"]:
    g = shape(f["geometry"])
    for p in getattr(g, "geoms", [g]):
        lon_, lat_ = np.asarray(p.exterior.coords).T[:2]
        if lat_.max() < -55:
            x_, y_ = tr.transform(lon_, lat_); coast.append(np.c_[x_, y_] / 1000)
coast_dist = lambda P: cKDTree(np.concatenate(coast)).query(P)[0]
X, D, S, E1 = [], [], [], []
for a, b in zip(pairs[0::2], pairs[1::2]):
    za, zb = np.load(f"{SRC}/detail_x_{a}.npz", allow_pickle=True), np.load(f"{SRC}/detail_x_{b}.npz", allow_pickle=True)
    assert np.allclose(za["x0"], zb["x0"])
    X.append(za["x0"]); D.append(zb["err"] - za["err"]); S.append(np.char.add(a[:2], za["seg"].astype(str))); E1.append(za["err"])
X, D, S, E1 = np.concatenate(X), np.concatenate(D), np.concatenate(S), np.concatenate(E1)
cst = coast_dist(X) < 300
lon = (np.degrees(np.arctan2(X[:, 0], X[:, 1])) + 360) % 360      # EPSG:3031: lon = atan2(x, y)
sec = (lon // 45).astype(int)
names = ["0-45E", "45-90E", "90-135E", "135-180E", "180-135W", "135-90W", "90-45W", "45-0W"]
rng = np.random.default_rng(0)
def ci(m):
    us = np.unique(S[m]); g = {s: np.flatnonzero(m & (S == s)) for s in us}
    b = [np.median(D[np.concatenate([g[s] for s in rng.choice(us, len(us))])]) for _ in range(1000)]
    return np.median(D[m]), np.percentile(b, 2.5), np.percentile(b, 97.5), len(us)
print("| Region | Forecasts | Tracks | SFI error | Trees - SFI (95% CI) |\n|---|---|---|---|---|")
rows = []
for k in range(8):
    for c, cn in ((True, "coast"), (False, "open")):
        m = (sec == k) & (cst == c)
        if m.sum() < 30: continue
        md, lo, hi, nt = ci(m); rows.append((names[k], cn, md, lo, hi))
        print(f"| {names[k]} {cn} | {m.sum()} | {nt} | {np.median(E1[m]):.0f} km | {md:+.1f} ({lo:+.1f} to {hi:+.1f}){' *' if hi < 0 or lo > 0 else ''} |")
for c, cn in ((True, "all coast"), (False, "all open")):
    md, lo, hi, nt = ci(cst == c); print(f"| {cn} | {(cst == c).sum()} | {nt} | {np.median(E1[cst == c]):.0f} km | {md:+.1f} ({lo:+.1f} to {hi:+.1f}) |")
fig, ax = plt.subplots(figsize=(8, 8))
for r in coast: ax.plot(r[:, 0], r[:, 1], color="#888", lw=0.5)
hb = ax.hexbin(X[:, 0], X[:, 1], C=D, reduce_C_function=np.median, gridsize=40, mincnt=8, cmap="RdBu_r", vmin=-40, vmax=40)
plt.colorbar(hb, ax=ax, shrink=0.7, label="trees - SFI, 30-day error (km); blue = trees better")
ax.set_aspect("equal"); ax.set_xlim(-4200, 4200); ax.set_ylim(-4200, 4200); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Where the trees beat best SFI (coastal bumps + mobility)\nstart positions, 2010-13 + 2014-17")
fig.savefig(PNG, dpi=110, bbox_inches="tight")
