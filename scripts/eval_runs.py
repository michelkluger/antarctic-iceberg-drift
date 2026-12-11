"""Compare forecast runs on the same 2014-2017 test (detail_*.npz from underdamped.py).

Median 30-day error with a 95% interval from resampling whole track segments, the paired difference to the first run,
coverage of the 90% area, and the same split by start position: coastal (< 300 km from the coastline) vs open ocean.
Usage: eval_runs.py OUT_DIR NAME [NAME ...]      (NAME = the part after detail_, e.g. constant-noise_noerr)
"""
import json, os, sys
import numpy as np

SRC, names = sys.argv[1], sys.argv[2:]
B, BAND = 2000, 300.0

def coast_dist(P):
    from pyproj import Transformer
    from shapely.geometry import shape
    from scipy.spatial import cKDTree
    tr = Transformer.from_crs(4326, 3031, always_xy=True); pts = []
    for f in json.load(open(os.path.join(SRC, "..", "coast.geojson")))["features"]:
        g = shape(f["geometry"])
        for p in getattr(g, "geoms", [g]):
            lon, lat = np.asarray(p.exterior.coords).T[:2]
            if lat.max() < -55:
                x, y = tr.transform(lon, lat); pts.append(np.c_[x, y] / 1000)
    return cKDTree(np.concatenate(pts)).query(P)[0]

runs = {n: np.load(f"{SRC}/detail_{n}.npz", allow_pickle=True) for n in names}   # our own files; seg ids are strings
ref = runs[names[0]]
for n, r in runs.items():
    assert np.array_equal(r["seg"], ref["seg"]), f"{n}: different forecasts"
coastal = coast_dist(ref["x0"]) < BAND
segs = np.unique(ref["seg"]); rng = np.random.default_rng(0)
idx_of = {s: np.flatnonzero(ref["seg"] == s) for s in segs}
boots = [np.concatenate([idx_of[s] for s in rng.choice(segs, len(segs))]) for _ in range(B)]

def ci(f, mask):
    vals = [f(b[mask[b]]) for b in boots]
    return np.percentile(vals, [2.5, 97.5])

print(f"{len(ref['err'])} forecasts, {len(segs)} track segments; coastal {coastal.sum()}, open {(~coastal).sum()}\n")
print("| Run | Median error (95% CI) | vs first run (95% CI) | In 90% | Coastal | Open |")
print("|---|---|---|---|---|---|")
all_ = np.ones(len(ref["err"]), bool)
for n, r in runs.items():
    e, d2 = r["err"], r["d2"]
    lo, hi = ci(lambda i: np.median(e[i]), all_)
    dd = e - ref["err"]
    dlo, dhi = ci(lambda i: np.median(dd[i]), all_)
    print(f"| {n} | {np.median(e):.1f} ({lo:.0f}–{hi:.0f}) | {np.median(dd):+.1f} ({dlo:+.1f} to {dhi:+.1f}) | {(d2 <= 4.605).mean():.0%} "
          f"| {np.median(e[coastal]):.1f} km, {(d2[coastal] <= 4.605).mean():.0%} | {np.median(e[~coastal]):.1f} km, {(d2[~coastal] <= 4.605).mean():.0%} |")
