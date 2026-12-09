"""Grids for the season and period fits, on the same grid as forces.json.

Usage: export_splits.py out/forces out/forces/splits.json
"""
import json, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from export_forces import Model, GRID
from fit_forces import in_subset

NAMES = ["DJF", "MAM", "JJA", "SON", "1978-2002", "2003-2009", "2011-2017", "2018-2026"]
MIN_NEAR = 15            # a subset holds ~1/4 of the data: 15 fixes within 150 km to show a cell

src, out = sys.argv[1:3]
base = json.load(open(f"{src}/forces.json"))["grid"]
g = base["x0"] + GRID * np.arange(base["n"])
P = np.array([(x, y) for y in g for x in g])
fixes = pd.read_parquet(f"{src}/fixes.parquet")
moving = fixes[~fixes.grounded]
res = {}
for name in NAMES:
    m = Model(f"{src}/fit_{name}.npz")
    sub = moving[in_subset(moving, name)]
    near = np.array([len(i) for i in cKDTree(sub[["x", "y"]].values).query_ball_point(P, 150.0)])
    ok = (near >= MIN_NEAR) & np.array([v is not None for v in base["fx"]])
    F, sd, D = m.drift(P), m.drift_sd(P), m.spread(P)
    q = lambda a: [round(float(v), 2) if k else None for v, k in zip(a, ok)]
    res[name] = {"fx": q(F[:, 0]), "fy": q(F[:, 1]), "sd": q(sd), "D": q(D), "fixes": int(len(sub)),
                 "bergs": int(sub.name.nunique()), "sensors": sorted(sub.sensor.unique().tolist())}
    s = np.hypot(F[ok, 0], F[ok, 1])
    print(f"{name:10s} fixes {len(sub):6d} cells {ok.sum():5d} median speed {np.median(s):.2f} km/day, median D {np.median(D[ok]):.1f}")
json.dump(res, open(out, "w"), separators=(",", ":"))
print("wrote", out)
