"""Honest 90% forecast areas: one scale k per forecast length and state (moving / stuck at the start), fitted on the
2014-17 forecasts (window A) and checked on 2010-13 (B). A forecast area is the ellipse d2 <= k * 4.605 around the cloud.

Usage: area_calibration.py OUT_DIR   -> writes OUT_DIR/area_scale.json and prints coverage before / after
"""
import json, os, sys
import numpy as np

S = sys.argv[1]
RUNS = {7: "{w}_mtc10_v4_d7_past", 30: "{w}_mtc10_v4_past", 90: "{w}_mtc10_v4_d90_past", 365: "{w}_mtc10h_d365_past"}
CHI90 = 4.605                                    # 90% of a 2-D Gaussian
out = {}
for d, r in RUNS.items():
    za, zb = (np.load(f"{S}/detail_x_{w}_{r.format(w=w)}.npz", allow_pickle=True) for w in "AB")
    out[d] = {}
    for nm, stuck in (("moving", False), ("stuck", True)):
        a, b = (z["d2"][(z["gpast"] == stuck) & np.isfinite(z["d2"])] for z in (za, zb))
        k = float(np.quantile(a, 0.9) / CHI90); out[d][nm] = round(k, 3)
        print(f"{d:4d} d {nm:6s} k {k:5.2f} | 2010-13 coverage {np.mean(b <= CHI90):.0%} -> {np.mean(b <= k * CHI90):.0%} (n {len(b)})")
json.dump(out, open(os.path.join(S, "area_scale.json"), "w"), indent=1)
assert all(0.1 < v < 10 for h in out.values() for v in h.values()), out
