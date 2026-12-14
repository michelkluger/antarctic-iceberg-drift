"""Is the ~3-day velocity memory real, or made by satellite processing? Autocorrelation of daily steps, per satellite.

Moving bergs only (not stuck by the past 30 days), steps between fixes exactly 1 day apart; each track piece's mean
velocity is removed so the mean current doesn't count as memory. Position noise pushes lag 1 negative; positions
carried over between images (ERS 6-day, NSCAT 3-day cycle) push it positive. If ASCAT alone shows the same decay,
the memory is in the ocean, not in the processing.
Usage: acf_sensor.py OUT_DIR
"""
import sys
import numpy as np, pandas as pd
f = pd.read_parquet(f"{sys.argv[1]}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
f = f[~f.grounded.values].copy()                   # free-floating (any rule is fine here: this is a descriptive check)
f["dx"], f["dy"], f["dd"] = f.groupby("seg").x.diff(), f.groupby("seg").y.diff(), f.groupby("seg").day.diff()
f["piece"] = f.seg + "/" + (f.day // 120).astype(str)
st = f[f.dd == 1].copy()
st[["ux", "uy"]] = st[["dx", "dy"]] - st.groupby("piece")[["dx", "dy"]].transform("mean")
print("| Satellite | Daily steps | Zero steps | Mean step km | lag1 | lag2 | lag3 | lag5 | lag7 | e-fold days |\n|---|---|---|---|---|---|---|---|---|---|")
for s, g in st.groupby("sensor"):
    if len(g) < 2000: continue
    key = dict(zip(zip(g.seg, g.day), zip(g.ux, g.uy)))
    U = np.c_[g.ux, g.uy]; var = (U ** 2).sum(1).mean(); ac = {}
    for k in (1, 2, 3, 5, 7):
        prs = [(u, key[(sg, d + k)]) for sg, d, u in zip(g.seg, g.day, U) if (sg, d + k) in key]
        a = np.array([p[0] for p in prs]); b = np.array([p[1] for p in prs]); ac[k] = (a * b).sum(1).mean() / var
    pos = [k for k in (1, 2, 3, 5, 7) if ac[k] > 0]
    ef = -1 / np.polyfit([k for k in pos if k >= 2], np.log([ac[k] for k in pos if k >= 2]), 1)[0] if len([k for k in pos if k >= 2]) >= 2 else float("nan")
    print(f"| {s} | {len(g):,} | {np.mean(np.hypot(g.dx, g.dy) < 0.01):.0%} | {np.hypot(g.dx, g.dy).mean():.1f} | " + " | ".join(f"{ac[k]:+.2f}" for k in (1, 2, 3, 5, 7)) + f" | {ef:.1f} |")
