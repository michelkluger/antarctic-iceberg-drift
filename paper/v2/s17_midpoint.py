"""Depth-contour results with each 10-day move placed at its start (w=0), midpoint (.5) or end (1). Rule in scripts/stopgo/PREREG.md, 2026-12-23. Reuses s3_drift.py; writes mid_*.csv, never the start-point files."""
import re
s = open("s3_drift.py").read()
old = 'P = a[["x", "y"]].values; V = (a[["x2", "y2"]].values - P) / 10;'; assert s.count(old) == 1 and s.count("a.x / 150") == 1 and s.count("a.y / 150") == 1
s = s.replace(old, 'P0 = a[["x", "y"]].values; V = (a[["x2", "y2"]].values - P0) / 10; P = P0 + WT * 10 * V; a["depth"], a["gx"], a["gy"] = bat("hs", P), bat("gx", P), bat("gy", P);').replace("a.x / 150", "P[:, 0] / 150").replace("a.y / 150", "P[:, 1] / 150").replace('to_csv(OUT + "', 'to_csv(OUT + f"mid{int(WT * 100)}_')
for w in (0, .5, 1): print("\n===== placed at", {0: "start", .5: "midpoint", 1: "end"}[w], flush=True); exec(compile(s, "s3", "exec"), {"WT": w})
import pandas as pd; O = "out/"; a, b = pd.read_csv(O + "contours.csv"), pd.read_csv(O + "mid0_contours.csv"); print("start rerun equals saved contours.csv:", ((a.select_dtypes("number") - b.select_dtypes("number")).abs().max().max()) < 1e-6)
