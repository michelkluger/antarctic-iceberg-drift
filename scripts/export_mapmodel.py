"""Map model: momentum parameters by sea-ice class and berg size, plus monthly sea-ice climatology on the page grid.

Usage: export_mapmodel.py out/forces raw out/forces/model.json   (after spread_experiments.py ... 8a)
"""
import json, sys
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], *sys.argv[3:]]
src, raw, out = sys.argv[1:4]
import glob, netCDF4
cs, ms = [], []
for f in sorted(glob.glob(f"{raw}/seaice/sic_*.nc")):
    d = netCDF4.Dataset(f)
    c = np.asarray(d["cdr_seaice_conc_monthly"][:], dtype=np.float32); c[(c < 0) | (c > 1)] = np.nan
    cs.append(c); ms += [t.month - 1 for t in netCDF4.num2date(d["time"][:], d["time"].units)]
    xg, yg = np.asarray(d["xgrid"][:]) / 1000, np.asarray(d["ygrid"][:]) / 1000
c, ms = np.concatenate(cs), np.array(ms)
grid = json.load(open(f"{src}/forces.json"))["grid"]
g = grid["x0"] + grid["step"] * np.arange(grid["n"])
P = np.array([(x, y) for y in g for x in g])
xi = np.clip(np.round((P[:, 0] - xg[0]) / (xg[1] - xg[0])).astype(int), 0, len(xg) - 1)
yi = np.clip(np.round((P[:, 1] - yg[0]) / (yg[1] - yg[0])).astype(int), 0, len(yg) - 1)
valid = np.array([v is not None for v in grid["fx"]])
sic = []
for k in range(12):
    clim = np.nanmean(c[ms == k], 0)[yi, xi]
    sic.append([int(round(100 * v)) if ok and np.isfinite(v) else 0 for v, ok in zip(clim, valid)])
mm = json.load(open(f"{src}/map_model.json"))
mm["size_edges_km"] = [min(v, 1e9) for v in mm["size_edges_km"]]          # JSON has no Infinity
v = json.load(open(f"{src}/spread_experiments.json"))
json.dump({"params": mm, "sic": sic, "validation": v}, open(out, "w"), separators=(",", ":"))
print("wrote", out, mm)
