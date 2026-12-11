"""Seabed or sea ice? Share of "stuck" positions (moved < 15 km in 30 days) by smoothed seabed depth x monthly
sea-ice concentration. Stuck over deep water under heavy ice = held by ice, not by the seabed. Usage: stuck_split.py OUT_DIR RAW_DIR"""
import sys, os, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bathy import grid_at
SRC, RAW = sys.argv[1:3]
class Ice:
    def __init__(self):
        import netCDF4
        fs = sorted(glob.glob(f"{RAW}/seaice/sic_*.nc"))
        self.ok = len(fs) > 0
        if not self.ok:
            return
        cs, ms = [], []
        for f in fs:
            d = netCDF4.Dataset(f)
            c = np.asarray(d["cdr_seaice_conc_monthly"][:], dtype=np.float32)
            c[(c < 0) | (c > 1)] = np.nan
            t = netCDF4.num2date(d["time"][:], d["time"].units)
            cs.append(c); ms += [x.year * 12 + x.month - 1 for x in t]
            self.xg, self.yg = np.asarray(d["xgrid"][:]) / 1000, np.asarray(d["ygrid"][:]) / 1000
        self.c, self.month = np.concatenate(cs), np.array(ms)
        clim = np.stack([np.nanmean(self.c[self.month % 12 == k], 0) for k in range(12)])
        self.clim = clim
    def at(self, x, y, day, clim=False):
        dt = pd.Timestamp("1976-01-01") + pd.to_timedelta(np.atleast_1d(day), "D")
        mo = (dt.year * 12 + dt.month - 1).values
        xi = np.clip(np.round((x - self.xg[0]) / (self.xg[1] - self.xg[0])).astype(int), 0, len(self.xg) - 1)
        yi = np.clip(np.round((y - self.yg[0]) / (self.yg[1] - self.yg[0])).astype(int), 0, len(self.yg) - 1)
        k = np.searchsorted(self.month, mo); k = np.clip(k, 0, len(self.month) - 1)
        have = self.month[k] == mo
        val = np.where(have & (not clim), self.c[k, yi, xi], self.clim[mo % 12, yi, xi])
        return np.nan_to_num(val, nan=0.0)

fx = pd.read_parquet(f"{SRC}/fixes.parquet")
B = np.load(os.path.join(RAW, "bathy", "depth_3031_10km.npz")); G = {k: B[k].astype(float) for k in B.files}
hs = grid_at(np, G, "hs", fx[["x", "y"]].values)
ice = Ice(); sic = ice.at(fx.x.values, fx.y.values, fx.day.values)
ok = np.isfinite(sic); print(f"positions with sea-ice data: {ok.mean():.0%} of {len(fx)}")
d = pd.DataFrame({"depth": pd.cut(hs, [-1e9, 400, 1000, 2000, 1e9], labels=["<400 m", "400-1000", "1000-2000", ">2000"]),
                  "ice": pd.cut(sic, [-0.01, 0.15, 0.7, 1.01], labels=["open <15%", "loose 15-70%", "pack >70%"]), "stuck": fx.grounded.values})[ok]
t = d.groupby(["depth", "ice"], observed=True).stuck.agg(["mean", "size"]).unstack("ice")
print("share stuck (and n positions):"); print(t["mean"].round(2).to_string()); print(t["size"].to_string())
s = d[d.stuck]; deep_pack = ((s.depth.isin(["1000-2000", ">2000"])) & (s.ice == "pack >70%")).mean()
print(f"of all stuck positions: {(s.depth == '<400 m').mean():.0%} over < 400 m, {deep_pack:.0%} over > 1000 m in pack ice")
