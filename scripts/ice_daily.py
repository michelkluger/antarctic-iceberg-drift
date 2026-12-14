"""Daily sea-ice concentration (EUMETSAT OSI SAF OSI-450-a to 2020, OSI-430-a after; 25 km EASE2) at every test forecast start.

Writes OUT_DIR/ice_daily_{NAME}.npz with, per window A/B/F, the ice fraction at the start point and the mean over the 3x3 cells around it (NaN when no file).
Usage: ice_daily.py OUT_DIR NAME
"""
import numpy as np, pandas as pd, sys, time, netCDF4
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
SRC, NAME = sys.argv[1], sys.argv[2]
T = "https://thredds.met.no/thredds/dodsC/osisaf/met.no/reprocessed/ice"
f = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
segv, fxv, fyv = f.seg.values, f.x.values, f.y.values
to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
to_la = Transformer.from_proj("+proj=longlat +datum=WGS84", "+proj=laea +lon_0=0 +datum=WGS84 +ellps=WGS84 +lat_0=-90.0", always_xy=True)
W = {}
for w in "ABF":
    a = np.load(f"{SRC}/detail_x_{w}_{w}_{NAME}.npz", allow_pickle=True); x0, seg = a["x0"], a["seg"]
    J = np.array([(lambda rows: rows[np.argmin(np.hypot(fxv[rows] - x0[i, 0], fyv[rows] - x0[i, 1]))])(np.where(segv == seg[i])[0]) for i in range(len(x0))])
    lon, lat = to_ll.transform(x0[:, 0] * 1000, x0[:, 1] * 1000); X, Y = to_la.transform(lon, lat)
    W[w] = dict(day=f.day.values[J], X=np.asarray(X) / 1000, Y=np.asarray(Y) / 1000)
days = np.unique(np.concatenate([W[w]["day"] for w in W]))
def url(dy):
    t = pd.Timestamp("1976-01-01") + pd.Timedelta(days=int(dy))
    return (f"{T}/conc_450a_files/{t:%Y/%m}/ice_conc_sh_ease2-250_cdr-v3p0_{t:%Y%m%d}1200.nc" if t.year <= 2020
            else f"{T}/conc_cra_files/{t:%Y/%m}/ice_conc_sh_ease2-250_icdr-v3p0_{t:%Y%m%d}1200.nc")
def get(dy):
    for k in range(4):
        try:
            d = netCDF4.Dataset(url(dy)); c = np.ma.filled(d.variables["ice_conc"][0].astype(float), np.nan) / 100; d.close(); return dy, c
        except (OSError, RuntimeError) as e:          # server hiccups: retry; a missing day: give up
            if "not found" in str(e).lower(): return dy, None
            time.sleep(2 + 3 * k)
    return dy, None
print(f"{len(days)} start days to fetch", flush=True)
G = {}
with ThreadPoolExecutor(4) as ex:
    for n, (dy, c) in enumerate(ex.map(get, days)):
        G[dy] = c
        if n % 200 == 0: print(f"  {n}/{len(days)}", flush=True)
out = {}
for w, d in W.items():
    ix = np.round((d["X"] + 5387.5) / 25).astype(int); iy = np.round((5387.5 - d["Y"]) / 25).astype(int)
    pt, m3 = np.full(len(ix), np.nan), np.full(len(ix), np.nan)
    for i in range(len(ix)):
        c = G.get(d["day"][i])
        if c is None: continue
        pt[i] = c[iy[i], ix[i]]; m3[i] = np.nanmean(c[iy[i] - 1:iy[i] + 2, ix[i] - 1:ix[i] + 2])
    out[f"{w}_pt"], out[f"{w}_m3"] = pt, m3
    print(w, f"have {np.isfinite(m3).mean():.0%}, median ice {np.nanmedian(m3):.2f}, share >= 0.86: {np.nanmean(m3 >= 0.86):.0%}")
np.savez(f"{SRC}/ice_daily_{NAME}.npz", **out)
