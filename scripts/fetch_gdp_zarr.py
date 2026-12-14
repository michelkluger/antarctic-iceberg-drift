"""NOAA Global Drifter Program hourly (AWS public zarr) -> raw/drifters/gdp_daily_s50.parquet:
one fix per drifter per day (00 UTC), south of 50S, 1987-now. Reads only lat/lon/time/drogue chunks.
Usage: fetch_gdp_zarr.py RAW_DIR
"""
import sys, numpy as np, pandas as pd, xarray as xr
from concurrent.futures import ThreadPoolExecutor
ds = xr.open_zarr("s3://noaa-oar-hourly-gdp-pds/latest/gdp-v2.01.1.zarr", storage_options={"anon": True}, decode_times=False)
N, C = ds.sizes["obs"], ds["lat"].encoding["chunks"][0]
start = np.r_[0, np.cumsum(ds.rowsize.values.astype(np.int64))]; ids = ds.id.values
assert start[-1] == N
def chunk(k):
    s = slice(k * C, min(N, (k + 1) * C)); lat = ds.lat[s].values
    m = lat <= -50
    if not m.any(): return None
    t = ds.time[s].values; m &= (np.round(t) % 86400 == 0)
    if not m.any(): return None
    i = np.nonzero(m)[0]
    return pd.DataFrame({"obs": i + s.start, "lat": lat[i], "lon": ds.lon[s].values[i], "time": t[i], "drogue": ds.drogue_status[s].values[i]})
nk = -(-N // C); parts = []
with ThreadPoolExecutor(8) as ex:
    for k, p in enumerate(ex.map(chunk, range(nk))):
        if p is not None: parts.append(p)
        if k % 50 == 0: print(f"chunk {k}/{nk} kept {sum(len(q) for q in parts)}", flush=True)
df = pd.concat(parts, ignore_index=True)
df["id"] = ids[np.searchsorted(start, df.obs.values, side="right") - 1]
df["time"] = pd.to_datetime(df.time, unit="s", utc=True)
assert df.lat.max() <= -50 and df.id.notna().all()
df.drop(columns="obs").to_parquet(f"{sys.argv[1]}/drifters/gdp_daily_s50.parquet")
print("done drifters", df.id.nunique(), "daily fixes", len(df), df.time.min(), df.time.max(), flush=True)
