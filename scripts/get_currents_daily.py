"""Daily ocean currents (GLORYS, Copernicus Marine, 0.25 deg) at 108 m, mid keel of large bergs.

Usage: get_currents_daily.py RAW_DIR FIRST_YEAR LAST_YEAR
Writes RAW_DIR/currents_daily/Y0_Y1.npy (day, lat, lon, [u, v]; mm/s as int16, -32768 = land) and Y0_Y1_axes.npz (day = days since 1976-01-01, lat, lon).
Reads whole time strips one longitude band at a time: the server stores 5 years per 4 x 8 degree tile, so this is far faster than month by month. Resumes by band.
"""
import os, sys, time
import numpy as np, pandas as pd, copernicusmarine as cm

raw, y0, y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); out = os.path.join(raw, "currents_daily"); os.makedirs(out, exist_ok=True); base = os.path.join(out, f"{y0}_{y1}")
ds = cm.open_dataset(dataset_id="cmems_mod_glo_phy-all_my_0.25deg_P1D-m", variables=["uo_glor", "vo_glor"], minimum_latitude=-80, maximum_latitude=-45,
                     minimum_depth=100, maximum_depth=115, start_datetime=f"{y0}-01-01", end_datetime=f"{y1}-12-31", service="arco-time-series", chunk_size_limit=0).isel(depth=0)
day = (pd.DatetimeIndex(ds.time.values).normalize() - pd.Timestamp("1976-01-01")).days.values; assert np.all(np.diff(day) == 1) and len(day) == len(pd.date_range(f"{y0}-01-01", f"{y1}-12-31"))
nla, nlo = ds.sizes["latitude"], ds.sizes["longitude"]; done = base + "_done.txt"; have = set(open(done).read().split()) if os.path.exists(done) and os.path.exists(base + ".npy") else set()
np.savez(base + "_axes.npz", day=day, lat=ds.latitude.values, lon=ds.longitude.values)
A = np.lib.format.open_memmap(base + ".npy", mode="r+" if have else "w+", dtype="i2", shape=(len(day), nla, nlo, 2))
print("days", len(day), "level", float(ds.depth), "bands done", len(have), flush=True)
for j in range(0, nlo, 32):
    if str(j) in have: continue
    t0 = time.time()
    for k in range(5):
        try: d = ds.isel(longitude=slice(j, j + 32)).load(); break
        except Exception as e:
            if k == 4: raise
            print("retry", j, type(e).__name__, flush=True); time.sleep(20 * (k + 1))
    for c, v in enumerate(("uo_glor", "vo_glor")): a = d[v].transpose("time", "latitude", "longitude").values; A[:, :, j:j + 32, c] = np.where(np.isfinite(a), np.round(a * 1000), -32768)
    A.flush(); open(done, "a").write(f"{j}\n"); print(f"band {j // 32 + 1} of {-(-nlo // 32)}: {time.time() - t0:.0f} s", flush=True)
