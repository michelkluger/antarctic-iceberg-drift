"""Monthly ocean temperature (GLORYS, Copernicus Marine, 0.25 deg), 80-60 S. Usage: get_temp_monthly.py RAW_DIR. Writes RAW_DIR/temp_monthly.npz: t100 (mean of levels to 100 m), t200 (deg C), month (year*12+m-1), lat, lon."""
import os, sys, time, numpy as np, pandas as pd, copernicusmarine as cm
raw = sys.argv[1]
ds = cm.open_dataset(dataset_id="cmems_mod_glo_phy-all_my_0.25deg_P1M-m", variables=["thetao_glor"], minimum_latitude=-80, maximum_latitude=-60, minimum_depth=0, maximum_depth=230, service="arco-time-series", chunk_size_limit=0)
z = ds.depth.values; up = [int(np.argmin(abs(z - q))) for q in (1, 25, 50, 100)]; lo = int(np.argmin(abs(z - 200))); lev = sorted(set(up + [lo])); print("levels", z[lev], ds.sizes, str(ds.time.values[0])[:10], str(ds.time.values[-1])[:10], flush=True)
T = pd.DatetimeIndex(ds.time.values); n = (len(T), ds.sizes["latitude"], ds.sizes["longitude"]); a, b = np.full(n, np.nan, "f4"), np.full(n, np.nan, "f4"); t0 = time.time()
for j in range(0, n[2], 96):
    for k in range(5):
        try: d = ds.thetao_glor.isel(depth=lev, longitude=slice(j, j + 96)).transpose("time", "depth", "latitude", "longitude").load().values; break
        except Exception as e:
            if k == 4: raise
            print("retry", j, type(e).__name__, flush=True); time.sleep(15 * (k + 1))
    with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); a[:, :, j:j + 96] = np.nanmean(d[:, [lev.index(q) for q in set(up)]], 1); b[:, :, j:j + 96] = d[:, lev.index(lo)]
    print(j, round(time.time() - t0), "s", flush=True)
np.savez_compressed(os.path.join(raw, "temp_monthly.npz"), t100=a, t200=b, month=T.year.values * 12 + T.month.values - 1, lat=ds.latitude.values, lon=ds.longitude.values); print("saved")
