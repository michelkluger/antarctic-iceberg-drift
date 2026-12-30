"""ERA5 sea-level pressure, same source, grid and daily mean as fetch_era5_wb2.py -> raw/wind/slp_YEAR.npz (p in Pa).
Usage: fetch_slp_wb2.py YEAR0 YEAR1"""
import os, sys, numpy as np, pandas as pd, xarray as xr
OUT = "C:/Users/miche/iceberg-drift/raw/wind/"
ds = xr.open_zarr("gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr", storage_options={"token": "anon"})["mean_sea_level_pressure"].sel(latitude=slice(-90, -43.5))
for y in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    dst = OUT + f"slp_{y}.npz"
    if os.path.exists(dst): continue
    d = ds.sel(time=slice(f"{y}-01-01", f"{y}-12-31T18")).resample(time="1D").mean().load()
    p = d.transpose("time", "latitude", "longitude").values[:, ::-1].astype(np.float32); day = (pd.to_datetime(d.time.values) - pd.Timestamp("1976-01-01")).days.values
    assert (np.diff(day) == 1).all() and np.isfinite(p).all() and 9e4 < p.mean() < 1.05e5
    np.savez_compressed(dst, day=day, lat=d.latitude.values[::-1], lon=d.longitude.values, p=p); print(y, p.shape, round(float(p.mean())), flush=True)
sys.stdout.flush(); os._exit(0)
