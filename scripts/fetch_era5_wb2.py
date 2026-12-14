"""ERA5 10 m wind from Google's public WeatherBench2 copy (no key, no queue): daily mean of 00/06/12/18 UTC on its
1.5 deg grid south of 43.5 S -> raw/wind/era5_YEAR.npz, same layout as fetch_era5.py (lat descending, lon 0..358.5,
day = days since 1976-01-01, u/v in m/s), read by wind.Wind(raw, "era5"). Data end 2023-01-10. Skips years on disk.
Usage: fetch_era5_wb2.py RAW_DIR YEAR0 YEAR1 [OUT_DIR]   (OUT_DIR default RAW_DIR/wind)
"""
import os, sys
import numpy as np, pandas as pd, xarray as xr

RAW, Y0, Y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
OUT = sys.argv[4] if len(sys.argv) > 4 else os.path.join(RAW, "wind"); os.makedirs(OUT, exist_ok=True)
URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
ds = xr.open_zarr(URL, storage_options={"token": "anon"})[["10m_u_component_of_wind", "10m_v_component_of_wind"]]
ds = ds.sel(latitude=slice(-90, -43.5))
for y in range(Y0, Y1 + 1):
    dst = os.path.join(OUT, f"era5_{y}.npz")
    if os.path.exists(dst):
        print(f"{y}: exists", flush=True); continue
    d = ds.sel(time=slice(f"{y}-01-01", f"{y}-12-31T18")).resample(time="1D").mean().load()
    U = d["10m_u_component_of_wind"].transpose("time", "latitude", "longitude").values[:, ::-1].astype(np.float32)
    V = d["10m_v_component_of_wind"].transpose("time", "latitude", "longitude").values[:, ::-1].astype(np.float32)
    lat, lon = d.latitude.values[::-1], d.longitude.values
    day = (pd.to_datetime(d.time.values) - pd.Timestamp("1976-01-01")).days.values
    assert np.all(np.diff(day) == 1) and lat[0] > lat[-1] and lon[0] == 0 and np.isfinite(U).all(), f"{y}: bad grid or gaps"
    np.savez_compressed(dst, day=day, lat=lat, lon=lon, u=U, v=V)
    print(f"{y}: {len(day)} days, grid {U.shape[1:]}, u mean {U.mean():.2f} m/s", flush=True)
sys.stdout.flush(); os._exit(0)                  # gcsfs threads can keep Python alive after the last year
