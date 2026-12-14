"""ERA5 10 m wind 2023+ from Google's ARCO copy (0.25 deg, hourly; ERA5T for the last months), averaged onto the
WeatherBench2 1.5 deg grid of fetch_era5_wb2.py so the years join without a seam. Daily mean of 00/06/12/18 UTC ->
OUT_DIR/era5_YEAR.npz (same layout). Starts with a check against WeatherBench2 on 2022-12-29..2023-01-09.
Usage: fetch_era5_arco.py OUT_DIR YEAR0 YEAR1
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, xarray as xr
t_start = time.time()
def say(*a): print(f"[{time.time() - t_start:5.0f}s]", *a, flush=True)

OUT, Y0, Y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); os.makedirs(OUT, exist_ok=True)
V = ["10m_u_component_of_wind", "10m_v_component_of_wind"]
A = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None,
                 storage_options={"token": "anon"})[V]
STOP = pd.Timestamp(A.attrs.get("valid_time_stop_era5t") or A.attrs["valid_time_stop"])
la, lo = A.latitude.values, A.longitude.values                   # 90..-90, 0..359.75
T0 = pd.Timestamp(str(A.time.values[0])); POOL = ThreadPoolExecutor(16)
say("ARCO open, valid to", STOP.date())
def read(v, t):                                                  # one hourly chunk = one global field
    i = int((t - T0) / pd.Timedelta(hours=1))
    return np.asarray(A[v].variable[i].values, np.float32)
LAT = np.arange(-43.5, -90.01, -1.5); LON = np.arange(0, 360, 1.5)
_ref = os.path.join(OUT, "era5_2022.npz")                         # reuse the WB2 file's exact grid so check_wind sees one grid
if os.path.exists(_ref): z = np.load(_ref); assert np.allclose(z["lat"], LAT) and np.allclose(z["lon"], LON); LAT, LON = z["lat"], z["lon"]  # target, lat descending like the other files

def weights(src, dst, wrap, area):
    """Conservative weights: a 1.5 deg cell c-0.75..c+0.75 takes 0.25 deg points inside, the two edge points at half."""
    W = np.zeros((len(dst), len(src)))
    for i, c in enumerate(dst):
        d = src - c
        if wrap: d = (d + 180) % 360 - 180
        w = np.where(np.abs(d) < 0.75 - 1e-9, 1.0, np.where(np.abs(np.abs(d) - 0.75) < 1e-9, 0.5, 0.0))
        if area: w = w * np.cos(np.radians(src)).clip(1e-6)
        W[i] = w / w.sum()
    return W
WLA, WLO = weights(la, LAT, False, True), weights(lo, LON, True, False)

def days(t0, t1):
    """Daily means on the 1.5 deg grid for whole days t0..t1."""
    out = {v: [] for v in V}; ds = pd.date_range(t0, t1, freq="D")
    for k in range(0, len(ds), 4):                               # 4 days = 32 chunks per request
        tt = [d + pd.Timedelta(hours=h) for d in ds[k:k + 4] for h in (0, 6, 12, 18)]
        for v in V:
            x = np.stack(list(POOL.map(lambda t: read(v, t), tt)))
            f = (WLA @ x @ WLO.T).reshape(-1, 4, len(LAT), len(LON)).mean(1)   # (32x721)(t,721,1440)(1440x240)
            out[v].append(f.astype(np.float32))
        if k % 60 == 0: say("  day", ds[k].date())
    return ds, np.concatenate(out["10m_u_component_of_wind"]), np.concatenate(out["10m_v_component_of_wind"])

assert pd.Timestamp(str(A.time.values[int((pd.Timestamp("2023-01-01") - T0) / pd.Timedelta(hours=1))])) == pd.Timestamp("2023-01-01"), "time axis not hourly"
# seam check against WeatherBench2 on its last days
W2 = xr.open_zarr("gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
                  storage_options={"token": "anon"})[V].sel(latitude=slice(-90, -43.5), time=slice("2022-12-29", "2023-01-09T18"))
w2 = W2.resample(time="1D").mean().load()
ds, U, _ = days("2022-12-29", "2023-01-09")
ref = w2[V[0]].transpose("time", "latitude", "longitude").values[:, ::-1]
diff = U - ref; r = np.corrcoef(U.ravel(), ref.ravel())[0, 1]
print(f"seam check: corr {r:.4f}, mean diff {diff.mean():+.3f} m/s, rms {np.sqrt((diff**2).mean()):.3f} m/s", flush=True)
assert r > 0.99 and np.sqrt((diff ** 2).mean()) < 0.5, "ARCO regrid does not match WeatherBench2"

for y in range(Y0, Y1 + 1):
    dst = os.path.join(OUT, f"era5_{y}.npz")
    if os.path.exists(dst): print(f"{y}: exists", flush=True); continue
    end = min(pd.Timestamp(f"{y}-12-31"), STOP.normalize() - pd.Timedelta(days=1))
    ds, U, Vv = days(f"{y}-01-01", end)
    day = (ds - pd.Timestamp("1976-01-01")).days.values
    ok = np.isfinite(U).all((1, 2)) & np.isfinite(Vv).all((1, 2))
    n = len(ok) if ok.all() else int(np.argmin(ok))       # newest ERA5T days can still be NaN: keep the full days before them
    if n < len(ok): print(f"{y}: NaN from {ds[n].date()}, keeping {n} days", flush=True)
    ds, day, U, Vv = ds[:n], day[:n], U[:n], Vv[:n]
    assert n > 0 and np.all(np.diff(day) == 1) and np.isfinite(U).all() and np.isfinite(Vv).all(), f"{y}: gaps or NaN"
    np.savez_compressed(dst, day=day, lat=LAT, lon=LON, u=U, v=Vv)
    print(f"{y}: {len(day)} days to {ds[-1].date()}, u mean {U.mean():.2f} m/s", flush=True)
sys.stdout.flush(); os._exit(0)                  # gcsfs threads can keep Python alive after the last year
