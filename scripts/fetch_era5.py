"""ERA5 10 m wind (Copernicus CDS), daily mean of 00/06/12/18 UTC on a 1 deg grid south of 44 S -> raw/wind/era5_YEAR.npz.

Same layout as the NCEP files (lat descending, lon 0..359, day = days since 1976-01-01, u/v in m/s), read by wind.Wind(raw, "era5").
Needs ~/.cdsapirc (free CDS account, ERA5 licence accepted). Skips years already on disk; the raw NetCDF is deleted after conversion.
Usage: fetch_era5.py RAW_DIR YEAR0 YEAR1 [THREADS]
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

RAW, Y0, Y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); NT = int(sys.argv[4]) if len(sys.argv) > 4 else 4
OUT = os.path.join(RAW, "wind"); os.makedirs(OUT, exist_ok=True)

def one(y, days=None):
    import cdsapi, netCDF4
    dst = os.path.join(OUT, f"era5_{y}.npz")
    if os.path.exists(dst) and days is None:
        return f"{y}: exists"
    nc = os.path.join(OUT, f"era5_{y}{'_test' if days else ''}.nc")
    cdsapi.Client(quiet=True).retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"], "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "year": [str(y)], "month": [f"{m:02d}" for m in range(1, 13)] if not days else ["01"],
        "day": [f"{d:02d}" for d in range(1, 32)] if not days else [f"{d:02d}" for d in days],
        "time": ["00:00", "06:00", "12:00", "18:00"], "area": [-44, -180, -80, 180], "grid": [1.0, 1.0],
        "data_format": "netcdf", "download_format": "unarchived"}, nc)
    d = netCDF4.Dataset(nc)
    tname = "valid_time" if "valid_time" in d.variables else "time"
    t = netCDF4.num2date(d[tname][:], d[tname].units, only_use_cftime_datetimes=False)
    lat, lon = np.asarray(d["latitude"][:]), np.asarray(d["longitude"][:]) % 360
    u, v = np.asarray(d["u10"][:], np.float32), np.asarray(d["v10"][:], np.float32); d.close()
    day = ((pd.to_datetime([str(x) for x in t]).normalize() - pd.Timestamp("1976-01-01")).days).values
    o = np.argsort(lon, kind="stable"); u, v, lon = u[..., o], v[..., o], lon[o]          # lon 0..359 like NCEP
    if lat[0] < lat[-1]: u, v, lat = u[:, ::-1], v[:, ::-1], lat[::-1]                       # lat descending like NCEP
    ud = np.unique(day); U = np.stack([u[day == k].mean(0) for k in ud]); V = np.stack([v[day == k].mean(0) for k in ud])
    assert np.all(np.diff(ud) == 1) and np.allclose(np.diff(lon), 1.0), "gaps in days or longitudes"
    if days: os.remove(nc); return f"test ok: {len(ud)} days, grid {U.shape[1:]}, lat {lat[0]}..{lat[-1]}, u mean {U.mean():.2f} m/s"
    np.savez_compressed(dst, day=ud, lat=lat, lon=lon, u=U, v=V); os.remove(nc)
    return f"{y}: {len(ud)} days"

if __name__ == "__main__":
    if Y0 == 0:                                   # key check: two days only
        print(one(2014, days=[1, 2])); sys.exit()
    with ThreadPoolExecutor(NT) as ex:
        for r in ex.map(one, range(Y0, Y1 + 1)):
            print(r, flush=True)
