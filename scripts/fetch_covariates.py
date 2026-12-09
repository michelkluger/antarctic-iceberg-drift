"""Download sea-ice concentration (NSIDC CDR v4, monthly, 50 km) and NCEP/NCAR daily 10 m wind south of 40S.

Usage: fetch_covariates.py raw/   -> raw/seaice/sic_YYYY.nc, raw/wind/ncep_YYYY.npz
"""
import os, sys, time, urllib.request
import numpy as np

out = sys.argv[1]
os.makedirs(f"{out}/seaice", exist_ok=True); os.makedirs(f"{out}/wind", exist_ok=True)
ICE = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/nsidcG02202v4shmday.nc?"
       "cdr_seaice_conc_monthly[({y}-01-01):1:({y}-12-31)][(4337500):2:(-3937500)][(-3937500):2:(3937500)]")
WIND = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.dailyavgs/surface_gauss/{v}.10m.gauss.{y}.nc"


def get(url, path, tries=4):
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, path + ".part"); os.replace(path + ".part", path); return True
        except Exception as e:
            print("retry", k, url[:90], e, flush=True); time.sleep(5 * (k + 1))
    return False


what = sys.argv[2] if len(sys.argv) > 2 else "both"
if what in ("both", "ice"):
    for y in range(1978, 2025):
        p = f"{out}/seaice/sic_{y}.nc"
        if not os.path.exists(p):
            print("ice", y, get(ICE.format(y=y), p), flush=True)
if what in ("both", "wind"):
    import netCDF4
    for y in range(1978, 2027):
        p = f"{out}/wind/ncep_{y}.npz"
        if os.path.exists(p):
            continue
        for k in range(4):
            try:
                du, dv = netCDF4.Dataset(WIND.format(v="uwnd", y=y)), netCDF4.Dataset(WIND.format(v="vwnd", y=y))
                lat = du["lat"][:]; sel = np.flatnonzero(lat <= -38)
                t = netCDF4.num2date(du["time"][:], du["time"].units)
                day = np.array([(np.datetime64(f"{d.year:04d}-{d.month:02d}-{d.day:02d}") - np.datetime64("1976-01-01")).astype(int) for d in t])
                u = du["uwnd"][:, sel[0]:sel[-1] + 1, :].astype(np.float32); v = dv["vwnd"][:, sel[0]:sel[-1] + 1, :].astype(np.float32)
                np.savez_compressed(p, u=u.filled(np.nan) if hasattr(u, "filled") else u, v=v.filled(np.nan) if hasattr(v, "filled") else v,
                                    lat=lat[sel], lon=du["lon"][:], day=day)
                print("wind", y, u.shape, flush=True); break
            except Exception as e:
                print("retry wind", y, k, e, flush=True); time.sleep(5 * (k + 1))
