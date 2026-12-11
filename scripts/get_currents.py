"""Monthly ocean currents (GLORYS, Copernicus Marine) averaged over 0-250 m, the keel layer of large bergs.

Usage: get_currents.py RAW_DIR FIRST_YEAR LAST_YEAR
Writes RAW_DIR/currents/glorys_YYYY.npz (lat, lon at 0.5 deg, month, u, v in m/s); needs `copernicusmarine login` first.
"""
import os, sys
import numpy as np, xarray as xr, copernicusmarine as cm

raw, y0, y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = os.path.join(raw, "currents"); os.makedirs(out, exist_ok=True)
for y in range(y0, y1 + 1):
    dst = os.path.join(out, f"glorys_{y}.npz")
    if os.path.exists(dst):
        continue
    nc = cm.subset(dataset_id="cmems_mod_glo_phy-all_my_0.25deg_P1M-m", variables=["uo_glor", "vo_glor"],
                   minimum_latitude=-80, maximum_latitude=-45, minimum_depth=0, maximum_depth=250,
                   start_datetime=f"{y}-01-01", end_datetime=f"{y}-12-31", output_directory=out,
                   output_filename=f"tmp_{y}.nc", overwrite=True).file_path
    with xr.open_dataset(nc) as d:
        dz = np.gradient(d.depth.values)                       # layer thickness weights
        w = xr.DataArray(dz / dz.sum(), dims="depth", coords={"depth": d.depth})
        u = (d.uo_glor.fillna(0) * w).sum("depth") / (d.uo_glor.notnull() * w).sum("depth")   # mean over the wet layers
        v = (d.vo_glor.fillna(0) * w).sum("depth") / (d.vo_glor.notnull() * w).sum("depth")
        u = u.coarsen(latitude=2, longitude=2, boundary="trim").mean(); v = v.coarsen(latitude=2, longitude=2, boundary="trim").mean()
        np.savez_compressed(dst, lat=u.latitude.values, lon=u.longitude.values, month=d.time.dt.month.values,
                            u=u.values.astype("f4"), v=v.values.astype("f4"))
    os.remove(nc)
    print(y, "done", flush=True)
