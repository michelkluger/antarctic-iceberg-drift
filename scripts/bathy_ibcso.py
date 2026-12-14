"""IBCSO v2 ice-surface (WGS84, 500 m class) -> RAW/bathy/depth_3031_10km_ibcso.npz, same keys and smoothing as bathy.py (h, hs, gx, gy).
South of 50S from IBCSO (block-averaged to ~0.05 deg first), elsewhere the existing ETOPO grid. Usage: bathy_ibcso.py RAW_DIR"""
import sys, os, numpy as np, xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from pyproj import Transformer
raw = sys.argv[1]; X0, DX, N = -5000.0, 10.0, 1001
ds = xr.open_dataset(os.path.join(raw, "bathy", "ibcso", "IBCSO_v2_ice-surface_WGS84.nc"))
print(ds)
v = [k for k in ds.data_vars if ds[k].ndim == 2][0]; z = ds[v]
latn = [d for d in z.dims if "lat" in d.lower() or d.lower() == "y"][0]; lonn = [d for d in z.dims if d != latn][0]
fy = max(1, int(round(0.05 / abs(float(ds[latn][1] - ds[latn][0]))))); fx = max(1, int(round(0.05 / abs(float(ds[lonn][1] - ds[lonn][0])))))
zc = z.coarsen({latn: fy, lonn: fx}, boundary="trim").mean()
lat, lon, A = zc[latn].values.astype(float), zc[lonn].values.astype(float), zc.values.astype(float)
if lat[0] > lat[-1]: lat, A = lat[::-1], A[::-1]
print(f"variable {v}: coarsened by {fy} x {fx} -> {A.shape}, lat {lat.min():.2f}..{lat.max():.2f}, z {np.nanmin(A):.0f}..{np.nanmax(A):.0f} m")
f = RegularGridInterpolator((lat, lon), A, bounds_error=False, fill_value=np.nan)
g = X0 + DX * np.arange(N); gx, gy = np.meshgrid(g, g)
lo, la = Transformer.from_crs(3031, 4326, always_xy=True).transform(gx * 1000, gy * 1000)
h_ib = -f(np.c_[la.ravel(), lo.ravel()]).reshape(N, N)
old = np.load(os.path.join(raw, "bathy", "depth_3031_10km.npz")); h_old = old["h"].astype(float)
h = np.where(np.isfinite(h_ib) & (la <= -50), h_ib, h_old)
hs = gaussian_filter(np.clip(h, 0, None), 5); sy, sx = np.gradient(hs, DX)
sea = (h_old > 0) & np.isfinite(h_ib) & (la <= -50)
print(f"cells from IBCSO {np.mean(np.isfinite(h_ib) & (la <= -50)):.0%}; vs ETOPO at sea: median |diff| {np.median(np.abs(h - h_old)[sea]):.0f} m, "
      f"shallower than 600 m: ETOPO {np.mean(h_old[sea] < 600):.1%}, IBCSO {np.mean(h[sea] < 600):.1%}")
assert np.isfinite(h).all() and h.shape == (N, N)
np.savez_compressed(os.path.join(raw, "bathy", "depth_3031_10km_ibcso.npz"), h=h.astype(np.float32), hs=hs.astype(np.float32), gx=sx.astype(np.float32), gy=sy.astype(np.float32))
print("saved depth_3031_10km_ibcso.npz")
