"""ETOPO depth on the EPSG:3031 km grid used by the drift model: depth h (m, positive at sea), 50 km-smoothed hs and its slope.

Usage: bathy.py RAW_DIR   (reads RAW_DIR/bathy/etopo_s.nc, writes RAW_DIR/bathy/depth_3031_10km.npz)
Lookups (numpy or jax) via grid_at(xp, G, name, x) where x[..., 0:2] are km.
"""
import sys, os
import numpy as np

X0, DX, N = -5000.0, 10.0, 1001

def grid_at(xp, G, name, x):
    """Bilinear lookup of grid G[name] at km positions x (..., 2); clamps at the edge. Works with numpy and jax.numpy."""
    A = G[name]
    fx = xp.clip((x[..., 0] - X0) / DX, 0, N - 1.001); fy = xp.clip((x[..., 1] - X0) / DX, 0, N - 1.001)
    i, j = xp.floor(fx), xp.floor(fy); a, b = fx - i, fy - j
    i, j = i.astype(int), j.astype(int)
    return (A[j, i] * (1 - a) * (1 - b) + A[j, i + 1] * a * (1 - b) + A[j + 1, i] * (1 - a) * b + A[j + 1, i + 1] * a * b)

if __name__ == "__main__":
    from scipy.io import netcdf_file
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter
    from pyproj import Transformer
    raw = sys.argv[1]
    nc = netcdf_file(os.path.join(raw, "bathy", "etopo_s.nc"), mmap=False)
    lat, lon = nc.variables["latitude"][:].astype(float), nc.variables["longitude"][:].astype(float)
    alt = nc.variables["altitude"][:].astype(float)
    if lat[0] > lat[-1]: lat, alt = lat[::-1], alt[::-1]
    f = RegularGridInterpolator((lat, lon), alt, bounds_error=False, fill_value=np.nan)
    g = X0 + DX * np.arange(N); gx, gy = np.meshgrid(g, g)
    lo, la = Transformer.from_crs(3031, 4326, always_xy=True).transform(gx * 1000, gy * 1000)
    h = -f(np.c_[la.ravel(), lo.ravel()]).reshape(N, N)
    h = np.where(np.isnan(h), np.where(la.reshape(N, N) < -60, -1000.0, 4000.0), h)   # outside the download: interior land / deep ocean north of 40 S
    hs = gaussian_filter(np.clip(h, 0, None), 5)      # 50 km smoothing, land counted as 0 m
    sy, sx = np.gradient(hs, DX)                       # m per km
    np.savez_compressed(os.path.join(raw, "bathy", "depth_3031_10km.npz"), h=h.astype(np.float32), hs=hs.astype(np.float32),
                        gx=sx.astype(np.float32), gy=sy.astype(np.float32))
    G = dict(h=h, hs=hs)
    for p, name in [((0, 0), "pole"), ((-2100, 1050), "Weddell Sea"), ((300, 2200), "Kerguelen-ish")]:
        print(name, p, "depth", float(grid_at(np, G, "h", np.array(p, float))), "m")
