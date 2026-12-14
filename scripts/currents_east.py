"""What is peculiar about East Antarctic currents? GLORYS monthly currents (0-250 m, 2014-2025) along the berg routes, by sector.

speed = mean current speed; wander = month-to-month departures from the monthly climatology (std, km/day), i.e. eddies and meanders lasting weeks;
steady = |mean vector| / mean |vector| (1 = always the same direction). Also a polar map of wander / speed.
Usage: currents_east.py RAW_DIR OUT_DIR PNG
"""
import numpy as np, pandas as pd, glob, sys
from scipy.spatial import cKDTree
from pyproj import Transformer
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RAW, SRC, PNG = sys.argv[1:4]
U, V, M = [], [], []
for fn in sorted(glob.glob(f"{RAW}/currents/glorys_*.npz")):
    z = np.load(fn); U.append(z["u"]); V.append(z["v"]); M.append(z["month"]); lat, lon = z["lat"], z["lon"]
U, V, M = np.concatenate(U) * 86.4, np.concatenate(V) * 86.4, np.concatenate(M)        # km/day
LO, LA = np.meshgrid(lon, lat)
x, y = Transformer.from_crs(4326, 3031, always_xy=True).transform(LO, LA); x, y = x / 1000, y / 1000
f = pd.read_parquet(f"{SRC}/fixes.parquet"); f = f[~f.grounded]
near = cKDTree(f[["x", "y"]].values).query(np.c_[x.ravel(), y.ravel()], distance_upper_bound=40)[0].reshape(x.shape) < 40   # grid points on berg routes
cu = np.stack([np.nanmean(U[M == k], 0) for k in range(1, 13)]); cv = np.stack([np.nanmean(V[M == k], 0) for k in range(1, 13)])
au, av = U - cu[M - 1], V - cv[M - 1]
speed = np.hypot(np.nanmean(U, 0), np.nanmean(V, 0))
wander = np.sqrt(np.nanmean(au ** 2 + av ** 2, 0))
steady = speed / np.nanmean(np.hypot(U, V), 0)
seas = np.sqrt(np.nanmean((cu - np.nanmean(cu, 0)) ** 2 + (cv - np.nanmean(cv, 0)) ** 2, 0))
lon360 = (LO + 360) % 360; sec = (lon360 // 45).astype(int)
NAMES = ["0-45E", "45-90E", "90-135E", "135-180E", "180-135W", "135-90W", "90-45W", "45-0W"]
rows = []
for s in range(8):
    m = near & (sec == s) & np.isfinite(speed)
    rows.append(dict(sector=NAMES[s], cells=int(m.sum()), speed=np.median(speed[m]), wander=np.median(wander[m]), seasonal=np.median(seas[m]), wander_per_speed=np.median(wander[m] / np.maximum(speed[m], 0.5)), steady=np.median(steady[m])))
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("km/day; wander = std of month-to-month anomalies; seasonal = size of the average yearly cycle; steady 1 = same direction every month")
fig, ax = plt.subplots(1, 2, figsize=(13, 6.2))
for a, val, t, vmax in ((ax[0], speed, "Mean current 0-250 m (km/day)", 15), (ax[1], wander / np.maximum(speed, 0.5), "Wander / mean speed (eddies vs steady flow)", 3)):
    a.scatter(f.x.values[::20], f.y.values[::20], s=0.3, c="#bbbbbb")
    pc = a.pcolormesh(x, y, np.where(near, val, np.nan), cmap="viridis", vmin=0, vmax=vmax, shading="auto")
    for s in range(8):
        th = np.radians(s * 45); a.plot([0, 3600 * np.sin(th)], [0, 3600 * np.cos(th)], c="k", lw=0.5, alpha=0.4)
        th2 = np.radians(s * 45 + 22.5); a.text(3900 * np.sin(th2), 3900 * np.cos(th2), NAMES[s], ha="center", va="center", fontsize=8)
    a.set_aspect("equal"); a.set_xlim(-4300, 4300); a.set_ylim(-4300, 4300); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=10)
    plt.colorbar(pc, ax=a, shrink=0.7)
plt.tight_layout(); plt.savefig(PNG, dpi=110)
