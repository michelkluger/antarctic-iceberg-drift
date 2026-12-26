from common import *
import netCDF4
from scipy.io import netcdf_file
nc = netcdf_file(RAW + "bathy/etopo_s.nc", mmap=False); la, lo, al = [nc.variables[k][:].astype(float) for k in ("latitude", "longitude", "altitude")]
r = np.random.default_rng(1); P = r.uniform(-4000, 4000, (4000, 2)); L, B = INV.transform(P[:, 0] * 1000, P[:, 1] * 1000); k = (B < -50) & (B > -78); i = np.abs(la[:, None] - B[k]).argmin(0); j = np.abs(lo[:, None] - L[k]).argmin(0); a = -al[i, j]; b = bat("h", P[k]); print("depth: raw ETOPO vs grid corr", np.corrcoef(a, b)[0, 1].round(4), "median abs diff m", np.median(abs(a - b)).round(1))
z = np.load(RAW + "icemotion.npz"); print("ice grid", z["x"][:3], z["y"][:3], z["day"][[0, -1]])
tl = Transformer.from_crs(4326, "+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km", always_xy=True); V = z["v"]
for f in ("19950715", "20050801", "20150901"):
    d = netCDF4.Dataset(RAW + f"icemotion/{f}.nc"); q = lambda k: np.ma.filled(d[k][0].astype("f8"), np.nan); k = (pd.Timestamp(f) - T0).days - z["day"][0]; A = V[k].astype(float); m = np.isfinite(q("dX"))
    out = [f, "archive equals raw", np.nanmax(abs(A[..., 0] - q("dX"))).round(3)]
    if "lat1" in d.variables:
        x0, y0 = tl.transform(np.ma.filled(d["lon"][:], np.nan).astype(float), np.ma.filled(d["lat"][:], np.nan).astype(float)); x1, y1 = tl.transform(q("lon1"), q("lat1")); out += ["dX/dY vs end points: corr", np.corrcoef((x1 - x0)[m], q("dX")[m])[0, 1].round(3), np.corrcoef((y1 - y0)[m], q("dY")[m])[0, 1].round(3)]
    else: out += [list(d.variables)]
    print(*out)
w = np.load(RAW + "wind/era5_2015.npz"); u = w["u"].mean(0); i = abs(w["lat"] + 52).argmin(); print("wind check: mean eastward wind at 52S m/s", u[i].mean().round(1), "at", w["lat"][abs(w["lat"] + 68).argmin()], u[abs(w["lat"] + 68).argmin()].mean().round(1))
