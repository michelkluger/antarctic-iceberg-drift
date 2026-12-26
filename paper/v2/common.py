"""Independent rebuild for paper v2. Reads raw/ only; imports nothing from scripts/. States are judged from the past only."""
import glob, os, re, numpy as np, pandas as pd
from pyproj import Transformer
from scipy.ndimage import map_coordinates
R = "C:/Users/miche/iceberg-drift/"; RAW = R + "raw/"; OUT = R + "paper/v2/out/"; os.makedirs(OUT, exist_ok=True)
T0 = pd.Timestamp("1976-01-01"); LL = Transformer.from_crs(4326, 3031, always_xy=True); INV = Transformer.from_crs(3031, 4326, always_xy=True)
SENS = ["ascat", "qscat", "oscat", "seawinds", "nscat", "ers", "sass"]          # daily scatterometers; weekly analyst positions (nic) are not used

def dates(day): return T0 + pd.to_timedelta(np.asarray(day), "D")

def build_tracks():
    rows, n0 = [], {}
    for p in sorted(glob.glob(RAW + "byu_consolidated/updated7_consol/*.csv")):
        s = os.path.basename(p)[:-4]
        if not re.match(r"^[a-d]\d+[a-z]*\d*$", s): continue
        d = pd.read_csv(p); day = (pd.to_datetime(d.date.astype(int).astype(str), format="%Y%j") - T0).dt.days.values; left = np.ones(len(d), bool)
        size = d.size_1.where(d.size_1 > 0).ffill().values * 1.852 if "size_1" in d else np.full(len(d), np.nan)   # last length reported so far, km
        for k in SENS:
            if k + "_3" not in d: continue
            n0[k] = n0.get(k, 0) + int(((d[k + "_1"] != 0) & (d[k + "_3"] == 0)).sum())
            m = left & (d[k + "_3"].values == 1) & (d[k + "_1"].values != 0); left &= ~m
            rows.append(pd.DataFrame(dict(berg=s, family=re.match(r"^[a-d]\d+", s)[0], sensor=k, day=day[m], lat=d[k + "_1"].values[m], lon=d[k + "_2"].values[m], length=size[m])))
    f = pd.concat(rows, ignore_index=True); x, y = LL.transform(f.lon.values, f.lat.values); f["x"], f["y"] = x / 1000, y / 1000
    f["seg"] = f.berg + "/" + f.sensor; f = f.sort_values(["seg", "day"]).drop_duplicates(["seg", "day"]).reset_index(drop=True)
    print("filled-in days dropped, by sensor", n0); return f

class Tracks:
    def __init__(s, f):
        s.f = f; s.id, s.names = pd.factorize(f.seg); s.key = s.id.astype(np.int64) * 100000 + f.day.values; assert (np.diff(s.key) > 0).all()
        s.P = f[["x", "y"]].values; s.fam = f.groupby(s.id).family.first().values
    def at(s, seg, day, tol=0):
        out = np.full((len(seg), 2), np.nan)
        for o in sorted(range(-tol, tol + 1), key=abs):
            k = seg.astype(np.int64) * 100000 + day + o; i = np.clip(np.searchsorted(s.key, k), 0, len(s.key) - 1); h = (s.key[i] == k) & np.isnan(out[:, 0]); out[h] = s.P[i[h]]
        return out

_b = np.load(RAW + "bathy/depth_3031_10km.npz"); G = {k: _b[k].astype(float) for k in _b.files}      # checked against ETOPO in check_inputs.py
def bat(name, P): return map_coordinates(G[name], [(P[:, 1] + 5000) / 10, (P[:, 0] + 5000) / 10], order=1, mode="nearest")

class IceCover:
    def __init__(s):
        import netCDF4; c, m = [], []
        for f in sorted(glob.glob(RAW + "seaice/sic_*.nc")):
            d = netCDF4.Dataset(f); a = np.asarray(d["cdr_seaice_conc_monthly"][:], "f4"); a[(a < 0) | (a > 1)] = np.nan; t = netCDF4.num2date(d["time"][:], d["time"].units)
            c.append(a); m += [q.year * 12 + q.month - 1 for q in t]; s.x, s.y = np.asarray(d["xgrid"][:]) / 1000, np.asarray(d["ygrid"][:]) / 1000
        s.c = np.concatenate(c); s.m = np.array(m)
    def at(s, P, day):                      # real month only; NaN where there is no chart (no climatology fill)
        dt = dates(day); mo = dt.year.values * 12 + dt.month.values - 1; k = np.clip(np.searchsorted(s.m, mo), 0, len(s.m) - 1)
        i = np.clip(np.round((P[:, 0] - s.x[0]) / (s.x[1] - s.x[0])).astype(int), 0, len(s.x) - 1); j = np.clip(np.round((P[:, 1] - s.y[0]) / (s.y[1] - s.y[0])).astype(int), 0, len(s.y) - 1)
        return np.where(s.m[k] == mo, s.c[k, j, i], np.nan)

def boot(fam, stat, B=1000, seed=0):       # 95% interval, whole iceberg families resampled; stat takes row indices
    u, i = np.unique(fam.astype(str), return_inverse=True); ix = [np.flatnonzero(i == k) for k in range(len(u))]; r = np.random.default_rng(seed)
    return np.nanpercentile([stat(np.concatenate([ix[a] for a in r.integers(0, len(u), len(u))])) for _ in range(B)], [2.5, 97.5], axis=0)

def vcorr(U, V, fam, k, B=1000):           # vector correlation and slope of V on U, fast family bootstrap
    k = k & np.isfinite(U).all(1) & np.isfinite(V).all(1); u, i = np.unique(fam[k].astype(str), return_inverse=True)
    if k.sum() < 100 or len(u) < 5: return dict(n=int(k.sum()), fam=len(u))
    T = np.stack([np.bincount(i, q) for q in ((U[k] * V[k]).sum(1), (U[k] ** 2).sum(1), (V[k] ** 2).sum(1))]); J = np.random.default_rng(0).integers(0, len(u), (B, len(u))); s = T[:, J].sum(2); t = T.sum(1)
    c = lambda q: q[0] / np.sqrt(q[1] * q[2]); lo, hi = np.percentile(c(s), [2.5, 97.5]); a, b = np.percentile(s[0] / s[1], [2.5, 97.5])
    return dict(n=int(k.sum()), fam=len(u), corr=round(c(t), 3), lo=round(lo, 3), hi=round(hi, 3), slope=round(t[0] / t[1], 3), slo=round(a, 3), shi=round(b, 3))
