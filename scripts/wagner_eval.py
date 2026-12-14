"""Wagner, Dell & Eisenman (2017) physics baseline on the experiments.py start set of any window and horizon
(starts=past). Variants: currents + known wind, and currents only; each with land cells as 0 (as wagner_final.py) or
filled from the nearest ocean cell ("fill"). GLORYS monthly 0-250 m means on a 0.5 deg grid, 2014-2025.
Usage: wagner_eval.py OUT_DIR RAW_DIR WIN DAYS REF_RUN [STEP]   (REF_RUN: the SFI run with the same starts, after detail_x_{WIN}_)"""
import sys, os
import numpy as np, pandas as pd
from pyproj import Transformer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from currents import Currents
from wind import Wind
src, raw, WIN, DAYS, REF = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
STEP, KM_PER_MS = (int(sys.argv[6]) if len(sys.argv) > 6 else 15), 86.4
V0Y, V1Y = {"A": (2014, 2017), "B": (2010, 2013), "F": (2018, 2026)}[WIN]
DSUF = "" if DAYS == 30 else f"_d{DAYS}"
fx = pd.read_parquet(f"{src}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
fx["L"] = (fx.length_nm * 1.852).where(fx.length_nm > 0); fx["L"] = fx.groupby("name").L.transform(lambda s: s.ffill().bfill())
yv = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day, "D")).dt.year.values
seg, day, X = fx.seg.values, fx.day.values, fx[["x", "y"]].values
end = {(s_, d_): k_ for k_, (s_, d_) in enumerate(zip(seg, day))}
S = [(a, end[(seg[a], day[a] + DAYS)]) for _, gg in fx[(yv >= V0Y) & (yv <= V1Y)].groupby("seg") for a in gg.index.values[::STEP] if (seg[a], day[a] + DAYS) in end]
ref = np.load(f"{src}/detail_x_{WIN}_{REF}.npz", allow_pickle=True)
a0, a1 = np.array([p[0] for p in S]), np.array([p[1] for p in S])
assert len(S) == len(ref["err"]) and np.allclose(X[a1], ref["xe"]), "not the experiments.py start set"
wind = Wind(raw); to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
RA, RW, RI, CA, CW, OM = 1.2, 1027.0, 850.0, 0.9, 1.3, 7.2921e-5
GAM = np.sqrt(RA * (RW - RI) / (RW * RI) * CA / CW)
Lk = np.where(np.isfinite(fx.L.values[a0]), fx.L.values[a0], np.nanmedian(fx.L))
def velocity(cur, x, d, use_wind):
    yrmo = pd.to_datetime("1976-01-01") + pd.to_timedelta(d, "D"); key = yrmo.year.values * 100 + yrmo.month.values
    vw = np.zeros_like(x)
    for k in np.unique(key):                 # Currents.at takes one day: group the starts by month
        m = key == k; vw[m] = cur.at(x[m, 0], x[m, 1], int(d[m][0]))
    if not use_wind: return vw
    va = np.nan_to_num(wind.at(x[:, 0], x[:, 1], d)) / KM_PER_MS          # km/day -> m/s
    lat = to_ll.transform(x[:, 0] * 1000, x[:, 1] * 1000)[1]; f = 2 * OM * np.sin(np.radians(lat))
    lam = np.maximum(GAM * CW / (np.pi * np.abs(f)) * np.hypot(*va.T) / (0.4 * Lk * 1000), 1e-3)
    q = np.sqrt(1 + 4 * lam ** 4); al = (1 - q) / (2 * lam ** 3)
    be = np.sqrt(np.maximum((1 + lam ** 4) * q - 3 * lam ** 4 - 1, 0)) / (np.sqrt(2) * lam ** 3)
    return vw + GAM * (np.sign(f)[:, None] * al[:, None] * np.stack([-va[:, 1], va[:, 0]], -1) + be[:, None] * va) * KM_PER_MS
for fill in (False, True):
    cur = Currents(raw, fill=fill)
    for use_wind in (True, False):
        x = X[a0].astype(float).copy()
        for t in range(DAYS):
            x = x + velocity(cur, x, day[a0] + t, use_wind)
        err = np.hypot(*(X[a1] - x).T)
        tag = "wagner" + ("_fill" if fill else "") + ("" if use_wind else "_cur")
        np.savez(f"{src}/detail_x_{WIN}_{tag}_past{DSUF}.npz", err=err, d2=np.full(len(S), np.inf), x0=ref["x0"], seg=ref["seg"], xe=ref["xe"], mu=x,
                 **{k: ref[k] for k in ("gpast", "gfut", "day0")})
        gp = ref["gpast"].astype(bool)
        print(f"{WIN} {DAYS:3d} d {tag:18s} median all {np.median(err):6.1f}  moving {np.median(err[~gp]):6.1f}  stuck {np.median(err[gp]):6.1f}", flush=True)
