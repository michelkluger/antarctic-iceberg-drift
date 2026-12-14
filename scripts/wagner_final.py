"""Physics baseline on the final test: Wagner, Dell & Eisenman (2017) iceberg drift (GLORYS monthly currents 0-250 m
+ known daily NCEP wind) on the same 2018-2026 forecasts as experiments.py win=F (starts with currents: 2018-2025).
Paired against the SFI runs with a bootstrap over whole tracks. Usage: wagner_final.py OUT_DIR RAW_DIR"""
import sys, os
import numpy as np, pandas as pd
from pyproj import Transformer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from currents import Currents
from wind import Wind
src, raw = sys.argv[1:3]
DAYS, STEP, KM_PER_MS = 30, 15, 86.4
allfx = pd.read_parquet(f"{src}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
allfx["L"] = (allfx.length_nm * 1.852).where(allfx.length_nm > 0)
allfx["L"] = allfx.groupby("name").L.transform(lambda s: s.ffill().bfill())
PAST = "past" in sys.argv                    # every start, grounded or not (experiments.py starts=past)
fx = allfx if PAST else allfx[~allfx.grounded.values].reset_index(drop=True)
yv = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day, "D")).dt.year.values
S = []
for _, g in fx[(yv >= 2018) & (yv <= 2026)].groupby("seg"):
    d, idx = g.day.values, g.index.values
    for i in range(0, len(g), STEP):
        j = np.searchsorted(d, d[i] + DAYS)
        if j < len(g) and d[j] == d[i] + DAYS:
            S.append((idx[i], idx[j]))
ref = np.load(f"{src}/detail_x_F_F_ae_fine100_past.npz" if PAST else f"{src}/detail_x_F_F_combo.npz", allow_pickle=True)
assert len(S) == len(ref["err"]), "not the experiments.py forecast set"
X, day, seg = fx[["x", "y"]].values, fx.day.values, fx.seg.values
cur, wind = Currents(raw), Wind(raw); to_ll = Transformer.from_crs(3031, 4326, always_xy=True)
RA, RW, RI, CA, CW, OM = 1.2, 1027.0, 850.0, 0.9, 1.3, 7.2921e-5
GAM = np.sqrt(RA * (RW - RI) / (RW * RI) * CA / CW)
def step(x, d, Lkm):
    vw = cur.at(x[:, 0], x[:, 1], d)
    va = np.nan_to_num(wind.at(x[:, 0], x[:, 1], np.full(len(x), d))) / KM_PER_MS
    lat = to_ll.transform(x[:, 0] * 1000, x[:, 1] * 1000)[1]; f = 2 * OM * np.sin(np.radians(lat))
    Sz = 0.4 * Lkm * 1000; lam = np.maximum(GAM * CW / (np.pi * np.abs(f)) * np.hypot(*va.T) / Sz, 1e-3)
    q = np.sqrt(1 + 4 * lam ** 4); al = (1 - q) / (2 * lam ** 3)
    be = np.sqrt(np.maximum((1 + lam ** 4) * q - 3 * lam ** 4 - 1, 0)) / (np.sqrt(2) * lam ** 3)
    return vw + GAM * (np.sign(f)[:, None] * al[:, None] * np.stack([-va[:, 1], va[:, 0]], -1) + be[:, None] * va) * KM_PER_MS
Lmed = np.nanmedian(fx.L); err, ok, pos = [], [], []
for i0, i1 in S:
    x = X[i0][None].astype(float); Lk = fx.L.values[i0]; Lk = Lk if np.isfinite(Lk) else Lmed; good = True
    for t in range(DAYS):
        v = step(x, day[i0] + t, Lk)
        if not np.isfinite(v).all(): good = False; break
        x = x + v
    ok.append(good); err.append(np.hypot(*(X[i1] - x[0])) if good else np.nan); pos.append(x[0] if good else np.full(2, np.nan))
err, ok = np.array(err), np.array(ok)
if PAST:                                      # same start set as the SFI run; NaN where currents are missing (2026)
    xe = X[[b for _, b in S]]
    assert np.allclose(xe, ref["xe"]), "not the same forecast set"
    np.savez(f"{src}/detail_x_F_wagner_past.npz", err=err, d2=np.full(len(S), np.inf), x0=ref["x0"], seg=ref["seg"], xe=xe, mu=np.array(pos),
             **{k: ref[k] for k in ("gpast", "gfut", "day0")})
    print(f"{ok.sum()} of {len(S)} forecasts have currents; median {np.nanmedian(err):.1f} km"); sys.exit(0)
print(f"{ok.sum()} of {len(S)} forecasts have currents for all 30 days")
runs = {"Wagner 2017 (currents + known wind)": err}
for n in ("F_stays-put15", "F_F_bumps", "F_F_combo", "F_F_combo_wind"):
    runs[n] = np.load(f"{src}/detail_x_{n}.npz", allow_pickle=True)["err"]
segs = seg[[a for a, _ in S]]; us = np.unique(segs[ok]); rng = np.random.default_rng(0)
idx_of = {s: np.flatnonzero((segs == s) & ok) for s in us}
boots = [np.concatenate([idx_of[s] for s in rng.choice(us, len(us))]) for _ in range(2000)]
base = runs["F_F_combo"]
print("| Model | 30-day error | vs SFI bumps + depth (95% CI) |\n|---|---|---|")
for n, e in runs.items():
    dd = e - base; ci = np.percentile([np.median(dd[b]) for b in boots], [2.5, 97.5])
    print(f"| {n} | {np.median(e[ok]):.1f} km | {np.median(dd[ok]):+.1f} ({ci[0]:+.1f} to {ci[1]:+.1f}) |")
