"""Can measured quantities (berg size, sea-ice cover, water depth) explain why some bergs drift slower or faster than SFI predicts?

y = log(actual 30-day travel / SFI-predicted travel) per forecast. Fit y on candidate inputs on the 2010-13 + 2014-17 windows,
then scale the 2018-26 forecast clouds by exp(fitted y) and score once.
Usage: physmob.py OUT_DIR RAW_DIR NAME    (detail_x_{W}_{W}_{NAME}.npz for W in A, B, F)
"""
import numpy as np, pandas as pd, sys, os, glob, ast
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from bathy import grid_at
SRC, RAW, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
se = os.path.join(here, "spread_experiments.py")      # reuse its berg_size and Ice without running that script
ns = {"np": np, "pd": pd, "os": os, "glob": glob, "RAW": RAW, "__file__": se}
exec(compile(ast.Module([n for n in ast.parse(open(se, encoding="utf-8").read()).body if getattr(n, "name", "") in ("berg_size", "Ice")], []), se, "exec"), ns)
f = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
f["L"] = ns["berg_size"](f); ice = ns["Ice"]()
Gz = np.load(f"{RAW}/bathy/depth_3031_10km.npz"); G = {k: Gz[k].astype(float) for k in Gz.files}
yr = 1976 + f.day.values / 365.25; g = f.groupby("seg")
sp_ = np.hypot(g.x.diff(10).values, g.y.diff(10).values) / g.day.diff(10).values
segv, fxv, fyv = f.seg.values, f.x.values, f.y.values
D = {}
for w, TE in (("A", 2013), ("B", 2009), ("F", 2017)):
    a = np.load(f"{SRC}/detail_x_{w}_{w}_{NAME}.npz", allow_pickle=True)
    x0, xe, seg, cl = a["x0"], a["xe"], a["seg"], a["cl"].astype(float)
    J = np.array([(lambda rows: rows[np.argmin(np.hypot(fxv[rows] - x0[i, 0], fyv[rows] - x0[i, 1]))])(np.where(segv == seg[i])[0]) for i in range(len(x0))])
    tr = (yr <= TE) & ~f.grounded.values & np.isfinite(sp_); kd = cKDTree(f[["x", "y"]].values[tr]); trs = sp_[tr]
    sloc = np.array([max(np.median(trs[n]), 0.5) if len(n) > 20 else np.nan for n in kd.query_ball_point(x0, 100)])
    r = np.clip(np.nan_to_num(sp_[J] / sloc, nan=1.0), 0.2, 3)
    mu = cl.mean(1); pred, act = np.hypot(*(mu - x0).T), np.hypot(*(xe - x0).T)
    ok = a["err"] < 1e4
    D[w] = dict(x0=x0, xe=xe, seg=seg, cl=cl, ok=ok, err=a["err"],
        y=np.clip(np.log(np.maximum(act, 2) / np.maximum(pred, 2)), -2.5, 2.5),
        logr=np.log(r), L=f.L.values[J], sic=ice.at(x0[:, 0], x0[:, 1], f.day.values[J]), hs=grid_at(np, G, "hs", x0))
ID = np.load(f"{SRC}/ice_daily_{NAME}.npz") if os.path.exists(f"{SRC}/ice_daily_{NAME}.npz") else None   # from ice_daily.py
for w in D:
    m3 = ID[f"{w}_m3"] if ID is not None else np.full(len(D[w]["y"]), np.nan)
    D[w]["sicd"] = np.where(np.isfinite(m3), m3, D[w]["sic"]); D[w]["lock"] = (D[w]["sicd"] >= 0.86) * 1.0   # daily ice, monthly where the day is missing
Lmed = np.nanmedian(np.r_[D["A"]["L"], D["B"]["L"]])
for w in D:
    d = D[w]; d["Lknown"] = np.isfinite(d["L"]) * 1.0; d["logL"] = np.log(np.where(np.isfinite(d["L"]), d["L"], Lmed))
    d["deep"] = np.clip(d["hs"], 0, 5000) / 1000
print("Spearman correlation with log(actual / predicted travel):")
for w in "ABF":
    d = D[w]; m = d["ok"]
    print(f"  {w} n={m.sum()} size known {d['Lknown'].mean():.0%}: " + ", ".join(f"{k} {spearmanr(d[k][m & (d['Lknown'] > 0) if k == 'logL' else m], d['y'][m & (d['Lknown'] > 0) if k == 'logL' else m])[0]:+.2f}" for k in ("logr", "logL", "sic", "sicd", "lock", "deep")))
SETS = {"recent speed": ["logr"], "size": ["logL", "Lknown"], "sea ice": ["sic"], "daily ice": ["sicd"], "ice-locked": ["lock"], "daily ice+locked": ["sicd", "lock"], "depth": ["deep"], "recent speed+daily ice": ["logr", "sicd", "lock"], "size+ice+depth": ["logL", "Lknown", "sic", "deep"], "all four": ["logr", "logL", "Lknown", "sic", "deep"]}
def X(d, ks): return np.column_stack([np.ones(len(d["y"]))] + [d[k] for k in ks])
rng = np.random.default_rng(0); F = D["F"]; us = np.unique(F["seg"]); idx = {s: np.where(F["seg"] == s)[0] for s in us}
base = F["err"]
print(f"2018-26 base (SFI, no scaling): median {np.median(base):.1f} km")
for nm, ks in SETS.items():
    tr = np.r_[D["A"]["ok"], D["B"]["ok"]]
    Xt = np.r_[X(D["A"], ks), X(D["B"], ks)][tr]; yt = np.r_[D["A"]["y"], D["B"]["y"]][tr]
    b = np.linalg.lstsq(Xt, yt, rcond=None)[0]; r2 = 1 - np.var(yt - Xt @ b) / np.var(yt)
    m = np.clip(np.exp((X(F, ks) - Xt.mean(0)) @ b), 0.2, 3)[:, None, None]   # centred: only differences between bergs, no overall stretch (the mean log ratio is inflated by noise)
    c2 = F["x0"][:, None, :] + m * (F["cl"] - F["x0"][:, None, :]); mu = c2.mean(1)
    e = np.hypot(*(mu - F["xe"]).T); e[~F["ok"]] = 1e4
    dd = c2 - mu[:, None, :]; C = np.einsum("nki,nkj->nij", dd, dd) / (dd.shape[1] - 1) + 1e-6 * np.eye(2)
    z = F["xe"] - mu; d2 = np.einsum("ni,nij,nj->n", z, np.linalg.inv(C), z)
    bs = [np.median(e[k]) - np.median(base[k]) for k in (np.concatenate([idx[s] for s in rng.choice(us, len(us))]) for _ in range(1000))]
    print(f"  {nm:15s} R2 (2010-17) {r2:.3f}; coefs {np.round(b[1:], 3).tolist()}; 2018-26 median {np.median(e):.1f} km, change {np.median(e) - np.median(base):+.1f} ({np.percentile(bs, 2.5):+.1f} to {np.percentile(bs, 97.5):+.1f}), in90 {np.mean(d2[F['ok']] <= 4.605):.0%}")
