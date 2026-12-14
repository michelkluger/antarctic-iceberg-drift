"""Score forecast runs on one start set with honest error bars.

Paired median difference vs the first run, 95% interval from a block bootstrap over whole iceberg FAMILIES
(A68a, A68b, ... resample together) and, separately, over start YEARS (shared ocean and wind). Also: geodesic error,
mean and 90th-percentile error, coverage of the 90% area two ways (Gaussian from the cloud covariance, and the
cloud's own highest-density region), energy score (point forecasts: plain distance), split by "stuck" judged
from the past 30 days. hybrid=RUN adds RUN with stays-put used wherever the berg was stuck in the past 30 days.
Usage: eval_blocks.py OUT_DIR WIN STILL RUN [RUN ...] [hybrid=RUN]   (names after detail_x_{WIN}_)
"""
import re, sys
import numpy as np, pandas as pd
from pyproj import Geod, Transformer
from scipy.stats import gaussian_kde

SRC, WIN = sys.argv[1], sys.argv[2]
names = [a for a in sys.argv[3:] if "=" not in a]
HYB = next((a.split("=", 1)[1] for a in sys.argv[3:] if a.startswith("hybrid=")), None)
B = 2000
runs = {n: dict(np.load(f"{SRC}/detail_x_{WIN}_{n}.npz", allow_pickle=True)) for n in names}
ref = runs[names[0]]
for n, r in runs.items():
    assert np.array_equal(r["seg"], ref["seg"]) and np.allclose(r["x0"], ref["x0"]), f"{n}: different forecast set"
gp = ref["gpast"].astype(bool)
OK = np.logical_and.reduce([np.isfinite(r["err"]) for r in runs.values()])   # forecasts every run could make
if HYB:
    h, s = dict(runs[HYB]), runs[names[0]]                     # names[0] must be the stays-put run
    h["err"] = np.where(gp, s["err"], h["err"]); h["mu"] = np.where(gp[:, None], s["mu"], h["mu"]); h["hyb"] = gp
    runs[HYB + "+stuck-stays"] = h
fam = np.array([re.match(r"([A-Da-d]\d+)", str(s).split("/")[0]).group(1).upper() for s in ref["seg"]])
year = (pd.Timestamp("1976-01-01") + pd.to_timedelta(ref["day0"], "D")).year.values
to_ll = Transformer.from_crs(3031, 4326, always_xy=True); geod = Geod(ellps="WGS84")
def geo(mu, xe):
    lo1, la1 = to_ll.transform(mu[:, 0] * 1000, mu[:, 1] * 1000); lo2, la2 = to_ll.transform(xe[:, 0] * 1000, xe[:, 1] * 1000)
    return geod.inv(lo1, la1, lo2, la2)[2] / 1000
def energy(X, y):
    return np.hypot(*(X - y).T).mean() - 0.5 * np.hypot(*(X[:, None] - X[None]).reshape(-1, 2).T).mean()
def hdr_in(X, y, p=0.9):                       # truth inside the cloud's own 90% highest-density region
    X = X + np.random.default_rng(1).normal(0, 0.05, X.shape)   # 50 m jitter: an all-stuck cloud is a single point, which gaussian_kde cannot fit
    k = gaussian_kde(X.T); return k(y[:, None])[0] >= np.quantile(k(X.T), 1 - p)
rng = np.random.default_rng(0)
def boots(groups):
    u = np.unique(groups); ix = {g: np.flatnonzero(groups == g) for g in u}
    return [np.concatenate([ix[g] for g in rng.choice(u, len(u))]) for _ in range(B)]
BF, BY = boots(fam), boots(year)
sc = {}
for n, r in runs.items():
    e = r["err"].astype(float); cl = r.get("cl")
    g = geo(r["mu"].astype(float), r["xe"].astype(float)) if "mu" in r else np.full(len(e), np.nan)
    if cl is not None and len(cl) == len(e) and not r.get("hyb", np.zeros(1)).any():
        es = np.array([energy(c.astype(float), y) for c, y in zip(cl, r["xe"].astype(float))])
        hd = np.array([hdr_in(c.astype(float), y) if np.isfinite(c).all() else False for c, y in zip(cl, r["xe"].astype(float))])
    elif cl is not None and "hyb" in r:            # hybrid: stuck starts are a point forecast at the start
        es = np.array([e[k] if gp[k] else energy(cl[k].astype(float), r["xe"][k].astype(float)) for k in range(len(e))])
        hd = np.full(len(e), np.nan)
    else:
        es, hd = e.copy(), np.full(len(e), np.nan)
    sc[n] = dict(e=e, g=g, es=es, hd=hd, d2=r["d2"].astype(float))
def ci(e, e0, BS, m):                         # difference of medians (paired medians tie when many errors are equal)
    v = [np.median(e[b[m[b]]]) - np.median(e0[b[m[b]]]) for b in BS]; return np.percentile(v, [2.5, 97.5])
print(f"[{WIN}] {len(ref['err'])} forecasts, {len(np.unique(fam))} families, {len(np.unique(year))} years; stuck by past 30 days: {gp.sum()} ({gp.mean():.0%}); stuck by NEXT 30 days (old rule): {ref['gfut'].mean():.0%}")
if (~OK).any(): print(f"dropped {(~OK).sum()} forecasts some run could not make (e.g. no currents)")
for lab, m in (("all starts", OK), ("moving (past)", OK & ~gp), ("stuck (past)", OK & gp)):
    print(f"\n#### {WIN}: {lab}, n={m.sum()}\n| Run | Median km | Geodesic | Mean | P90 | Energy | In 90% (Gauss / cloud) | vs {names[0]}: family CI | year CI |\n|---|---|---|---|---|---|---|---|---|")
    for n, s in sc.items():
        e, e0 = s["e"], sc[names[0]]["e"]
        f_ = ci(e, e0, BF, m); y_ = ci(e, e0, BY, m)
        gauss = f"{np.mean(s['d2'][m] <= 4.605):.0%}" if np.isfinite(s["d2"][m]).any() and np.isfinite(s["d2"][m]).mean() > 0.5 and not np.isinf(s["d2"][m]).all() else "-"
        hd = f"{np.nanmean(s['hd'][m]):.0%}" if np.isfinite(s["hd"][m]).any() else "-"
        print(f"| {n} | {np.median(e[m]):.1f} | {np.nanmedian(s['g'][m]):.1f} | {e[m].mean():.1f} | {np.percentile(e[m], 90):.0f} | {s['es'][m].mean():.1f} | {gauss} / {hd} "
              f"| {np.median(e[m]) - np.median(e0[m]):+.1f} ({f_[0]:+.1f} to {f_[1]:+.1f}) | ({y_[0]:+.1f} to {y_[1]:+.1f}) |")
