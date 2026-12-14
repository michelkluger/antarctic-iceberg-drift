"""Paired difference of two runs' misses (B minus A, km) with a family-block bootstrap CI, all / moving / stuck starts.
Usage: pair_ci.py OUT_DIR WIN RUN_A RUN_B STILL_RUN"""
import sys, numpy as np, pandas as pd
S, W, ra, rb, rs = sys.argv[1:6]
L = lambda r: np.load(f"{S}/detail_x_{W}_{r}.npz", allow_pickle=True)
a, b, s = L(ra), L(rb), L(rs)
assert len(a["err"]) == len(b["err"]) == len(s["err"]) and np.allclose(a["x0"], b["x0"]), "start sets differ"
fam = pd.read_parquet(f"{S}/fixes.parquet").groupby("seg").family.first()
F = fam.reindex(a["seg"]).fillna("?").values; gp = s["gpast"].astype(bool)
rng = np.random.default_rng(0)
for lab, m in (("all", np.ones_like(gp)), ("moving", ~gp), ("stuck", gp)):
    ea, eb, f = a["err"][m], b["err"][m], F[m]; u = np.unique(f); idx = {k: np.flatnonzero(f == k) for k in u}
    bs = []
    for _ in range(2000):
        j = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); bs.append(np.median(eb[j]) - np.median(ea[j]))
    print(f"{W} {lab:6s} n={m.sum():5d} median {ra}={np.median(ea):.1f} {rb}={np.median(eb):.1f} diff {np.median(eb) - np.median(ea):+.1f} km  family CI {np.percentile(bs, 2.5):+.1f} to {np.percentile(bs, 97.5):+.1f}")
