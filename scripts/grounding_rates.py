"""Daily chances to ground and to break free, by smoothed seabed depth (hs, 50 km), from consecutive daily positions
(train years 1978-2017, checked on 2018-2026). Prints JSON for export_udmodel.py. Usage: grounding_rates.py OUT_DIR RAW_DIR"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bathy import grid_at
src, raw = sys.argv[1:3]
fx = pd.read_parquet(f"{src}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
B = np.load(os.path.join(raw, "bathy", "depth_3031_10km.npz")); G = {k: B[k].astype(float) for k in B.files}
hs = grid_at(np, G, "hs", fx[["x", "y"]].values)
nxt = (fx.seg.values[1:] == fx.seg.values[:-1]) & (np.diff(fx.day.values) == 1)
g0, g1, h0 = fx.grounded.values[:-1][nxt], fx.grounded.values[1:][nxt], hs[:-1][nxt]
yr = (pd.Timestamp("1976-01-01") + pd.to_timedelta(fx.day.values[:-1][nxt], "D")).year
E = [200, 400, 600, 1000, 2000]                    # bin edges (m); bins: <200, 200-400, ..., >2000
b = np.digitize(h0, E)
def rates(m):
    pg = [float(((~g0) & g1 & m & (b == k)).sum() / max(((~g0) & m & (b == k)).sum(), 1)) for k in range(len(E) + 1)]
    pf = [float((g0 & (~g1) & m & (b == k)).sum() / max((g0 & m & (b == k)).sum(), 1)) for k in range(len(E) + 1)]
    n = [int((m & (b == k)).sum()) for k in range(len(E) + 1)]
    return pg, pf, n
tr, te = yr <= 2017, yr >= 2018
pg, pf, n = rates(tr); pg2, pf2, _ = rates(te)
print("depth bin   | ground/day train  test | free/day train  test | mean stuck days | pairs")
lab = ["<200"] + [f"{a}-{c}" for a, c in zip(E[:-1], E[1:])] + [">2000"]
for k in range(len(E) + 1):
    print(f"{lab[k]:11s} | {pg[k]:.4f}  {pg2[k]:.4f}        | {pf[k]:.4f}  {pf2[k]:.4f}     | {1 / max(pf[k], 1e-9):6.0f}          | {n[k]}")
pga, pfa, _ = rates(np.ones_like(tr))
# self-check: the steady stuck share implied by the rates should match the observed share per bin
for k in range(len(E) + 1):
    m = (b == k); print(f"  {lab[k]:11s} steady stuck share {pga[k] / (pga[k] + pfa[k]):.0%} vs observed {g0[m].mean():.0%}")
json.dump({"edges": E, "pg": [round(v, 5) for v in pga], "pf": [round(v, 5) for v in pfa]}, open(f"{src}/grounding_rates.json", "w"))
print("wrote grounding_rates.json (all years)")
