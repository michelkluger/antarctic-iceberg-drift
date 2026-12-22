"""Stop-and-go rules and the measured ocean current for the force map's "Drop an iceberg" (all years, 1978-2026).

Adds to docs/forces/model.json: ud.sg = {pf: daily break-free chance, lowered for false releases, [depth bin][Apr-Sep, Oct-Mar][time stuck], age: edges in days,
rr: chance to ground again relative to usual [<600 m, >600 m][<30, 30-90, 90+ days since release], slow: share of the usual daily
distance in the first 30 days after release} and cur = mean drifter current (15 m) on the page grid, km/day x 10, null where unmeasured.
Usage: export_stopgo.py fixes.parquet depth_3031_10km.npz GM_C.npz docs/forces/forces.json docs/forces/model.json
"""
import json, sys
import numpy as np, pandas as pd

fixes, bathy, gm, forces, out = sys.argv[1:6]
fx = pd.read_parquet(fixes).sort_values(["seg", "day"]).reset_index(drop=True)
hs = np.load(bathy)["hs"]; assert hs.shape == (1001, 1001)                     # 10 km grid from -5000 km, [y, x]
ij = np.clip(np.round((fx[["x", "y"]].values + 5000) / 10).astype(int), 0, 1000)
m = json.load(open(out)); E_G = m["ud"]["gr"]["edges"]; b = np.digitize(hs[ij[:, 1], ij[:, 0]], E_G)
seg, day, X = fx.seg.to_numpy(object), fx.day.values.astype(float), fx[["x", "y"]].values

def moved(dd):                                                                  # distance to the same berg's position dd days on (NaN: none within 3 days)
    q = fx[["seg", "day"]].reset_index(); q["day"] = q.day.astype(float) + dd
    r = fx[["seg", "day", "x", "y"]].copy(); r["day"] = r.day.astype(float)
    j = pd.merge_asof(q.sort_values("day"), r.sort_values("day"), on="day", by="seg", direction="nearest", tolerance=3).set_index("index").sort_index()
    return np.hypot(j.x.values - X[:, 0], j.y.values - X[:, 1])
back, ahead = moved(-30), moved(30)
stuck = np.nan_to_num(back, nan=1e9) < 15; still = ahead < 15
new = np.r_[True, (seg[1:] != seg[:-1]) | (np.diff(day) > 3)]
run = np.cumsum(new | np.r_[True, ~stuck[:-1]]); age = np.where(stuck, day - pd.Series(day).groupby(run).transform("min").values + 30, 0)
E_A = [60, 180, 365]; a = np.digitize(age, E_A)
warm = np.isin((pd.Timestamp("1976-01-01") + pd.to_timedelta(day, "D")).month.values, [10, 11, 12, 1, 2, 3]).astype(int)
ok = stuck & np.isfinite(ahead)

def pfree(q, w, k):                                                             # 30-day outcome -> daily chance; thin cells borrow from other seasons, then depths
    for c in (ok & (b == q) & (warm == w) & (a == k), ok & (b == q) & (a == k), ok & (a == k)):
        if c.sum() >= 30: break
    return round(1 - float(np.clip(still[c].mean(), 1e-3, 1 - 1e-6)) ** (1 / 30), 5)
REAL = [.72, .62, .51, .51]                                                     # share of recorded releases that radar images show to be real, by time stuck (radar_score.py, radar_jump2.py in the research code)
pf = [[[round(1 - (1 - (1 - (1 - pfree(q, w, k)) ** 30) * REAL[k]) ** (1 / 30), 5) for k in range(4)] for w in range(2)] for q in range(6)]

rel = np.full(len(fx), 9999.0); last = None                                     # days since last stuck on this track
for i in range(len(fx)):
    if new[i]: last = None
    if stuck[i]: last = day[i]; rel[i] = 0
    elif last is not None: rel[i] = day[i] - last
g = fx.grounded.values; nx = np.flatnonzero((seg[1:] == seg[:-1]) & (np.diff(day) == 1)); nx = nx[~g[nx] & ~stuck[nx]]
usual = np.array(m["ud"]["gr"]["pg"])[b[nx]]; rb = np.digitize(rel[nx], [30, 90]); deep = b[nx] >= 3
rr = [[round(float(g[nx + 1][(deep == d) & (rb == r)].sum() / usual[(deep == d) & (rb == r)].sum()), 2) for r in range(3)] for d in (False, True)]
m["ud"]["sg"] = {"pf": pf, "age": E_A, "rr": rr, "slow": 0.6}

G = json.load(open(forces))["grid"]; U = np.load(gm)["U"]; k = np.round((G["x0"] + G["step"] * np.arange(G["n"]) + 5000) / 10).astype(int)
cur = [[], []]
for j in k:
    for i in k:
        u = U[j, i] if 0 <= i <= 1000 and 0 <= j <= 1000 else (0, 0); hit = u[0] != 0 or u[1] != 0
        for c in (0, 1): cur[c].append(int(round(float(u[c]) * 10)) if hit else None)
m["cur"] = cur
assert all(0 <= v < 1 for q in pf for w in q for v in w) and all(0 < v < 5 for d in rr for v in d) and sum(v is not None for v in cur[0]) > 500
json.dump(m, open(out, "w"), separators=(",", ":"))
print("break free/day, mean over depth [Apr-Sep, Oct-Mar] x time stuck", np.mean(pf, 0).round(4).tolist()); print("ground again vs usual", rr, "current cells", sum(v is not None for v in cur[0]))
