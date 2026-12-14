"""Why does SFI do worse in East Antarctica, and how long does a berg's odd speed or direction last?

Part 1: per 45-degree sector of the test forecasts: training data nearby, SFI bias (actual / predicted travel), spread of that ratio, direction error, SFI vs trees.
Part 2: persistence. For every moving fix: 10-day velocity v; local norm = mean velocity of OTHER bergs in the same 100 km cell.
  speed ratio log(|v| / mean speed of others) and velocity anomaly v - mean v of others. Correlation of each with itself L days later, same berg.
Usage: east_diag.py OUT_DIR NAME
"""
import numpy as np, pandas as pd, sys
from scipy.spatial import cKDTree
SRC, NAME = sys.argv[1], sys.argv[2]
f = pd.read_parquet(f"{SRC}/fixes.parquet").sort_values(["seg", "day"]).reset_index(drop=True)
yr = 1976 + f.day.values / 365.25
lonf = (np.degrees(np.arctan2(f.x.values, f.y.values)) + 360) % 360
SEC = lambda lon: (lon // 45).astype(int)
NAMES = ["0-45E", "45-90E", "90-135E", "135-180E", "180-135W", "135-90W", "90-45W", "45-0W"]

print("== Part 1: test forecasts by sector (2010-13, 2014-17, 2018-26 pooled; training data = years before each window)")
rows = []
for w, TE in (("A", 2013), ("B", 2009), ("F", 2017)):
    a = np.load(f"{SRC}/detail_x_{w}_{w}_{NAME}.npz", allow_pickle=True)
    x0, xe, mu, err = a["x0"], a["xe"], a["mu"], a["err"]
    tr = (yr <= TE) & ~f.grounded.values
    kd = cKDTree(f[["x", "y"]].values[tr]); nm = f.name.values[tr]
    nb = kd.query_ball_point(x0, 100)
    act, pre = xe - x0, mu - x0; la, lp = np.hypot(*act.T), np.hypot(*pre.T)
    ang = np.degrees(np.arccos(np.clip((act * pre).sum(1) / np.maximum(la * lp, 1e-9), -1, 1)))
    t = None
    try: t = np.load(f"{SRC}/detail_x_{w}_mc_trees.npz")["err"]
    except FileNotFoundError: pass
    lon = (np.degrees(np.arctan2(x0[:, 0], x0[:, 1])) + 360) % 360
    for i in range(len(x0)):
        rows.append(dict(w=w, sec=SEC(lon[i]), err=err[i], trees=np.nan if t is None else t[i], nfix=len(nb[i]), nberg=len(set(nm[nb[i]])),
                         y=np.log(max(la[i], 2) / max(lp[i], 2)), ang=ang[i] if la[i] > 20 else np.nan, slow=la[i] < 30))
d = pd.DataFrame(rows)
def q(s, p): return np.nanpercentile(s, p)
out = d.groupby("sec").agg(n=("err", "size"), sfi=("err", "median"), trees=("trees", "median"),
    fixes_100km=("nfix", "median"), bergs_100km=("nberg", "median"),
    travel_ratio=("y", lambda s: np.exp(np.median(s))), ratio_spread=("y", lambda s: q(s, 75) - q(s, 25)),
    dir_err=("ang", "median"), slow_share=("slow", "mean"))
out.index = [NAMES[i] for i in out.index]
print(out.round(2).to_string())
print("travel_ratio = actual / SFI-predicted 30-day travel (median); ratio_spread = IQR of its log; dir_err in degrees (bergs that moved >20 km)")

print("\n== Part 2: persistence of a berg's odd speed and direction (all years, moving fixes)")
g = f.groupby("seg")
dd = g.day.diff(10).values
vx, vy = g.x.diff(10).values / dd, g.y.diff(10).values / dd
ok = np.isfinite(vx) & ~f.grounded.values
F = pd.DataFrame(dict(name=f.name.values, day=f.day.values, vx=vx, vy=vy, cx=np.floor(f.x.values / 100), cy=np.floor(f.y.values / 100), lon=lonf, mon=(yr % 1 * 12).astype(int)))[ok].reset_index(drop=True)
F["sp"] = np.hypot(F.vx, F.vy)
C = F.groupby(["cx", "cy"]).agg(Sx=("vx", "sum"), Sy=("vy", "sum"), Ss=("sp", "sum"), N=("vx", "size"))
B = F.groupby(["cx", "cy", "name"]).agg(bx=("vx", "sum"), by=("vy", "sum"), bs=("sp", "sum"), bn=("vx", "size"))
F = F.join(C, on=["cx", "cy"]).join(B, on=["cx", "cy", "name"])
n_o = F.N - F.bn
F = F[n_o >= 30].copy()                                   # norm from at least 30 fixes of other bergs
F["ax"] = F.vx - (F.Sx - F.bx) / n_o[n_o >= 30]; F["ay"] = F.vy - (F.Sy - F.by) / n_o[n_o >= 30]
F["lr"] = np.log(np.maximum(F.sp, 0.2) / np.maximum((F.Ss - F.bs) / n_o[n_o >= 30], 0.2))
F["east"] = np.where((F.lon < 180), "East Ant. 0-180E", "West Ant. 180-360E")
key = F.set_index(["name", "day"])
for reg, G in [("all", F)] + list(F.groupby("east")):
    line = []
    for L in (10, 20, 30, 60, 90, 180, 365):
        J = G[["name", "day", "lr", "ax", "ay"]].assign(day=G.day + L).merge(key[["lr", "ax", "ay"]], left_on=["name", "day"], right_index=True, suffixes=("", "_l"))
        if len(J) < 200: line.append(f"{L}d: n<200"); continue
        rs = np.corrcoef(J.lr, J.lr_l)[0, 1]
        rv = (J.ax * J.ax_l + J.ay * J.ay_l).sum() / np.sqrt(((J.ax ** 2 + J.ay ** 2).sum()) * ((J.ax_l ** 2 + J.ay_l ** 2).sum()))
        line.append(f"{L}d speed {rs:+.2f} dir {rv:+.2f}")
    print(f"{reg:20s} " + " | ".join(line))
print("speed = correlation of log(speed / others' speed) with itself L days later; dir = vector correlation of the velocity anomaly")
