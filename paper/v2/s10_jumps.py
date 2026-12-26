"""Control for the jump argument: how often do ordinary drifting icebergs show a recorded step over 10 km?"""
from common import *
f = pd.read_parquet(OUT + "tracks.parquet"); T = Tracks(f); d = f.day.values; fam = f.family.values; g = f.groupby("seg"); s = np.hypot(g.x.diff(), g.y.diff()).values; gap = g.day.diff().values
rest = np.ones(len(f), bool)
for q in range(10, 91, 10): rest &= np.hypot(*(T.P - T.at(T.id, d - q, 2)).T) < 15
nx = np.hypot(*(T.at(T.id, d + 30, 2) - T.P).T); D = dates(d); ok = np.isfinite(nx) & (d % 5 == 0) & ~((D.month == 1) & (D.day <= 2))
key = T.id.astype(np.int64) * 100000 + d + 30; i0 = np.arange(len(f)); i1 = np.clip(np.searchsorted(T.key, key, side="right") - 1, i0, None)
def has(b): c = np.r_[0, np.cumsum(b)]; return c[i1 + 1] - c[i0 + 1] > 0
j3, j1 = has((s > 10) & (gap <= 3)), has((s > 10) & (gap == 1)); go = ok & rest & (nx > 25); mov = ok & (f.past30.values >= 15); R_ = []
def row(lab, k):
    k = np.flatnonzero(k); c = boot(fam[k], lambda q: j3[k][q].mean()); R_.append(dict(group=lab, n=len(k), fam=len(set(fam[k])), jump=j3[k].mean(), lo=c[0], hi=c[1], one_day=j1[k].mean(), median_km=np.median(nx[k]))); print({a: (round(float(b), 3) if not isinstance(b, (str, int)) else b) for a, b in R_[-1].items()})
row("departures", go)
for a, b in ((25, 60), (60, 120), (120, 2000)): row(f"departures {a}-{b}", go & (nx > a) & (nx <= b)); row(f"moving {a}-{b}", mov & (nx > a) & (nx <= b))
row("resting, stayed", ok & rest & (nx <= 25)); pd.DataFrame(R_).to_csv(OUT + "jump_control.csv", index=False)
