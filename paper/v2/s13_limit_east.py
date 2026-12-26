"""v14 on clean starts: how good could it look if it were exactly right, and is it too slow along the East Antarctic slope?"""
from common import *
S = R + "out/forces/stopgo/detail_x_"; f = pd.read_parquet(OUT + "tracks.parquet"); T = Tracks(f); d = f.day.values; h30 = np.isfinite(T.at(T.id, d - 30, 2)).all(1)
def es(c, y):
    a = np.hypot(*(c - y[:, None]).transpose(2, 0, 1)).mean(1); s = np.zeros(len(c)); g = np.random.default_rng(1)
    for _ in range(20): p = g.permutation(c.shape[1]); q = np.roll(p, 1); s += np.hypot(*(c[:, p] - c[:, q]).transpose(2, 0, 1)).mean(1)
    return a - s / 40
Q = []; E_ = []
for H in (30, 90):
    E = T.at(T.id, d + H)
    for w in "ABCF":
        z = np.load(f"{S}{w}_{w}_m_v14{'' if H == 30 else '_d90'}.npz", allow_pickle=True); x0, xe, day, cl = z["x0"].astype(float), z["xe"].astype(float), z["day0"].astype(int), z["cl"].astype(float)
        o = pd.DataFrame(dict(day=day, i=np.arange(len(day)), x0=x0[:, 0], y0=x0[:, 1])).merge(pd.DataFrame(dict(day=d, j=np.arange(len(d)), x=T.P[:, 0], y=T.P[:, 1])), on="day"); o["r"] = np.hypot(o.x - o.x0, o.y - o.y0); o = o[o.r < .5].sort_values("r").drop_duplicates("i").drop_duplicates("j"); i, j = o.i.values, o.j.values
        k = h30[j] & (f.past30.values[j] >= 15) & np.isfinite(E[j]).all(1); k[k] = np.hypot(*(E[j[k]] - xe[i[k]]).T) <= 1; i, j = i[k], j[k]; x, y, c = T.P[j], E[j], cl[i][:, :100]; ce, cs = np.zeros(len(j)), np.zeros(len(j))
        for m in range(20): ce += es(np.delete(c, m, 1), c[:, m]) / 20; cs += np.hypot(*(c[:, m] - x).T) / 20
        g = np.stack([bat("gx", x), bat("gy", x)], 1); g /= np.maximum(np.hypot(*g.T), 1e-9)[:, None]; al = np.stack([-g[:, 1], g[:, 0]], 1); lo, la = INV.transform(x[:, 0] * 1000, x[:, 1] * 1000)
        Q.append(pd.DataFrame(dict(H=H, w=w, fam=f.family.values[j], mo=dates(d[j]).month, lat=la, lon=lo, h=bat("hs", x), e=es(c, y), st=np.hypot(*(y - x).T), ce=ce, cs=cs, real=((y - x) * al).sum(1), mod=((cl[i].mean(1) - x) * al).sum(1))))
q = pd.concat(Q, ignore_index=True); su, wi, so = q.mo.isin([12, 1, 2]), q.mo.isin([6, 7, 8]), q.lat <= -60; R_ = []
for H in (30, 90):
    for lab, k in (("all", q.e > -9), ("Dec-Feb", su), ("Jun-Aug", wi), ("north of 60S", ~so), ("south of 60S", so), ("Dec-Feb, over 2000 m, south", su & so & (q.h >= 2000)), ("Jun-Aug, over 2000 m, south", wi & so & (q.h >= 2000))):
        v = q[k & (q.H == H)]; M = v[["e", "st", "ce", "cs"]].values; s = lambda r: 100 * np.array([1 - M[r, 0].sum() / M[r, 1].sum(), 1 - M[r, 2].sum() / M[r, 3].sum()]); a = s(np.arange(len(v))); c = boot(v.fam.values, lambda r: np.r_[s(r), s(r) @ [-1, 1]]); R_.append(dict(H=H, group=lab, n=len(v), fam=v.fam.nunique(), real=a[0], rlo=c[0][0], rhi=c[1][0], best=a[1], gap=a[1] - a[0], glo=c[0][2], ghi=c[1][2]))
print(pd.DataFrame(R_).round(1).to_string()); pd.DataFrame(R_).to_csv(OUT + "limit.csv", index=False); R_ = []
b = q[(q.H == 30) & so & (q.h < 2000)]
for reg, k in (("East 0-160E", (b.lon >= 0) & (b.lon < 160)), ("Weddell 60W-0", (b.lon >= -60) & (b.lon < 0))):
    for w, l in (("C", "1992-99"), ("B", "2010-13"), ("A", "2014-17"), ("F", "2018-26"), ("BAF", "2010-26")):
        v = b[k & b.w.isin(list(w))]; D = (v.real - v["mod"]).values / 3; c = boot(v.fam.values, lambda r: D[r].mean()); R_.append(dict(region=reg, period=l, n=len(v), fam=v.fam.nunique(), real=v.real.mean() / 3, model=v["mod"].mean() / 3, short=D.mean(), lo=c[0], hi=c[1]))
print(pd.DataFrame(R_).round(1).to_string()); pd.DataFrame(R_).to_csv(OUT + "east.csv", index=False)
