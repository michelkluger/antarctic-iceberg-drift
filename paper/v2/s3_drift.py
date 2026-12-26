from common import *
m = pd.read_parquet(OUT + "moves.parquet"); a = m[m.past30 >= 15].reset_index(drop=True); P = a[["x", "y"]].values; V = (a[["x2", "y2"]].values - P) / 10; fam = a.family.values; se = (a.month.values % 12) // 3
print("speed km/day, moving bergs: median", a.sp.median().round(2), "mean", a.sp.mean().round(2), "by season DJF MAM JJA SON", [(a.sp[se == s].median().round(2), boot(fam[se == s], lambda q, v=a.sp.values[se == s]: np.median(v[q])).round(2).tolist()) for s in range(4)])
# along the depth contours: unit vector with shallow water on the left (westward round Antarctica)
def along(gx, gy): n = np.hypot(gx, gy); return np.c_[-gy / n, gx / n], n
A, sl = along(a.gx.values, a.gy.values); al = (V * A).sum(1); ac = V[:, 0] * A[:, 1] * -1 + V[:, 1] * A[:, 0]      # ac: towards shallow water (left)
ok = sl > np.quantile(sl, .25); print("slope cut m/km", np.quantile(sl, .25).round(2))
cos2 = lambda v, A: 2 * (v * A).sum(1) ** 2 / np.maximum((v ** 2).sum(1), 1e-9) - 1      # +1 along, -1 across, 0 no preference
# control: seabed of another place at the same distance from the pole, turned with it (30..180 degrees away)
def turned(deg): c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); M = np.array([[c, -s], [s, c]]); Q = P @ M.T; g = np.c_[bat("gx", Q), bat("gy", Q)] @ M; B, n = along(g[:, 0], g[:, 1]); return B, n
ctl = [turned(q) for q in (40, 80, 120, 160, 200, 240, 280, 320)]; big = np.hypot(*V.T) > .5; dep = a.depth.values
print("share-of-direction score: +1 along contours, 0 none, -1 across")
rows = []
for lab, k in (("under 500 m", dep < 500), ("500-1000", (dep >= 500) & (dep < 1000)), ("1000-2000", (dep >= 1000) & (dep < 2000)), ("2000-3500", (dep >= 2000) & (dep < 3500)), ("over 3500", dep >= 3500), ("all under 3500", dep < 3500)):
    k = k & ok & big; c = cos2(V[k], A[k]); f_ = fam[k]; w = [cos2(V[k & (n > .5)], B[k & (n > .5)]).mean() for B, n in ctl]; ci = boot(f_, lambda q: c[q].mean()); u = al[k]; ca = boot(f_, lambda q: u[q].mean()); x = ac[k]; cx = boot(f_, lambda q: x[q].mean())
    rows.append(dict(depth=lab, n=int(k.sum()), fam=len(set(f_)), score=c.mean(), lo=ci[0], hi=ci[1], control=np.mean(w), cmax=np.max(w), along=u.mean(), alo=ca[0], ahi=ca[1], up=x.mean(), ulo=cx[0], uhi=cx[1])); print({q: (round(v, 2) if isinstance(v, float) else v) for q, v in rows[-1].items()})
pd.DataFrame(rows).to_csv(OUT + "contours.csv", index=False)
print("along-contour speed by season, km/day"); rows = []
for lab, k in (("all under 2000 m", dep < 2000), ("East 0-160E", (dep < 2000) & (a.lon > 0) & (a.lon < 160)), ("Weddell 60W-0", (dep < 2000) & (a.lon > -60) & (a.lon <= 0))):
    for s, n in enumerate("DJF MAM JJA SON".split()):
        j = k & ok & (se == s); c = boot(fam[j], lambda q, v=al[j]: v[q].mean()); rows.append(dict(region=lab, season=n, n=int(j.sum()), fam=len(set(fam[j])), v=al[j].mean(), lo=c[0], hi=c[1])); print(rows[-1])
pd.DataFrame(rows).to_csv(OUT + "season.csv", index=False)
# same-place seasonal ratio: Mar-Aug against Sep-Feb within 200 km cells
c_ = np.unique(np.floor(P / 200), axis=0, return_inverse=True)[1].ravel(); w = np.isin(a.month, range(3, 9))
def ratio(q):
    n1, n0 = np.bincount(c_[q], w[q]), np.bincount(c_[q], ~w[q]); s1, s0 = np.bincount(c_[q], al[q] * w[q]), np.bincount(c_[q], al[q] * ~w[q]); h = (n1 > 3) & (n0 > 3); W = np.minimum(n1, n0)[h]; return (W * s1[h] / n1[h]).sum() / (W * s0[h] / n0[h]).sum()
for lab, k in (("under 2000 m", dep < 2000), ("over 2000 m", dep >= 2000)): j = np.flatnonzero(k & ok); print("Mar-Aug / Sep-Feb along-contour speed, same cells,", lab, round(ratio(j), 2), boot(fam[j], lambda q: ratio(j[q])).round(2))
# spread: random part of 10-day moves after the local mean, along v across the slope
m_ = np.zeros_like(V); n_ = np.bincount(c_)[c_]
for q in (0, 1): m_[:, q] = np.bincount(c_, V[:, q])[c_] / n_
r = V - m_; ral, rac = (r * A).sum(1), -r[:, 0] * A[:, 1] + r[:, 1] * A[:, 0]
for lab, k in (("under 500", dep < 500), ("500-2000", (dep >= 500) & (dep < 2000)), ("over 3500", dep >= 3500)):
    j = np.flatnonzero(k & ok & (n_ > 10)); R_ = lambda q: (rac[q] ** 2).mean() / (ral[q] ** 2).mean(); w = [((-r[i_, 0] * B[i_, 1] + r[i_, 1] * B[i_, 0]) ** 2).mean() / ((r[i_] * B[i_]).sum(1) ** 2).mean() for B, n in ctl for i_ in [j[n[j] > .5]]]; print("random spread across/along slope", lab, round(R_(j), 2), boot(fam[j], lambda q: R_(j[q])).round(2), "control mean", np.mean(w).round(2) if w else None)
# mean drift map, 200 km cells for the figure
gx = np.floor(a.x / 150), np.floor(a.y / 150); q = pd.DataFrame(dict(cx=gx[0] * 150 + 75, cy=gx[1] * 150 + 75, u=V[:, 0], v=V[:, 1], sp=a.sp, fam=fam, w=np.isin(a.month, range(4, 11))))
q.groupby(["cx", "cy"]).agg(u=("u", "mean"), v=("v", "mean"), sp=("sp", "mean"), n=("u", "size"), fam=("fam", "nunique")).reset_index().to_csv(OUT + "map.csv", index=False)
