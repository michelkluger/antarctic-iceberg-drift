from common import *
from scipy.signal import fftconvolve
import netCDF4, sys
d = netCDF4.Dataset(RAW + "icemotion/20050801.nc"); print("status flags:", d["status_flag"].flag_values, d["status_flag"].flag_meanings)
m = pd.read_parquet(OUT + "moves.parquet"); z = np.load(RAW + "icemotion.npz"); gx, gy, D, VV, FL = z["x"], z["y"], z["day"], z["v"], z["flag"]; D0, D1 = D[0], D[-1]
a = m[(m.past30 >= 15) & (m.day >= D0) & (m.day <= D1 - 10)].reset_index(drop=True); N = len(a); P = a[["x", "y"]].values; Q = a[["x2", "y2"]].values; V = Q - P; t = a.day.values; fam = a.family.values; print("moves", N)
tl = Transformer.from_crs(3031, "+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km", always_xy=True); o = np.arange(-4, 5) * 75.; rr = np.hypot(*np.meshgrid(o, o)); K = ((rr > 100) & (rr <= 250)).astype("f4")
IJ = []
for k in range(10): q = P + V * (k + .5) / 10; X, Y = tl.transform(q[:, 0] * 1000, q[:, 1] * 1000); IJ.append((np.clip(np.round((gy[0] - Y) / 75).astype(int), 0, 143), np.clip(np.round((X - gx[0]) / 75).astype(int), 0, 143)))
off = [0, 365, -365, 730, -730, 1095, -1095]; S = {(o, s): [np.zeros((N, 2)), np.zeros(N)] for o in off for s in (0, 1)}
need = {}
for o_ in off:
    for k in range(10):
        s = t + o_ + k + 1; r = np.argsort(s, kind="stable"); u, st = np.unique(s[r], return_index=True)
        for q, ix in zip(u, np.split(r, st[1:])): need.setdefault(int(q), []).append((o_, k, ix))
sat = [int(q) for q in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["30"])]
for q, L in need.items():
    if q < D0 or q > D1: continue
    v = VV[q - D0].astype("f4"); fin = np.isfinite(v[..., 0])
    for s, okk in ((0, fin), (1, fin & np.isin(FL[q - D0], sat))):
        w = fftconvolve(okk.astype("f4"), K, "same"); b = [fftconvolve(np.where(okk, v[..., c], 0), K, "same") for c in (0, 1)]
        for o_, k, ix in L:
            if s and o_: continue
            I, J = IJ[k][0][ix], IJ[k][1][ix]; h = w[I, J] > 2.5; ix, I, J = ix[h], I[h], J[h]; e = S[o_, s]; e[0][ix, 0] += b[0][I, J] / w[I, J]; e[0][ix, 1] += b[1][I, J] / w[I, J]; e[1][ix] += 1
U = {k: np.where((n >= 7)[:, None], s / np.maximum(n, 1)[:, None] * 10, np.nan) for k, (s, n) in S.items()}
import importlib.util
wz = [np.load(RAW + f"wind/era5_{y}.npz") for y in range(1990, 2024)]; wd = np.concatenate([q["day"] for q in wz]); wu, wv = [np.concatenate([q[c] for q in wz]) for c in "uv"]; wla, wlo = wz[0]["lat"], wz[0]["lon"]; assert (np.diff(wd) == 1).all()
def wind(o_):
    s = np.zeros((N, 2)); L_, B_ = INV.transform(*(P + V / 2).T * 1000) if False else INV.transform((P + V / 2)[:, 0] * 1000, (P + V / 2)[:, 1] * 1000); i = abs(wla[:, None] - B_).argmin(0); j = np.round((L_ % 360) / (wlo[1] - wlo[0])).astype(int) % len(wlo); r = np.radians(L_)
    for k in range(10): q = t + o_ + k - wd[0]; u, v = wu[q, i, j], wv[q, i, j]; s += np.c_[u * np.cos(r) + v * np.sin(r), -u * np.sin(r) + v * np.cos(r)]
    return s * 86.4 * .02
W, W1 = wind(0), wind(365); yr, mo = a.year.values, a.month.values; win = np.isin(mo, range(4, 11)); cell = np.unique(np.c_[np.floor(P / 200), win], axis=0, return_inverse=True)[1].ravel()
def anom(u):          # minus the mean of the same 200 km cell and half-year in other years, 20+ moves needed
    k = np.isfinite(u).all(1); out = np.full(u.shape, np.nan); key, i = np.unique(cell * 10000 + yr, return_inverse=True); n1, n2 = np.bincount(cell[k], minlength=cell.max() + 1), np.bincount(i[k], minlength=len(key))
    n = n1[cell] - n2[i]; h = k & (n >= 20)
    for c in (0, 1): a1, a2 = np.bincount(cell[k], u[k, c], cell.max() + 1), np.bincount(i[k], u[k, c], len(key)); out[h, c] = u[h, c] - (a1[cell[h]] - a2[i[h]]) / n[h]
    return out
Va, Ua, Wa, Wb = anom(V), {k: anom(u) for k, u in U.items()}, anom(W), anom(W1); C = a.ice.values; dense, loose, opn = C >= .86, (C >= .15) & (C < .86), C < .15; R_ = []
def rep(lab, drv, u, k): r = vcorr(u, Va, fam, k); r.update(case=lab, driver=drv); R_.append(r); print(lab, "|", drv, r)
real = Ua[0, 0]
for lab, k in (("dense Apr-Oct", dense & win), ("dense Nov-Mar", dense & ~win), ("loose all year", loose), ("open all year", opn)): rep(lab, "ice", real, k); rep(lab, "wind", Wa, k); rep(lab, "ice next year", Ua[365, 0], k)
k = dense & win
for o_ in off[1:]: rep("dense Apr-Oct", f"ice {o_ // 365:+d} y", Ua[o_, 0], k)
rep("dense Apr-Oct", "ice, satellite only", Ua[0, 1], k); rep("dense Apr-Oct", "wind next year", Wb, k)
rep("dense Apr-Oct, both positions fresh", "ice", real, k & a.fresh.values & a.fresh2.values)
for lab, q in (("under 20 km", a.length < 20), ("20-40 km", (a.length >= 20) & (a.length < 40)), ("over 40 km", a.length >= 40)): rep("dense Apr-Oct, " + lab, "ice", real, k & q.values)
for lab, q in (("1991-2005", yr <= 2005), ("2006-2020", yr > 2005)): rep("dense Apr-Oct, " + lab, "ice", real, k & q)
for lab, q in (("depth under 1000 m", a.depth < 1000), ("depth over 3000 m", a.depth > 3000)): rep("dense Apr-Oct, " + lab, "ice", real, k & q.values)
h = k & np.isfinite(real).all(1) & np.isfinite(Wa).all(1) & np.isfinite(Va).all(1); J = np.flatnonzero(h)
def two(q): return np.linalg.lstsq(np.c_[real[q].ravel(), Wa[q].ravel()], Va[q].ravel(), rcond=None)[0]
def r2(X, q): X = np.stack([x[q].ravel() for x in X], 1); y = Va[q].ravel(); b = np.linalg.lstsq(X, y, rcond=None)[0]; return 1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum()
b = boot(fam[J], lambda q: two(J[q])); print("both together: ice, wind slope", two(J).round(3), b.round(3).tolist(), "explained: ice", round(r2([real], J), 3), "wind", round(r2([Wa], J), 3), "both", round(r2([real, Wa], J), 3), "ice-wind corr", np.corrcoef(real[J].ravel(), Wa[J].ravel())[0, 1].round(2))
R_.append(dict(case="joint", driver="ice", slope=two(J)[0], slo=b[0][0], shi=b[1][0])); R_.append(dict(case="joint", driver="wind", slope=two(J)[1], slo=b[0][1], shi=b[1][1]))
print("typical size km/10 d: berg", np.median(np.hypot(*V[J].T)).round(1), "ice", np.median(np.hypot(*U[0, 0][J].T)).round(1), "berg leftover", np.median(np.hypot(*Va[J].T)).round(1)); pd.DataFrame(R_).to_csv(OUT + "ice.csv", index=False)
q = pd.DataFrame(dict(ix=real[J, 0], iy=real[J, 1], bx=Va[J, 0], by=Va[J, 1])); q.to_parquet(OUT + "ice_scatter.parquet")
# current: mean velocity of drogued drifters, 100 km cells, 5+ drifters
dr = pd.read_parquet(RAW + "drifters/gdp_daily_s50.parquet"); dr = dr[dr.drogue].sort_values(["id", "time"]); x, y = LL.transform(dr.lon.values, dr.lat.values); dr["x"], dr["y"] = x / 1000, y / 1000; g = dr.groupby("id"); one = g.time.diff().dt.total_seconds() == 86400; dr["u"], dr["v"] = g.x.diff().where(one), g.y.diff().where(one); dr = dr[dr.u.notna() & (np.hypot(dr.u, dr.v) < 200)]; dr["cx"], dr["cy"] = np.floor(dr.x / 100).astype(int), np.floor(dr.y / 100).astype(int)
c = dr.groupby(["cx", "cy"]).agg(u=("u", "mean"), v=("v", "mean"), k=("id", "nunique")); c = c[c.k >= 5]; print("drifters", dr.id.nunique(), "cells", len(c))
b = m[m.past30 >= 15].reset_index(drop=True); M = (b[["x", "y"]].values + b[["x2", "y2"]].values) / 2; VB = (b[["x2", "y2"]].values - b[["x", "y"]].values) / 10; fb = b.family.values; R2 = []
def cur(deg):
    c_, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg)); A = np.array([[c_, -s_], [s_, c_]]); q = np.floor(M @ A.T / 100).astype(int); r = c.reindex(pd.MultiIndex.from_arrays(q.T)); return r[["u", "v"]].values @ A
for deg in (0, 30, 60, 90, 180, 270): r = vcorr(cur(deg), VB, fb, np.ones(len(b), bool)); r["turn"] = deg; R2.append(r); print("mean current, taken", deg, "degrees away", r)
U0 = cur(0); k = np.isfinite(U0).all(1); u, v = U0[k] @ [1, 1j], VB[k] @ [1, 1j]; print("turning of bergs from the current, degrees (+ left)", np.degrees(np.angle((np.conj(u) * v).sum())).round(1), boot(fb[k], lambda q: np.degrees(np.angle((np.conj(u[q]) * v[q]).sum()))).round(1))
for lab, q in (("ice under 15%", b.ice < .15), ("ice 15%+", b.ice >= .15)): print("mean current,", lab, vcorr(U0, VB, fb, q.values))
pd.DataFrame(R2).to_csv(OUT + "current.csv", index=False)
