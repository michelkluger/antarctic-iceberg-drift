"""How much does error in the ice data lower the iceberg slope? Buoys on the ice give the slope of a perfect follower on the same data."""
import os
from common import *
from scipy.signal import fftconvolve
z = np.load(RAW + "icemotion.npz"); gx, gy, D, VV = z["x"], z["y"], z["day"], z["v"]; D0, D1 = D[0], D[-1]
tl = Transformer.from_crs(3031, "+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km", always_xy=True); o = np.arange(-4, 5) * 75.; rr = np.hypot(*np.meshgrid(o, o)); K = ((rr > 100) & (rr <= 250)).astype("f4")
b = pd.read_parquet(RAW + "drifters/pangaea_seaice.parquet"); b = b[~b.iceberg].copy(); EX=os.environ.get("EXCL",""); ON_BERGS=["131986","131987","131988","131991","131992","131993"]; b = b[~b.id.astype(str).isin(ON_BERGS)].copy() if EX in ("six","late") else b; b = b[b.groupby("id").time.transform("min")<pd.Timestamp("1999-01-01")].copy() if EX=="late" else b; b = b[b.id.astype(str).isin([q for q in ON_BERGS if q != "131988"])].copy() if EX=="small" else b     # buoys that stood on icebergs (Schodlok et al. 2006, Table 1)
x, y = LL.transform(b.lon.values, b.lat.values); b["x"], b["y"] = x / 1000, y / 1000; b["t"] = (b.time - T0).dt.total_seconds() / 86400; b["day"] = np.round(b.t).astype(int); b["off"] = abs(b.t - b.day)
b = b[b.off < .25].sort_values(["id", "day", "off"]).drop_duplicates(["id", "day"]); q = b[["id", "day", "x", "y"]]; e = q.assign(day=q.day - 10).merge(q, on=["id", "day"], suffixes=("2", "")); e = e[(np.hypot(e.x2 - e.x, e.y2 - e.y) < 500) & (e.day % 5 == 0)]; print("buoys", b.id.nunique(), "10-day moves", len(e))
m = pd.read_parquet(OUT + "moves.parquet"); m = m[m.past30 >= 15]; A = pd.concat([pd.DataFrame(dict(kind="buoy", g=e.id.astype(str), day=e.day, x=e.x, y=e.y, x2=e.x2, y2=e.y2)), pd.DataFrame(dict(kind="berg", g=m.family, day=m.day, x=m.x, y=m.y, x2=m.x2, y2=m.y2, depth=m.depth))], ignore_index=True)
A["ice"] = IceCover().at(A[["x", "y"]].values, A.day.values); mo = dates(A.day).month; A = A[(A.ice >= .86) & np.isin(mo, range(4, 11)) & (A.day >= D0) & (A.day <= D1 - 10)].reset_index(drop=True); P = A[["x", "y"]].values; V = A[["x2", "y2"]].values - P; t = A.day.values; N = len(A)
IJ = []
for k in range(10): w = P + V * (k + .5) / 10; X, Y = tl.transform(w[:, 0] * 1000, w[:, 1] * 1000); IJ.append((np.clip(np.round((gy[0] - Y) / 75).astype(int), 0, 143), np.clip(np.round((X - gx[0]) / 75).astype(int), 0, 143)))
off = [0, 365, -365, 730, -730, 1095, -1095]; S = np.zeros((7, N, 2)); C = np.zeros((7, N)); need = {}
for a, o_ in enumerate(off):
    for k in range(10):
        s = t + o_ + k + 1; r = np.argsort(s, kind="stable"); u, st = np.unique(s[r], return_index=True)
        for d_, ix in zip(u, np.split(r, st[1:])): need.setdefault(int(d_), []).append((a, k, ix))
for d_, L in need.items():
    if d_ < D0 or d_ > D1: continue
    v = VV[d_ - D0].astype("f4"); fin = np.isfinite(v[..., 0]); w = fftconvolve(fin.astype("f4"), K, "same"); B = [fftconvolve(np.where(fin, v[..., c], 0), K, "same") for c in (0, 1)]
    for a, k, ix in L:
        I, J = IJ[k][0][ix], IJ[k][1][ix]; h = w[I, J] > 2.5; ix, I, J = ix[h], I[h], J[h]
        for c in (0, 1): S[a, ix, c] += B[c][I, J] / w[I, J]
        C[a, ix] += 1
U = np.where((C >= 7)[..., None], S / np.maximum(C, 1)[..., None] * 10, np.nan); now = U[0]; cl = np.nanmean(U[1:], 0); ok = np.isfinite(now).all(1) & (np.isfinite(U[1:, :, 0]).sum(0) >= 3); yr = dates(t).year.values
def stats(k):      # per group: normal equations of V on now, cl
    k = k & ok; g, i = np.unique(A.g.values[k].astype(str), return_inverse=True); a, c, v = now[k], cl[k], V[k]; T = lambda p, q: np.bincount(i, (p * q).sum(1)); return np.stack([T(a, a), T(a, c), T(c, c), T(a, v), T(c, v), T(v, v)]), int(k.sum())
def fit(s): det = s[0] * s[2] - s[1] ** 2; return (s[3] * s[2] - s[4] * s[1]) / det, (s[4] * s[0] - s[3] * s[1]) / det
def bs(s, seed): J = np.random.default_rng(seed).integers(0, s.shape[1], (4000, s.shape[1])); return fit(s[:, J].sum(2))[0]
ci = lambda v: np.percentile(v, [2.5, 97.5]).round(3).tolist(); by, bg = (A.kind == "buoy").values, (A.kind == "berg").values; R_ = []; far = np.hypot(*P.T); dp = bat("h", P) if "h" in G else bat(list(G)[0], P)
for lab, k in (("all", np.ones(N, bool)), ("1991-2005", yr <= 2005), ("depth over 3000 m", dp > 3000), ("depth under 3000 m", dp <= 3000), ("Weddell, 60W-20E", (np.degrees(np.arctan2(P[:, 0], P[:, 1])) > -60) & (np.degrees(np.arctan2(P[:, 0], P[:, 1])) < 20))):
    (s, n), (r, n2) = stats(by & k), stats(bg & k); a, c = bs(s, 1), bs(r, 2); f1, f2 = fit(s.sum(1)), fit(r.sum(1)); R_.append(dict(case=lab, buoy=f1[0], blo=ci(a)[0], bhi=ci(a)[1], berg=f2[0], glo=ci(c)[0], ghi=ci(c)[1], ratio=f2[0] / f1[0], lo=ci(c / a)[0], hi=ci(c / a)[1], n_buoy=n, buoys=s.shape[1], n_berg=n2, fam=r.shape[1])); print({p: (round(float(q), 3) if not isinstance(q, (str, int)) else q) for p, q in R_[-1].items()}, "mean-ring slope", round(f1[1], 2), round(f2[1], 2))
pd.DataFrame(R_).to_csv(OUT + f"ice_buoys{'_'+EX if EX else ''}.csv", index=False)
