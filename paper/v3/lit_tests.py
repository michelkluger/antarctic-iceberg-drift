"""Do findings of Aoki 2003, Marson 2024, Turnbull 2010, MacAyeal 2008 hold in our tracks? Rules in scripts/stopgo/PREREG.md, 2026-12-27.
Run: python lit_tests.py AMCDS   (T needs raw/wind/slp_*.npz from scripts/fetch_slp_wb2.py)"""
import os, sys; os.chdir("C:/Users/miche/iceberg-drift/paper/v2"); sys.path.insert(0, "."); DO = sys.argv[1]; sys.argv = sys.argv[:1]
E = {}; exec(open("s4_ice.py", encoding="utf-8").read().split("Va, Ua, Wa, Wb = anom(V)")[0].replace("off = [0, 365, -365, 730, -730, 1095, -1095]", "off = [0, 365]"), E)
import numpy as np, pandas as pd
a, V, U, W, fam, P, Q, t, win, cell, anom, vcorr, boot, bat, dates, Tracks, IceCover, OUT = [E[k] for k in ("a", "V", "U", "W", "fam", "P", "Q", "t", "win", "cell", "anom", "vcorr", "boot", "bat", "dates", "Tracks", "IceCover", "OUT")]
Va, I0, I1, Wa = anom(V), anom(U[0, 0]), anom(U[365, 0]), anom(W); dense = a.ice.values >= .86; dep = a.depth.values; lon = a.lon.values; mo = a.month.values
fin = lambda *x: np.logical_and.reduce([np.isfinite(q).all(1) for q in x]); f2 = lambda v: np.round(v, 2)
m0 = vcorr(I0, Va, fam, dense & win); print("check against Table S3 (0.431)", m0); assert abs(m0["corr"] - .431) < .002
sec = (lon >= -30) & (lon <= 70)

if "A" in DO:
    k = dense & win & fin(I0, I1, Va, Wa)
    cor = lambda u, q: (u[q] * Va[q]).sum() / np.sqrt((u[q] ** 2).sum() * (Va[q] ** 2).sum()); sl = lambda u, q: (u[q] * Va[q]).sum() / (u[q] ** 2).sum()
    for lab, s in (("30W-70E", sec), ("30W-0", sec & (lon < 0)), ("0-70E", sec & (lon >= 0)), ("elsewhere", ~sec), ("30W-70E, over 300 m", sec & (dep >= 300))):
        J = np.flatnonzero(k & s); st = lambda q: np.array([cor(I0, J[q]), cor(I1, J[q]), cor(I0, J[q]) - cor(I1, J[q]), sl(I0, J[q]), cor(Wa, J[q]), cor(I0, J[q]) - cor(Wa, J[q])]); al = np.arange(len(J)); lo, hi = boot(fam[J], st)
        print("A1", lab, "n", len(J), "fam", len(set(fam[J])), "| ice, next year, diff, slope, wind, ice-wind:", *[f"{v:.2f} [{l:.2f}, {h:.2f}]" for v, l, h in zip(st(al), lo, hi)])
    g = a[["gx", "gy"]].values; w = np.c_[-g[:, 1], g[:, 0]] / np.maximum(np.hypot(*g.T), 1e-9)[:, None]          # along the contour
    r = np.hypot(*P.T); west = np.c_[-P[:, 1], P[:, 0]] / r[:, None]          # check below: must lower longitude
    q = P[:1] + west[:1] * 10; assert ((np.degrees(np.arctan2(q[0, 0], q[0, 1])) - np.degrees(np.arctan2(P[0, 0], P[0, 1])) + 180) % 360 - 180) < 0
    w *= np.sign((w * west).sum(1))[:, None]; vb, vi = (V * w).sum(1) / 10, (U[0, 0] * w).sum(1) / 10
    aut, spr = np.isin(mo, (4, 5, 6, 7)), np.isin(mo, (9, 10, 11))
    def season(y, J):          # mean difference autumn - spring inside cells, weight n1 n0 / (n1 + n0)
        c = np.unique(c200[J], return_inverse=True)[1]; h = aut[J]; n1, n0 = np.bincount(c, h, c.max() + 1), np.bincount(c, ~h, c.max() + 1); s1, s0 = np.bincount(c, h * y[J], c.max() + 1), np.bincount(c, ~h * y[J], c.max() + 1); u = (n1 > 0) & (n0 > 0); ww = n1[u] * n0[u] / (n1 + n0)[u]
        return ((s1[u] / n1[u] - s0[u] / n0[u]) * ww).sum() / ww.sum()
    c200 = np.unique(np.floor(P / 200), axis=0, return_inverse=True)[1].ravel(); base = (aut | spr) & (dep >= 300) & (dep <= 3000)
    for lab, s in (("30W-70E", sec), ("elsewhere", ~sec)):
        J = np.flatnonzero(base & s & np.isfinite(vi)); st = lambda q: np.array([season(vb, J[q]), season(vi, J[q]), season(vb - vi, J[q])]); lo, hi = boot(fam[J], st); J2 = np.flatnonzero(base & s)
        print("A2", lab, "n", len(J), "fam", len(set(fam[J])), "km/day autumn minus spring | berg, ice, berg minus ice:", *[f"{v:.2f} [{l:.2f}, {h:.2f}]" for v, l, h in zip(st(np.arange(len(J))), lo, hi)], "| all moves incl. no ice data n", len(J2), round(season(vb, J2), 2), "| means berg aut/spr", f2(vb[J][aut[J]].mean()), f2(vb[J][spr[J]].mean()), "ice", f2(vi[J][aut[J]].mean()), f2(vi[J][spr[J]].mean()))
    for lo_, hi_ in ((50, 70), (30, 50), (10, 30), (-10, 10), (-30, -10)):
        J = np.flatnonzero((lon >= lo_) & (lon < hi_) & (dep >= 300) & (dep <= 3000)); c = boot(fam[J], lambda q: vb[J][q].mean()); print("A3 westward km/day", lo_, hi_, "n", len(J), "fam", len(set(fam[J])), f2(vb[J].mean()), f2(c))

if "G" in DO:          # exploratory, added after seeing A2: has the ocean model's current the same season and the same westward speed-up?
    sys.path.insert(0, "C:/Users/miche/iceberg-drift/scripts"); from currents import Currents
    RW = "C:/Users/miche/iceberg-drift/raw"; G1, G2 = Currents(RW, True), Currents(RW + "/currents_early", True); G1.d.update(G2.d); G1.clim = {m: tuple(np.mean([v[c] for (y, q), v in G1.d.items() if q == m], 0) for c in (0, 1)) for m in range(1, 13)}
    mid = P + V / 2; cu = np.zeros((len(a), 2))
    for m in range(1, 13): h = mo == m; cu[h] = G1._bil(*G1.clim[m], *mid[h].T)
    vc = (cu * w).sum(1); vw = (W * w).sum(1) / 10
    for lab, s in (("30W-70E", sec), ("elsewhere", ~sec)):
        J = np.flatnonzero(base & s & np.isfinite(vi)); st = lambda q: np.array([season(vb, J[q]), season(vi, J[q]), season(vc, J[q]), season(vw, J[q])]); lo, hi = boot(fam[J], st); print("G season, km/day", lab, "| berg, ice, current 0-250 m, 2% of wind:", *[f"{v:.2f} [{l:.2f}, {h:.2f}]" for v, l, h in zip(st(np.arange(len(J))), lo, hi)])
    J = np.flatnonzero(sec & (dep >= 300) & (dep <= 3000)); print("G by month, berg / current / n", {m: (f2(vb[J][mo[J] == m].mean()), f2(vc[J][mo[J] == m].mean()), int((mo[J] == m).sum())) for m in range(1, 13)})
    for lo_, hi_ in ((50, 70), (30, 50), (10, 30), (-10, 10), (-30, -10)): J = np.flatnonzero((lon >= lo_) & (lon < hi_) & (dep >= 300) & (dep <= 3000)); print("G westward", lo_, hi_, "berg", f2(vb[J].mean()), "current", f2(vc[J].mean()))

if "M" in DO:
    from scipy.ndimage import distance_transform_edt
    S = IceCover(); cell_km = abs(S.x[1] - S.x[0]); mid = P + V / 2; dt = dates(t); mk = dt.year.values * 12 + dt.month.values - 1; ed = np.full(len(a), np.nan)
    for q in np.unique(mk):
        h = np.flatnonzero(S.m == q)
        if not len(h): continue
        c = S.c[h[0]]
        if np.isfinite(c).sum() < 1000: continue
        d = distance_transform_edt(~(np.isfinite(c) & (c < .15))) * cell_km; n = np.flatnonzero(mk == q); i = np.clip(np.round((mid[n, 0] - S.x[0]) / (S.x[1] - S.x[0])).astype(int), 0, len(S.x) - 1); j = np.clip(np.round((mid[n, 1] - S.y[0]) / (S.y[1] - S.y[0])).astype(int), 0, len(S.y) - 1); ed[n] = d[j, i]
    wu, wv, wd, wla, wlo = [E[k] for k in ("wu", "wv", "wd", "wla", "wlo")]; i = abs(wla[:, None] - a.lat.values).argmin(0); j = np.round((lon % 360) / (wlo[1] - wlo[0])).astype(int) % len(wlo); ws = np.mean([np.hypot(wu[t + k - wd[0], i, j], wv[t + k - wd[0], i, j]) for k in range(10)], 0)
    J = np.flatnonzero((a.ice.values >= .95) & win & fin(I0, I1, Va) & np.isfinite(ed)); cut = np.quantile(ws[J], 2 / 3); F = np.c_[np.ones(len(a)), ed < 200, ws >= cut, dep > 3000].astype(float); print("M n", len(J), "fam", len(set(fam[J])), "wind cut m/s", f2(cut), "near edge", int(F[J, 1].sum()), "fam", len(set(fam[J][F[J, 1] > 0])), "deep share near/far", f2(F[J][F[J, 1] > 0][:, 3].mean()), f2(F[J][F[J, 1] == 0][:, 3].mean()), "edge quantiles", np.quantile(ed[J], [.05, .25, .5, .75]).round())
    fit = lambda u, J: np.linalg.lstsq(np.concatenate([F[J] * u[J, c:c + 1] for c in (0, 1)]), Va[J].T.ravel(), rcond=None)[0]
    for lab, u in (("ice", I0), ("CONTROL next year", I1)): lo, hi = boot(fam[J], lambda q: fit(u, J[q])); print("M", lab, "| base, near edge, windy, deep:", *[f"{v:.2f} [{l:.2f}, {h:.2f}]" for v, l, h in zip(fit(u, J), lo, hi)])
    for lab, q in (("near", F[:, 1] > 0), ("far", F[:, 1] == 0), ("windy", F[:, 2] > 0), ("calmer", F[:, 2] == 0), ("far, deep", (F[:, 1] == 0) & (dep > 3000)), ("near, deep", (F[:, 1] > 0) & (dep > 3000))): h = np.zeros(len(a), bool); h[J] = q[J]; print("M alone", lab, vcorr(I0, Va, fam, h))

if "T" in DO:
    z = [np.load(f"C:/Users/miche/iceberg-drift/raw/wind/slp_{y}.npz") for y in range(1991, 2022)]; pd_ = np.concatenate([q["day"] for q in z]); assert (np.diff(pd_) == 1).all(); p = np.concatenate([q["p"] for q in z]); la, lo_ = z[0]["lat"], z[0]["lon"]; mid = P + V / 2
    from scipy.ndimage import map_coordinates
    pad = np.concatenate([p, p[:, :, :1]], 2); INV = E["INV"]
    def grad(o_, h=150.):          # minus the pressure gradient, Pa per 100 km, map axes
        g = np.zeros((len(a), 2))
        for c in (0, 1):
            for s in (1, -1):
                q = mid.copy(); q[:, c] += s * h; L, B = INV.transform(*(q.T * 1000)); fi, fj = (la[0] - B) / (la[0] - la[1]), (L % 360) / (lo_[1] - lo_[0])
                for d in range(10): g[:, c] -= s * map_coordinates(pad, [t + o_ + d - pd_[0], fi, fj], order=1, mode="nearest") / 10 / (2 * h / 100)
        return g
    ok = t + 375 <= pd_[-1]; G0, G1 = [np.where(ok[:, None], grad(o_), np.nan) for o_ in (0, 365)]; Ga, Gb = anom(G0), anom(G1); rot = lambda u: np.c_[-u[:, 1], u[:, 0]]
    J = np.flatnonzero((dep > 500) & fin(I0, Wa, Va, Ga, Gb)); rg = np.random.default_rng(0); fo = {f: i % 10 for i, f in enumerate(rg.permutation(np.unique(fam[J])))}; fd = np.array([fo[f] for f in fam[J]]); y = Va[J]
    c_ = np.corrcoef(np.r_[Ga[J, 0], Ga[J, 1], ], np.r_[Wa[J, 0], Wa[J, 1]])[0, 1]; z2 = (np.conj(Ga[J] @ [1, 1j]) * (Wa[J] @ [1, 1j])).sum(); print("T n", len(J), "fam", len(set(fam[J])), "| tie of pressure push and wind (vector, free turning)", f2(abs(z2) / np.sqrt((Ga[J] ** 2).sum() * (Wa[J] ** 2).sum())), "turn deg", round(np.degrees(np.angle(z2))))
    def held(X):
        X = np.stack([x[J] for x in X], 2); r = np.empty_like(y)
        for f in range(10): tr = fd != f; b = np.linalg.lstsq(X[tr].reshape(-1, X.shape[2]), y[tr].ravel(), rcond=None)[0]; r[~tr] = y[~tr] - X[~tr] @ b
        return r
    base = [I0, rot(I0), Wa, rot(Wa)]; ss = (y ** 2).sum(1); R = {n: (held(X) ** 2).sum(1) for n, X in (("ice+wind", base), ("+pressure", base + [Ga, rot(Ga)]), ("+pressure next year", base + [Gb, rot(Gb)]), ("ice only", base[:2]), ("ice+pressure, no wind", base[:2] + [Ga, rot(Ga)]))}
    for n in R: st = lambda q: np.array([1 - R[n][q].sum() / ss[q].sum(), (R["ice+wind"][q] - R[n][q]).sum() / ss[q].sum()]); lo, hi = boot(fam[J], st); v = st(np.arange(len(J))); print("T held-out explained", n, f"{v[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] gain over ice+wind {v[1]:+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}]")
    X = np.stack([x[J] for x in base + [Ga, rot(Ga)]], 2); f = lambda q: np.linalg.lstsq(X[q].reshape(-1, 6), y[q].ravel(), rcond=None)[0]; print("T coefficients ice, turned, wind, turned, push to low pressure, turned left", f2(f(np.arange(len(J)))), f2(boot(fam[J], f)).tolist())

f = pd.read_parquet(OUT + "tracks.parquet"); T = Tracks(f); d = f.day.values; fm = f.family.values; past = f.past30.values; H = bat("h", T.P)
if "C" in DO:
    from scipy.spatial import cKDTree
    key = T.id.astype(np.int64) * 100000 + d + 30; i = np.clip(np.searchsorted(T.key, key), 0, len(d) - 1); nxt = np.where(T.key[i] == key, past[i], np.nan); k = np.flatnonzero((d % 5 == 0) & (past >= 15) & np.isfinite(nxt)); y = nxt[k] < 15; by = {q: g for q, g in pd.Series(np.arange(len(d))).groupby(d)}; bg = f.berg.values
    def neigh(o_, other=False):
        out = np.full(len(k), np.nan)
        for q, g in pd.Series(np.arange(len(k))).groupby(d[k]):
            if q + o_ not in by: continue
            n = by[q + o_].values; g = g.values; out[g] = 0
            for u, L in zip(g, cKDTree(T.P[n]).query_ball_point(T.P[k[g]], 50)):
                h = n[L]; h = h[(bg[h] != bg[k[u]]) & (np.hypot(*(T.P[h] - T.P[k[u]]).T) >= 1)]; h = h[fm[h] != fm[k[u]]] if other else h; out[u] = len(h) > 0
        return out
    c = np.unique(np.floor(T.P[k] / 100), axis=0, return_inverse=True)[1].ravel()
    def mh(x, q):
        q = q[np.isfinite(x[q])]; u = np.unique(c[q], return_inverse=True)[1]; e = x[q] > 0; s = lambda w: np.bincount(u, w, u.max() + 1); n1, n0 = s(e * 1.), s(~e * 1.); n = n1 + n0; return (s(e * y[q]) * n0 / n).sum() / (s(~e * y[q]) * n1 / n).sum()
    for lab, z, oth in (("all depths", H[k] > -1, False), ("over 500 m", H[k] >= 500, False), ("neighbour from another family", H[k] > -1, True)):
        N = {o_: neigh(o_, oth) for o_ in (0, 365, -365)}; J = np.flatnonzero(z); st = lambda q: (lambda r: np.array([r[0], r[1], r[2], r[0] / np.sqrt(r[1] * r[2])]))([mh(N[o_], J[q]) for o_ in (0, 365, -365)]); lo, hi = boot(fm[k][J], st)
        print("C", lab, "n", len(J), "with neighbour", int(np.nansum(N[0][J])), "fam", len(set(fm[k][J][N[0][J] == 1])), "stuck with/without", f2(y[J][N[0][J] == 1].mean()), f2(y[J][N[0][J] == 0].mean()), "| RR real, +1 y, -1 y, real/control:", *[f"{v:.2f} [{l:.2f}, {h:.2f}]" for v, l, h in zip(st(np.arange(len(J))), lo, hi)])

if "D" in DO:
    from scipy.ndimage import minimum_filter
    z = np.load("C:/Users/miche/iceberg-drift/raw/bathy/map_depth_2500m.npz"); ax, D, L = z["ax"], z["d"].astype("f4"), z["land"]; j, i = [np.clip(np.round((T.P[:, c] - ax[0]) / 2.5).astype(int), 0, len(ax) - 1) for c in (1, 0)]; print("D map against 10 km map, corr", f2(np.corrcoef(D[j, i], H)[0, 1]), "median map depth", np.median(D[j, i]))
    s5 = (d % 5 == 0) & np.isfinite(past); st = past < 15
    for r_ in (10, 25):
        n = int(r_ / 2.5); g = np.hypot(*np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1))) <= n; sh = minimum_filter(D, footprint=g)[j, i]
        for lo_, hi_ in ((500, 700), (700, 1000), (1000, 2000)):
            for lab, q in (("stuck", st), ("moving", ~st)): J = np.flatnonzero(s5 & q & (D[j, i] >= lo_) & (D[j, i] < hi_)); v = sh[J] < 350; ci = boot(fm[J], lambda x: v[x].mean()); print("D within", r_, "km, water", lo_, hi_, lab, "n", len(J), "fam", len(set(fm[J])), "share with seabed under 350 m", f2(v.mean()), f2(ci))

if "S" in DO:
    g = f.sort_values(["berg", "day"]).drop_duplicates(["berg", "day"]); r = []
    for b, h in g.groupby("berg"): L = np.unwrap(np.radians(h.lon.values)); r.append(dict(berg=b, family=h.family.iloc[0], net=np.degrees(L[-1] - L[0]), lat=h.lat.iloc[-1], lat0=h.lat.iloc[0], lon0=h.lon.iloc[0], lon1=h.lon.iloc[-1], km=np.hypot(h.x.iloc[-1] - h.x.iloc[0], h.y.iloc[-1] - h.y.iloc[0])))
    r = pd.DataFrame(r); m = r[r.km >= 200]; so = g[g.lat < -63]; r2 = []
    for b, h in so.groupby("berg"): L = np.unwrap(np.radians(h.lon.values)); r2.append((h.family.iloc[0], np.degrees(L[-1] - L[0]), np.hypot(h.x.iloc[-1] - h.x.iloc[0], h.y.iloc[-1] - h.y.iloc[0])))
    r2 = pd.DataFrame(r2, columns=["family", "net", "km"]); q = r2[r2.km >= 200]; print("S whole track, net 200+ km: icebergs", len(m), "westward", f2((m.net < 0).mean()), "| south of 63 S:", len(q), "westward", f2((q.net < 0).mean()), "families", q.family.nunique())
    n = g[(g.lat > -63)].groupby("berg").first(); print("S first position north of 63 S, icebergs by 30-degree sector", (np.floor(n.lon / 30) * 30).value_counts().sort_index().to_dict(), "of", len(n))
