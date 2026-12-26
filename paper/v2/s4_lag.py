"""Why do icebergs lag the pack ice? Keel drag (GLORYS daily current at 108 m) and seabed contact. Rule in scripts/stopgo/PREREG.md, 2026-12-24."""
s = open("s4_ice.py", encoding="utf-8").read().split("real = Ua[0, 0]")[0]; a_ = "off = [0, 365, -365, 730, -730, 1095, -1095]"; assert s.count(a_) == 1; exec(s.replace(a_, "off = [0]"))
real = Ua[0, 0]; ax = np.load(RAW + "currents_daily/2010_2017_axes.npz"); CU = np.load(RAW + "currents_daily/2010_2017.npy", mmap_mode="r"); c0, c1 = ax["day"][0], ax["day"][-1]; assert (np.diff(ax["day"]) == 1).all()
def cur(o_):          # displacement of the water at 108 m along the iceberg's path over the 10 days, km, mean of 3 x 3 cells
    s, n = np.zeros((N, 2)), np.zeros(N)
    for k in range(10):
        d = t + o_ + k; ok = np.flatnonzero((d >= c0) & (d <= c1)); lo, la = INV.transform(*((P + V * (k + .5) / 10)[ok].T * 1000)); i = np.clip(np.round((la + 80) * 4).astype(int), 1, 139); j = np.round((lo + 180) * 4).astype(int); r = np.radians(lo); q = np.argsort(d[ok]); ok, i, j, r = ok[q], i[q], j[q], r[q]
        g = np.stack([CU[d[ok] - c0, i + p, (j + w) % 1440].astype("f4") for p in (-1, 0, 1) for w in (-1, 0, 1)]); g[g < -30000] = np.nan
        with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); u, v = np.nanmean(g, 0).T * 1e-3 * 86.4
        e = np.isfinite(u); s[ok[e]] += np.c_[u * np.cos(r) + v * np.sin(r), -u * np.sin(r) + v * np.cos(r)][e]; n[ok[e]] += 1
    return np.where((n == 10)[:, None], s, np.nan)
def fit(X, J): return np.linalg.lstsq(np.stack([x[J].ravel() for x in X], 1), Va[J].ravel(), rcond=None)[0]
k0 = dense & win & np.isfinite(real).all(1) & np.isfinite(Va).all(1)
print("SEABED CONTACT: ice slope alone, all years")
for lab, q in (("all", a.depth > -1), ("under 1000 m", a.depth < 1000), ("over 1000 m", a.depth > 1000), ("over 2000 m", a.depth > 2000), ("over 3000 m", a.depth > 3000)):
    J = np.flatnonzero(k0 & q.values); b = boot(fam[J], lambda z: fit([real], J[z])); print(f"  {lab}: n {len(J)}, families {len(set(fam[J]))}, slope {fit([real], J)[0]:.2f}", np.round(b, 2).ravel().tolist(), flush=True)
print("KEEL DRAG: ice and water at 108 m together, 2010-2017")
for o_ in (0, 365, 730):
    Ca = anom(cur(o_))
    for lab, q in (("all depths", a.depth > -1), ("over 1000 m", a.depth > 1000)):
        J = np.flatnonzero(k0 & q.values & np.isfinite(Ca).all(1)); f = lambda z: (lambda c: np.r_[c, c.sum(), fit([real], J[z])])(fit([real, Ca], J[z])); b = np.round(boot(fam[J], f), 2)
        print(f"  water {o_} days later, {lab}: n {len(J)}, families {len(set(fam[J]))} | ice, water, sum, ice alone {f(np.arange(len(J))).round(2).tolist()} | low {b[0].tolist()} high {b[1].tolist()} | corr ice-water {np.corrcoef(real[J].ravel(), Ca[J].ravel())[0,1]:.2f}, corr berg-water {np.corrcoef(Va[J].ravel(), Ca[J].ravel())[0,1]:.2f}, size km water {np.median(np.hypot(*Ca[J].T)):.1f} ice {np.median(np.hypot(*real[J].T)):.1f} berg {np.median(np.hypot(*Va[J].T)):.1f}", flush=True)
