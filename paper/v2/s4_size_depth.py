"""Does the lag behind the ice shrink with depth at fixed iceberg size, place and ice cover? Rule in scripts/stopgo/PREREG.md, 2026-12-24."""
s = open("s4_ice.py", encoding="utf-8").read().split("real = Ua[0, 0]")[0]; a_ = "off = [0, 365, -365, 730, -730, 1095, -1095]"; assert s.count(a_) == 1; exec(s.replace(a_, "off = [0]"))
real = Ua[0, 0]; k0 = dense & win & np.isfinite(real).all(1) & np.isfinite(Va).all(1); dp, L_ = a.depth.values, a.length.values; lon = np.degrees(np.arctan2(P[:, 0], P[:, 1])); wed = (lon > -60) & (lon < 20)
one = lambda J: (real[J] * Va[J]).sum() / (real[J] ** 2).sum()
R9 = []
for lab, q in (("all", np.ones(N, bool)), ("under 40 km", L_ < 40), ("40 km and over", L_ >= 40), ("Weddell", wed), ("elsewhere", ~wed), ("ice cover 0.95+", C >= .95)):
    o = []
    for d in (dp < 1000, (dp >= 1000) & (dp <= 3000), dp > 3000):
        J = np.flatnonzero(k0 & q & d); b = np.ravel(boot(fam[J], lambda z: np.array([one(J[z])]))); R9.append(dict(group=lab, depth=["under 1 km", "1 to 3 km", "over 3 km"][len(o)], slope=one(J), lo=b[0], hi=b[1], n=len(J), fam=len(set(fam[J])))); o.append(f"{one(J):.2f} [{b[0]:.2f}, {b[1]:.2f}] n {len(J)} fam {len(set(fam[J]))} length {np.nanmedian(L_[J]):.0f}")
    print(lab, "| <1000:", o[0], "| 1000-3000:", o[1], "| >3000:", o[2], flush=True)
pd.DataFrame(R9).to_csv(OUT + "ice_depth.csv", index=False)
J = np.flatnonzero(k0 & np.isfinite(L_) & (dp > 0)); z = lambda v: (v - v.mean()) / v.std(); h, l = z(np.log(dp[J])), z(L_[J])
def f(i): R = real[J[i]]; X = np.stack([R.ravel(), (R * h[i, None]).ravel(), (R * l[i, None]).ravel()], 1); return np.linalg.lstsq(X, Va[J[i]].ravel(), rcond=None)[0]
print("joint: ice, ice x depth, ice x length", f(np.arange(len(J))).round(3), np.round(boot(fam[J], f), 3).tolist(), "corr depth-length", round(np.corrcoef(h, l)[0, 1], 2), "n", len(J))
