"""How close is the covariate model wc to the best its own randomness allows? Rule in scripts/stopgo/PREREG.md, 2026-12-24."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py", encoding="utf-8").read().split("MENU=")[0])      # tracks, match(), depth
HS = bat("hs", T.P)
B = "C:/Users/miche/iceberg-drift/out/forces/cov_test/detail_x_G_G_m_final_wc_d%d.npz"; rng = np.random.default_rng(0); dst = lambda a, b: np.hypot(*np.moveaxis(a - b, -1, 0))
for H in (30, 90):
    z = np.load(B % H, allow_pickle=True); i, j = match(z); E = T.at(T.id, d + H); k = np.isfinite(E[j]).all(1) & np.isfinite(p30[j]).all(1); k[k] = np.hypot(*(E[j[k]] - z["xe"][i[k]]).T) <= 1; k &= mv[j]; i, j = i[k], j[k]      # the forecasts scored in scripts/blind/score.py
    c, x0, xe, day, fam, dep = z["cl"][i].astype(float), T.P[j], E[j], z["day0"][i].astype(int), ft[j], HS[j]; M = c.shape[1]; assert len(c) == {30: 638, 90: 517}[H]
    S = np.array([dst(q[:, None], q[None]).sum() for q in c])                     # sum of distances between all simulated ends
    real = dst(c, xe[:, None]).mean(1) - S / (2 * M * (M - 1)); still = dst(xe, x0); lim, lst = np.zeros(len(c)), np.zeros(len(c))
    for j in rng.choice(M, 20, replace=False):
        t = dst(c, c[:, j, None]); lim += t.sum(1) / (M - 1) - (S - 2 * t.sum(1)) / (2 * (M - 1) * (M - 2)); lst += dst(c[:, j], x0)
    lim /= 20; lst /= 20; mon = dates(day).month.values; north = np.hypot(*x0.T) > 3340
    print(H, "days, n", len(c), "families", len(set(fam)), "score real", real.mean().round(1), "limit", lim.mean().round(1), "no motion real", still.mean().round(1), "simulated", lst.mean().round(1))
    by = {g: (real - lim)[fam == g].sum() for g in set(fam)}; print("  gap by family, share of all km:", {g: round(v / (real - lim).sum(), 2) for g, v in sorted(by.items(), key=lambda t: -t[1])[:5]}); top = max(by, key=by.get)
    for lab, k in (("all", mon > 0), ("Dec-Feb", np.isin(mon, (12, 1, 2))), ("Mar-Nov", ~np.isin(mon, (12, 1, 2))), ("north of 60S", north), ("south of 60S", ~north), ("under 1000 m", dep < 1000), ("over 1000 m, south", (dep >= 1000) & ~north), ("without the largest-gap family", None)):
        k = fam != top if k is None else k; g, i = np.unique(fam[k], return_inverse=True); a = np.stack([np.bincount(i, v[k]) for v in (real, still, lim, lst)]); J = rng.integers(0, len(g), (4000, len(g))); f = lambda s: (100 * (1 - s[0] / s[1]), 100 * (1 - s[2] / s[3])); r, l = f(a.sum(1)); br, bl = f(a[:, J].sum(2)); print(f"  {lab}: n {k.sum()} fam {len(g)} | skill real {r:.1f} limit {l:.1f} gap {l-r:+.1f} {np.percentile(bl-br,[2.5,97.5]).round(1).tolist()}")
