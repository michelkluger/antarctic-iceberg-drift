"""After the main result was seen: does v14 still win if the look-alikes get more neighbours and a wider cloud? And starts without a 30-day history."""
src = open("s6_forecast.py").read(); exec(src[:src.index("rows, keep = [], []")])
# widening factor per setting picked on 2000-2009 starts (training side only), then used on all windows
def cloud(x, nb, fm, k, wd, n):
    c = np.zeros((n, K, 2))
    for r in range(n): u = nb[r]; u = u[ft[u] != fm[r]][:k]; e = disp[u]; m = e.mean(0); c[r] = x[r] + m + wd * (e[rng.integers(0, len(u), K)] - m)
    return c
ft = f.family.values; keep = []
for H in (30, 90):
    E = T.at(T.id, d + H); ok0 = np.isfinite(p30).all(1) & np.isfinite(E).all(1) & (d % 5 == 0); disp = E - T.P; mv = f.past30.values >= 15
    t0 = np.flatnonzero(ok0 & (yr >= 2000) & (dates(d + H).year.values <= 2009)); cal = rng.permutation(t0[mv[t0]])[:1200]; _, nb = cKDTree(feat(T.P[t0], p30[t0], an[t0])).query(feat(T.P[cal], p30[cal], an[cal]), k=6000, workers=2); nb = t0[np.minimum(nb, len(t0) - 1)]
    g = {(k, wd): es(cloud(T.P[cal], nb, ft[cal], k, wd, len(cal)), E[cal]).mean() for k in (25, 50, 100, 200, 400) for wd in (1, 1.25, 1.5)}; best = min(g, key=g.get); print(H, "picked neighbours, widening", best, {k: round(v, 1) for k, v in g.items()})
    for w, (a, b) in dict(A=(1978, 2013), B=(1978, 2009), C=(2000, 2017), F=(2000, 2017)).items():
        z = np.load(f"{S}{w}_{w}_m_v14{'' if H == 30 else '_d90'}.npz", allow_pickle=True); x0, xe, day, cl, gp = z["x0"].astype(float), z["xe"].astype(float), z["day0"].astype(int), z["cl"].astype(float), z["gpast"].astype(bool)
        o = pd.DataFrame(dict(day=day, i=np.arange(len(day)), x0=x0[:, 0], y0=x0[:, 1])).merge(pd.DataFrame(dict(day=d, j=np.arange(len(d)), x=T.P[:, 0], y=T.P[:, 1])), on="day"); o["r"] = np.hypot(o.x - o.x0, o.y - o.y0); o = o[o.r < .5].sort_values("r").drop_duplicates("i"); i, j = o.i.values, o.j.values
        no = ~np.isfinite(p30[j]).all(1); mm = np.hypot(*(gm(cl[i]) - xe[i]).T); st = np.hypot(*(x0[i] - xe[i]).T); print(H, w, "no 30-day history", int(no.sum()), "called moving by the saved run", int((no & ~gp[i]).sum()), "median miss v14 / stays put", np.median(mm[no]).round(1), np.median(st[no]).round(1))
        k = np.isfinite(E[j]).all(1) & np.isfinite(p30[j]).all(1) & mv[j] & ~pd.Series(j).duplicated().values; i, j = i[k], j[k]; tr = np.flatnonzero(ok0 & (yr >= a) & (dates(d + H).year.values <= b)); _, nb = cKDTree(feat(T.P[tr], p30[tr], an[tr])).query(feat(T.P[j], p30[j], an[j]), k=6000, workers=2); nb = tr[nb]
        c = cloud(T.P[j], nb, ft[j], *best, len(j)); y = E[j]; hs = bat("hs", T.P[j]); sea = dates(d[j]).month.values; q = dict(H=H, w=w, fam=ft[j], v=es(cl[i], y), r=es(c, y), vm=np.hypot(*(gm(cl[i]) - y).T), rm=np.hypot(*(gm(c) - y).T), vc=cover(cl[i], y), rc=cover(c, y), dep=hs, month=sea, past=f.past30.values[j]); keep.append(pd.DataFrame(q))
        # v14 trained on some of the same icebergs: score families it never saw in training
        keep[-1]["seen"] = np.isin(ft[j], np.unique(ft[tr]))
q = pd.concat(keep); q.to_parquet(OUT + "rivals.parquet")
def line(lab, k): fm, D = k.fam.values, (k.v - k.r).values; c = boot(fm, lambda s: D[s].mean()); M = (k.vm.values, k.rm.values); m = boot(fm, lambda s: np.median(M[0][s]) - np.median(M[1][s])); print(lab, "n", len(k), "fam", len(set(fm)), "energy v14 %.1f rival %.1f diff %.2f" % (k.v.mean(), k.r.mean(), D.mean()), c.round(2), "| median %.1f %.1f" % (k.vm.median(), k.rm.median()), m.round(1), "| cover %.2f %.2f" % (k.vc.mean(), k.rc.mean()))
for H in (30, 90):
    k = q[q.H == H]; line(f"{H} d pooled", k)
    for w in "ABCF": line(f"  window {w}", k[k.w == w])
    line("  families never in training", k[~k.seen]); line("  families in training", k[k.seen])
    for a, b in ((0, 1000), (1000, 3000), (3000, 9000)): line(f"  depth {a}-{b}", k[(k.dep >= a) & (k.dep < b)])
    for lab, m in (("Dec-Feb", (12, 1, 2)), ("Jun-Aug", (6, 7, 8))): line("  " + lab, k[k.month.isin(m)])
