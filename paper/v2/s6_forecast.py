from common import *
from scipy.spatial import cKDTree
S = R + "out/forces/stopgo/detail_x_"; f = pd.read_parquet(OUT + "tracks.parquet"); T = Tracks(f); d = f.day.values; rng = np.random.default_rng(0); K = 300; yr = dates(d).year.values
p30 = T.P - T.at(T.id, d - 30, 2); an = 2 * np.pi * dates(d).dayofyear.values / 365.25; SE = 365.25 / 2 / np.pi / 45
def feat(P, p, a): return np.c_[P / 200, p / 20, np.cos(a) * SE, np.sin(a) * SE]
def gm(c):
    m = np.median(c, 1)
    for _ in range(40): q = 1 / np.maximum(np.hypot(*(c - m[:, None]).transpose(2, 0, 1)), 1e-3); m = (c * q[..., None]).sum(1) / q.sum(1)[:, None]
    return m
def es(c, y):
    a = np.hypot(*(c - y[:, None]).transpose(2, 0, 1)).mean(1); s = np.zeros(len(c)); g = np.random.default_rng(1)
    for _ in range(20): p = g.permutation(c.shape[1]); q = np.roll(p, 1); s += np.hypot(*(c[:, p] - c[:, q]).transpose(2, 0, 1)).mean(1)
    return a - s / 40
def cover(c, y):          # is the truth within the area holding 90% of the cloud (distance scaled by the cloud's own spread)
    m = c.mean(1); q = c - m[:, None]; C = np.einsum("nki,nkj->nij", q, q) / c.shape[1] + np.eye(2) * .25; I = np.linalg.inv(C); r = np.einsum("nki,nij,nkj->nk", q, I, q); t = np.einsum("ni,nij,nj->n", y - m, I, y - m); return t <= np.quantile(r, .9, axis=1)
assert abs(es(np.zeros((1, 50, 2)), np.array([[3., 4.]]))[0] - 5) < 1e-9          # a point forecast scores its miss
rows, keep = [], []
for H in (30, 90):
    E = T.at(T.id, d + H); ok0 = np.isfinite(p30).all(1) & np.isfinite(E).all(1) & (d % 5 == 0); disp = E - T.P; mv = f.past30.values >= 15
    for w, (a, b) in dict(A=(1978, 2013), B=(1978, 2009), C=(2000, 2017), F=(2000, 2017)).items():
        z = np.load(f"{S}{w}_{w}_m_v14{'' if H == 30 else '_d90'}.npz", allow_pickle=True); x0, xe, day, cl = z["x0"].astype(float), z["xe"].astype(float), z["day0"].astype(int), z["cl"].astype(float)
        # match every saved start to the rebuilt tracks by day and place
        o = pd.DataFrame(dict(day=day, i=np.arange(len(day)), x0=x0[:, 0], y0=x0[:, 1])).merge(pd.DataFrame(dict(day=d, j=np.arange(len(d)), x=T.P[:, 0], y=T.P[:, 1])), on="day"); o["r"] = np.hypot(o.x - o.x0, o.y - o.y0); o = o[o.r < .5].sort_values("r").drop_duplicates("i"); i, j = o.i.values, o.j.values
        nm = np.array([s.split("#")[0].split("/")[0] for s in T.names[T.id[j]]]); sv = np.array([str(s).lower().split("/")[0].split("_")[0] for s in z["seg"][i]]); k = np.isfinite(E[j]).all(1) & np.isfinite(p30[j]).all(1); dup = pd.Series(j).duplicated().values
        dif = np.hypot(*(E[j][k] - xe[i][k]).T); print(H, w, "saved", len(day), "matched", len(i), "usable", int((k & ~dup).sum()), "end differs >1 km", int((dif > 1).sum()), "state differs", int((mv[j][k] == z["gpast"][i][k].astype(bool)).sum()), "names", sv[:2], nm[:2])
        k = k & ~dup; k[k] = dif <= 1; i, j = i[k], j[k]; x, y, C, m, fm = T.P[j], E[j], cl[i], mv[j], f.family.values[j]
        tr = np.flatnonzero(ok0 & (yr >= a) & (dates(d + H).year.values <= b)); n = len(j); F = dict(v14=C)
        F["stays put"] = np.repeat(x[:, None], 2, 1); s = np.zeros((n, K, 2)); g = np.zeros((n, K, 2))
        for q in (True, False):
            t = tr[mv[tr] == q]; e = np.flatnonzero(m == q); L = np.hypot(*disp[t].T)[rng.integers(0, len(t), (len(e), K))]; th = rng.uniform(0, 2 * np.pi, L.shape); s[e] = x[e][:, None] + np.stack([L * np.cos(th), L * np.sin(th)], 2)
            c = (p30[t] * disp[t]).sum() / (p30[t] ** 2).sum(); res = disp[t] - c * p30[t]; g[e] = (x[e] + c * p30[j[e]])[:, None] + res[rng.integers(0, len(t), (len(e), K))]
        F["stays put + spread"], F["keeps going + spread"] = s, g
        tree = cKDTree(feat(T.P[tr], p30[tr], an[tr])); _, nb = tree.query(feat(x, p30[j], an[j]), k=2500, workers=2); nb = tr[nb]; ft = f.family.values
        for lab, other in (("look-alikes, other families", True), ("look-alikes, all families", False)):
            c = np.zeros((n, K, 2))
            for r in range(n): u = nb[r]; u = u[ft[u] != fm[r]] if other else u; u = u[:50]; c[r] = x[r] + disp[u[rng.integers(0, len(u), K)]]
            F[lab] = c
        for lab, c in F.items(): keep.append(pd.DataFrame(dict(H=H, w=w, model=lab, i=np.arange(n), fam=fm, moving=m, miss=np.hypot(*(gm(c) - y).T), es=es(c, y), cov=cover(c, y))))
q = pd.concat(keep); q.to_parquet(OUT + "scores.parquet"); out = []
for H in (30, 90):
    for m in (True, False):
        for w in ("ABCF", "A", "B", "C", "F"):
            k = q[(q.H == H) & (q.moving == m) & q.w.isin(list(w))]; P = {l: v.reset_index(drop=True) for l, v in k.groupby("model", sort=False)}; b = P["v14"]; fm = b.fam.values
            for l, v in P.items():
                r = dict(H=H, moving=m, w=w, model=l, n=len(v), fam=len(set(fm)), miss=v.miss.median(), es=v.es.mean(), cov=v["cov"].mean())
                if l != "v14": A, B_ = v.es.values, b.es.values; D = B_ - A; c = boot(fm, lambda s: D[s].mean()); M = boot(fm, lambda s: np.median(b.miss.values[s]) - np.median(v.miss.values[s])); r.update(d=D.mean(), lo=c[0], hi=c[1], mlo=M[0], mhi=M[1])
                out.append(r)
o = pd.DataFrame(out); o.to_csv(OUT + "forecast.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); print(o.round(2).to_string())
