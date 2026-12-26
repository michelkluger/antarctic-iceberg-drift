"""v18 (stronger, seasonal drift map near the coast) scored exactly like the paper's model, on the same starts; paired with v14 and the trees."""
src = open("s6_forecast.py").read(); exec(src[:src.index("rows, keep = [], []")])
from sklearn.ensemble import HistGradientBoostingRegressor as GB
from sklearn.model_selection import GroupKFold
p10 = T.P - T.at(T.id, d - 10, 1); ice = IceCover().at(T.P, d)      # ice of the start month; missing stays missing
Xa = np.c_[T.P, p30, p10, np.cos(an), np.sin(an), bat("hs", T.P), bat("gx", T.P), bat("gy", T.P), ice]; ft = f.family.values; keep = []
fit = lambda X, y: [GB(max_iter=300, learning_rate=.05, random_state=0).fit(X, y[:, c]) for c in (0, 1)]; pred = lambda m, X: np.stack([q.predict(X) for q in m], 1)
for H in (30, 90):
    E = T.at(T.id, d + H); ok0 = np.isfinite(p30).all(1) & np.isfinite(E).all(1) & (d % 5 == 0); disp = E - T.P; mv = f.past30.values >= 15
    for w, (a, b) in dict(A=(1978, 2013), B=(1978, 2009), C=(2000, 2017), F=(2000, 2017)).items():
        z = np.load(f"{S}{w}_{w}_m_v18{'' if H == 30 else '_d90'}.npz", allow_pickle=True); x0, xe, day, cl = z["x0"].astype(float), z["xe"].astype(float), z["day0"].astype(int), z["cl"].astype(float)
        o = pd.DataFrame(dict(day=day, i=np.arange(len(day)), x0=x0[:, 0], y0=x0[:, 1])).merge(pd.DataFrame(dict(day=d, j=np.arange(len(d)), x=T.P[:, 0], y=T.P[:, 1])), on="day"); o["r"] = np.hypot(o.x - o.x0, o.y - o.y0); o = o[o.r < .5].sort_values("r").drop_duplicates("i"); i, j = o.i.values, o.j.values
        k = np.isfinite(E[j]).all(1) & np.isfinite(p30[j]).all(1) & mv[j] & ~pd.Series(j).duplicated().values; i, j = i[k], j[k]; tr = np.flatnonzero(ok0 & mv & (yr >= a) & (dates(d + H).year.values <= b)); assert dates(d[tr]).year.max() <= b
        oof = np.zeros((len(tr), 2))
        for u, v in GroupKFold(5).split(tr, groups=ft[tr]): oof[v] = pred(fit(Xa[tr[u]], disp[tr[u]]), Xa[tr[v]])
        p = pred(fit(Xa[tr], disp[tr]), Xa[j]); res = disp[tr] - oof; L = np.hypot(*oof.T); q = np.argsort(L); s = np.clip(np.searchsorted(L[q], np.hypot(*p.T)) - K // 2, 0, len(q) - K)
        r = q[s[:, None] + np.arange(K)]; rot = np.arctan2(p[:, 1], p[:, 0])[:, None] - np.arctan2(oof[r][..., 1], oof[r][..., 0]); e = res[r]; e = np.stack([e[..., 0] * np.cos(rot) - e[..., 1] * np.sin(rot), e[..., 0] * np.sin(rot) + e[..., 1] * np.cos(rot)], 2)      # errors turned with the predicted direction
        c = T.P[j][:, None] + p[:, None] + e; y = E[j]; mix = np.concatenate([c[:, ::2], cl[i][:, ::2]], 1)
        keep.append(pd.DataFrame(dict(H=H, w=w, fam=ft[j], seen=np.isin(ft[j], ft[tr]), v=es(cl[i], y), t=es(c, y), m=es(mix, y), vm=np.hypot(*(gm(cl[i]) - y).T), tm=np.hypot(*(gm(c) - y).T), mm=np.hypot(*(gm(mix) - y).T), vc=cover(cl[i], y), tc=cover(c, y), mc=cover(mix, y))))
q = pd.concat(keep); q.to_parquet(OUT + "v18.parquet"); R_ = []
for H in (30, 90):
    for lab, k in [("all four", q[q.H == H])] + [(w, q[(q.H == H) & (q.w == w)]) for w in "ABCF"] + [("families never in training", q[(q.H == H) & ~q.seen])]:
        fm = k.fam.values; D, D2 = (k.v - k.t).values, (k.m - k.v).values; c, c2 = boot(fm, lambda s: D[s].mean()), boot(fm, lambda s: D2[s].mean()); a, b = k.vm.values, k.tm.values; m = boot(fm, lambda s: np.median(a[s]) - np.median(b[s]))
        r = dict(H=H, w=lab, n=len(k), v=k.v.mean(), t=k.t.mean(), d=D.mean(), lo=c[0], hi=c[1], mix=k.m.mean(), dmix=D2.mean(), mlo=c2[0], mhi=c2[1], medv=np.median(a), medt=np.median(b), medlo=m[0], medhi=m[1], covv=k.vc.mean(), covt=k.tc.mean()); R_.append(r)
pd.set_option("display.width", 260); o = pd.DataFrame(R_); o.to_csv(OUT + "v18.csv", index=False); print(o.round(2).to_string())
o_=pd.read_parquet(OUT+"trees.parquet"); assert len(o_)==len(q) and (o_.fam.values==q.fam.values).all() and np.allclose(o_.t.values,q.t.values)      # same starts, same trees
for H in (30,90):
    h=(q.H==H).values
    for lab,k in [("all",h)]+[(w,h&(q.w==w).values) for w in "ABCF"]:
        a,b,g=q.v.values[k],o_.v.values[k],q.fam.values[k]; c=boot(g,lambda s:(a[s]-b[s]).mean()); p=boot(g,lambda s:100*(a[s].mean()/b[s].mean()-1)); m0,m1=q.m.values[k],o_.m.values[k]; print("PAIR",H,lab,"n",k.sum(),"fam",len(set(g)),"v18",a.mean().round(1),"v14",b.mean().round(1),"diff km",(a-b).mean().round(2),c.round(2),"pct",round(100*(a.mean()/b.mean()-1),2),p.round(2),"| median miss",np.median(q.vm.values[k]).round(1),np.median(o_.vm.values[k]).round(1),"| cover",q.vc.values[k].mean().round(3),"| blend",m0.mean().round(1),m1.mean().round(1),"| mean miss",q.vm.values[k].mean().round(1),o_.vm.values[k].mean().round(1))
