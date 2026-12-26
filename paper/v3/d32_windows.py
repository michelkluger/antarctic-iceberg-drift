"""Were the six windows of Figure 1 a lucky pick? All saved 90-day forecasts of D32, every possible non-overlapping choice, and why the gaps exist."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
z=np.load(R+"out/forces/blind_test/detail_x_G_G_m_final_d90.npz",allow_pickle=True); i,j=match(z); E=T.at(T.id,d+90); ok=np.isfinite(E[j]).all(1); same=np.zeros(len(j),bool); same[ok]=np.hypot(*(E[j[ok]]-z["xe"][i[ok]]).T)<=1
S=np.asarray(f.seg).astype(str); a=np.array([s.startswith("d32/ascat") for s in S[j]]); m90=np.hypot(*(np.median(z["cl"][i].astype(float),1)-E[j]).T)
def inside(c,y): V=np.linalg.inv(np.cov(c.T)); q=lambda p:np.einsum("ni,ij,nj->n",p-c.mean(0),V,p-c.mean(0)); return bool(q(y[None])[0]<=np.percentile(q(c),90))
o=[n for n in np.flatnonzero(a)[np.argsort(d[j[a]])]]; fig=[]; last=-1e9
for n in o:
    if ok[n] and same[n] and mv[j[n]] and np.isfinite(p30[j[n]]).all() and d[j[n]]>=last+90: fig.append(n); last=d[j[n]]
print("saved starts of D32:",len(o),"| moving",sum(bool(mv[j[n]]) for n in o),"| moving and end known",sum(bool(mv[j[n]] and same[n]) for n in o))
for n in o: print(str(dates(d[j[n]]))[:10],"moving" if mv[j[n]] else "not moving","end known" if same[n] else "end UNKNOWN",f"miss {m90[n]:.0f} travelled {np.hypot(*(E[j[n]]-T.P[j[n]])):.0f} {'inside' if inside(z['cl'][i[n]].astype(float),E[j[n]]) else 'OUTSIDE'}" if same[n] else "","<- FIGURE" if n in fig else "")
g=f[S=="d32/ascat"] if (S=="d32/ascat").any() else f[a_:=np.array([s.startswith("d32/ascat") for s in S])]; g=g.sort_values("day"); t=g.day.values.astype(float); xy=g[["x","y"]].values.astype(float); print("track",len(g),str(dates(t[0]))[:10],str(dates(t[-1]))[:10]); q=np.flatnonzero(np.diff(t)>5); print("data gaps over 5 days:",[(str(dates(t[k]))[:10],int(t[k+1]-t[k])) for k in q])
t0,t1=d[j[fig[0]]],d[j[fig[-1]]]+90; cov=[(d[j[n]],d[j[n]]+90) for n in fig]; pos=(t>=t0)&(t<=t1); un=pos&~np.array([any(u<=v<=w for u,w in cov) for v in t]); print("positions in the span",pos.sum(),"outside the six windows",un.sum())
U=[n for n in o if mv[j[n]] and same[n]]; dd=np.array([d[j[n]] for n in U]); mm=np.array([m90[n] for n in U]); print("ALL usable starts",len(U),"median miss",np.median(mm).round(),"mean",mm.mean().round(),"inside",sum(inside(z["cl"][i[n]].astype(float),E[j[n]]) for n in U))
res=[]                              # every maximal set of windows at least 90 days apart
def grow(s):
    nx=[k for k in range(len(U)) if (not s or dd[k]>=dd[s[-1]]+90)]
    if not nx: res.append(s); return
    e=dd[nx[0]]+90
    for k in nx:
        if dd[k]<e: grow(s+[k])
grow([]); md=np.array([np.median(mm[s]) for s in res]); me=np.median([m90[n] for n in fig]); print("possible sets",len(res),"sizes",sorted({len(s) for s in res}),"median miss over sets: median",np.median(md).round(),"range",md.min().round(),md.max().round(),"| figure",me.round(),"| share of sets as good or better",np.mean(md<=me+.01).round(2))
