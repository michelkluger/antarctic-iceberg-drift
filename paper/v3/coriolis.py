"""Is a separate Coriolis term missing? Leftover turning of real moves against forecasts, and turning of daily velocity departures. Rule in stopgo/PREREG.md."""
import numpy as np,pandas as pd,re
R="C:/Users/miche/iceberg-drift/"; rg=np.random.default_rng(3); C=lambda a:a[...,0]+1j*a[...,1]; deg=lambda z:np.degrees(np.angle(z)); fam=lambda s:re.match(r"[a-z]+\d+",s.lower())
P={"2020-2026":"blind_test/detail_x_G_G_m_final_d30","2014-2017":"stopgo/detail_x_A_A_m_v14","2011-2013":"stopgo/detail_x_B_B_m_v14","1992-1999":"stopgo/detail_x_C_C_m_v14"}
def es(X,o): return np.abs(X-o[:,None]).mean(1)-.5*np.array([np.abs(x[:,None]-x[None]).mean() for x in X[:,:150]])
S={}
for w,p in P.items():
    z=np.load(R+"out/forces/"+p+".npz",allow_pickle=True); s=z["seg"].astype(str); f=np.array([(fam(q) or [q])[0] for q in s]); x0=C(z["x0"].astype(float)); o=C(z["xe"].astype(float))-x0; X=C(z["cl"].astype(float))-x0[:,None]; k=(z["gpast"].astype(int)==0)&np.isfinite(o)&np.isfinite(X).all(1); f,o,X=f[k],o[k],X[k]; m=np.median(X.real,1)+1j*np.median(X.imag,1)
    U=np.unique(f); g=[np.flatnonzero(f==u) for u in U]; an=lambda i:deg((np.conj(m[i])*o[i]).sum()); B=[an(np.concatenate([g[j] for j in rg.integers(0,len(U),len(U))])) for _ in range(2000)]
    S[w]=(f,o,X,m,(np.conj(m)*o).sum()); print(f"(a) {w} n {len(o)} families {len(U)} leftover turning {an(np.arange(len(o))):+.1f} deg [{np.percentile(B,2.5):+.1f}, {np.percentile(B,97.5):+.1f}]")
D,F,E0=[],[],[]
for w in S:
    f,o,X,m,_=S[w]; a=np.angle(sum(S[q][4]/abs(S[q][4])*len(S[q][1]) for q in S if q!=w)); e0=es(X,o); e1=es(X*np.exp(1j*a),o); D.append(e1-e0); F.append(np.char.add(w,f)); E0.append(e0); print(f"    {w} turned by {np.degrees(a):+.1f} deg from the other windows: energy {100*(e1-e0).mean()/e0.mean():+.2f}%")
D,F,E0=map(np.concatenate,(D,F,E0)); U=np.unique(F); g=[np.flatnonzero(F==u) for u in U]; B=[(lambda i:100*D[i].mean()/E0[i].mean())(np.concatenate([g[j] for j in rg.integers(0,len(U),len(U))])) for _ in range(2000)]; print(f"    pooled energy change {100*D.mean()/E0.mean():+.2f}% [{np.percentile(B,2.5):+.2f}, {np.percentile(B,97.5):+.2f}]")
t=pd.read_parquet(R+"paper/v2/out/tracks.parquet").sort_values(["berg","day"]).drop_duplicates(["berg","day"]); q=t.groupby("berg"); ok=q.day.diff().eq(1); v=(q.x.diff()+1j*q.y.diff()).where(ok).values; t=t.assign(v=v); sp=pd.Series(np.abs(v),index=t.index).groupby(t.berg).transform(lambda s:s.rolling(11,center=True,min_periods=6).median()); r=pd.Series(v.real,index=t.index).groupby(t.berg).transform(lambda s:s.rolling(31,center=True,min_periods=15).mean())+1j*pd.Series(v.imag,index=t.index).groupby(t.berg).transform(lambda s:s.rolling(31,center=True,min_periods=15).mean()); u=(v-r.values); u[(sp.values<1)|(np.abs(v)>40)]=np.nan; t["u"]=u
L=t.set_index(["berg","day"]).u; ff=np.array([(fam(b) or [b])[0] for b in t.berg])
for l in (1,2,3):
    w=L.reindex(pd.MultiIndex.from_arrays([t.berg,t.day+l])).values; k=np.isfinite(u)&np.isfinite(w); c=np.conj(u[k])*w[k]; n=np.abs(u[k])**2; U,ix=np.unique(ff[k],return_inverse=True); cs=np.bincount(ix,c.real)+1j*np.bincount(ix,c.imag); ns=np.bincount(ix,n); B=[(lambda j:cs[j].sum()/ns[j].sum())(rg.integers(0,len(U),len(U))) for _ in range(2000)]; b=cs.sum()/ns.sum(); print(f"(b) lag {l} d n {k.sum()} families {len(U)} kept {abs(b):.2f} turning {deg(b):+.1f} deg [{np.percentile(deg(np.array(B)),2.5):+.1f}, {np.percentile(deg(np.array(B)),97.5):+.1f}]")
