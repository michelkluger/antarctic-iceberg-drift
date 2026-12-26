"""v18 (frozen) against v14 and v5 on the 2026 ice-centre positions. See PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
R="C:/Users/miche/iceberg-drift/out/forces/"; S=R+"stopgo/"; NW=R+"new2026/"
def es(c,y):
    a=np.hypot(*(c-y[:,None]).transpose(2,0,1)).mean(1); return a-.5*np.array([np.hypot(q[:,None,0]-q[None,:,0],q[:,None,1]-q[None,:,1]).mean() for q in c])
def gm(c,it=40):
    m=np.median(c,1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
def cib(e,b,f,n=4000):                                                            # % change of the mean, families resampled
    u,i=np.unique(f.astype(str),return_inverse=True); E,B=np.bincount(i,e),np.bincount(i,b); J=np.random.default_rng(0).integers(0,len(u),(n,len(u))); r=100*(E[J].sum(1)/B[J].sum(1)-1); lo,hi=np.percentile(r,[2.5,97.5]); return 100*(e.sum()/b.sum()-1),lo,hi
def show(t): p,lo,hi=t; return f"{p:+.1f}% [{lo:+.1f},{hi:+.1f}]"+("*" if hi<0 or lo>0 else " ")
fx=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]); FAM=fx.groupby("seg").family.first(); G={s:(g.day.values,g[["x","y"]].values) for s,g in fx.groupby("seg")}
def look(G,seg,day,dd,tol=3):
    o=np.full((len(seg),2),np.nan)
    for k,(s,t) in enumerate(zip(seg,day)):
        T,P=G[s]; j=np.searchsorted(T,t+dd,side="right")-1
        if j>=0 and t+dd-T[j]<=tol: o[k]=P[j]
    return o
print("== NEVER-SCORED POSITIONS, ice centre May-Dec 2026"); N=pd.read_parquet(NW+"nic_real.parquet"); GN={s:(g.day.values,g[["x","y"]].values) for s,g in N.groupby("seg")}; RL=set(zip(N.seg[N.real],N.day[N.real])); FN=N.groupby("seg").family.first(); S0=(pd.Timestamp("2026-05-01")-pd.Timestamp("1976-01-01")).days
for d in (28,91):
    z={r:np.load(f"{NW}detail_x_N_N_{'m_' if r in ('v14','v18') else ''}{r}_d{d}.npz",allow_pickle=True) for r in ("old","v5","v14","v18")}; b=z["v5"]; seg,day=b["seg"].astype(str),b["day0"].astype(int); assert all((q["day0"]==b["day0"]).all() for q in z.values())
    keep=np.array([s in GN and t>=S0 and (s,t) in RL and (s,t+d) in RL for s,t in zip(seg,day)]); past=np.full(len(seg),np.nan); past[keep]=np.hypot(*(b["x0"][keep]-look(GN,seg[keep],day[keep],-28)).T); f=np.array([str(FN.get(s,s)) for s in seg]); xe,x0=b["xe"],b["x0"]
    for lab,k in (("moving",keep&(past>=15)),("stuck",keep&(past<15))):
        E={r:es(q["cl"][k].astype(float),xe[k]) for r,q in z.items()}; M={r:np.hypot(*(gm(q["cl"][k].astype(float))-xe[k]).T) for r,q in z.items()}; E["stay"]=M["stay"]=np.hypot(*(x0[k]-xe[k]).T)
        cv=[]
        for q in ("v14","v18"):
            c=z[q]["cl"][k].astype(float); m=c.mean(1); I=np.linalg.inv(np.array([np.cov(a.T)+np.eye(2)*1e-3 for a in c])); dp=np.einsum("nki,nij,nkj->nk",c-m[:,None],I,c-m[:,None]); dt=np.einsum("ni,nij,nj->n",xe[k]-m,I,xe[k]-m); cv.append(f"{q} {(dt<=np.percentile(dp,90,axis=1)).mean():.0%}")
        print(f"{d}d {lab}: n={k.sum()} families={len(set(f[k]))} | median "+" ".join(f"{r} {np.median(M[r]):.1f}" for r in ("stay","old","v5","v14","v18"))+" | average "+" ".join(f"{r} {M[r].mean():.1f}" for r in ("stay","old","v5","v14","v18"))+f" | energy v18 vs v14 {show(cib(E['v18'],E['v14'],f[k]))} vs v5 {show(cib(E['v18'],E['v5'],f[k]))} vs stay {show(cib(E['v18'],E['stay'],f[k]))} | average vs v14 {show(cib(M['v18'],M['v14'],f[k]))} | 90% area "+", ".join(cv))
