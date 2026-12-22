"""v5 (sea-ice push, offshore kicks, radar-corrected releases) on the 2026 ice-centre positions. Rule in PREREG.md."""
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
    z={r:np.load(f"{NW}detail_x_N_N_{r}_d{d}{'_d%d'%d if False else ''}.npz",allow_pickle=True) for r in ("hykg","rr1","old","v5")}; b=z["hykg"]; seg,day=b["seg"].astype(str),b["day0"].astype(int); assert all((q["day0"]==b["day0"]).all() for q in z.values())
    keep=np.array([s in GN and t>=S0 and (s,t) in RL and (s,t+d) in RL for s,t in zip(seg,day)]); past=np.full(len(seg),np.nan); past[keep]=np.hypot(*(b["x0"][keep]-look(GN,seg[keep],day[keep],-28)).T)
    f=np.array([str(FN.get(s,s)) for s in seg]); xe,x0=b["xe"],b["x0"]
    for lab,k in (("moving",keep&(past>=15)),("stuck",keep&(past<15))):
        E={r:es(q["cl"][k].astype(float),xe[k]) for r,q in z.items()}; M={r:np.hypot(*(gm(q["cl"][k].astype(float))-xe[k]).T) for r,q in z.items()}; sp=np.hypot(*(x0[k]-xe[k]).T); E["stay"]=M["stay"]=sp
        uf,i=np.unique(f[k],return_inverse=True); J=np.random.default_rng(0).integers(0,len(uf),(2000,len(uf))); ix=[np.flatnonzero(i==q) for q in range(len(uf))]
        md=lambda r,q:np.percentile([np.median(M[r][j])-np.median(M[q][j]) for j in (np.concatenate([ix[a] for a in jj]) for jj in J)],[2.5,97.5]).round(1).tolist()
        cv=[]
        for q in ("hykg","rr1","v5"):
            c=z[q]["cl"][k].astype(float); m=c.mean(1); V=np.array([np.cov(a.T)+np.eye(2)*1e-3 for a in c]); I=np.linalg.inv(V); dp=np.einsum("nki,nij,nkj->nk",c-m[:,None],I,c-m[:,None]); dt=np.einsum("ni,nij,nj->n",xe[k]-m,I,xe[k]-m); cv.append(f"{q} {(dt<=np.percentile(dp,90,axis=1)).mean():.0%}")
        print(f"{d}d {lab}: n={k.sum()} bergs={len(set(seg[k]))} families={len(uf)} | median miss km "+" ".join(f"{r} {np.median(M[r]):.1f}" for r in ("stay","old","hykg","rr1","v5"))+f" | v5 vs rr1 energy {show(cib(E['v5'],E['rr1'],f[k]))} v5 vs old {show(cib(E['v5'],E['old'],f[k]))} v5-stay median {md('v5','stay')}"+f" | hykg-stay median {md('hykg','stay')} | energy hykg vs stay {show(cib(E['hykg'],E['stay'],f[k]))} hykg vs old {show(cib(E['hykg'],E['old'],f[k]))} rr1 vs hykg {show(cib(E['rr1'],E['hykg'],f[k]))} | 90% area holds "+", ".join(cv))
