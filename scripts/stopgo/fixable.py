"""How much of the 30-day miss is shared by bergs near each other at the same time (a missing push, fixable in principle) and how much is each berg's own? Exploratory. Moving bergs, best model (hykg)."""
import numpy as np, pandas as pd
R="C:/Users/miche/iceberg-drift/out/forces/"; FAM=pd.read_parquet(R+"fixes.parquet",columns=["seg","family"]).groupby("seg").family.first()
def shared(ui,uj,s2): return (ui*uj).sum(1).mean()/s2
for w in "ABC":
    z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); x=z["x0"][k]; d=z["day0"][k].astype(float); s=z["seg"][k].astype(str); f=FAM.reindex(z["seg"][k]).fillna("?").to_numpy(object).astype(str)
    mu=z["cl"][k].astype(float).mean(1)-x; r=z["xe"][k]-x; u=r-mu; I,J=np.triu_indices(len(x),1); m=(abs(d[I]-d[J])<=7)&(s[I]!=s[J]); I,J=I[m],J[m]; D=np.hypot(*(x[I]-x[J]).T)
    print(f"## {w}: n={len(x)} rms miss {np.sqrt((u**2).sum(1).mean()):.0f} km, rms real move {np.sqrt((r**2).sum(1).mean()):.0f} km")
    for lo,hi in ((0,50),(50,100),(100,200),(200,400),(400,800),(1500,9999)):
        q=(D>=lo)&(D<hi); i,j=I[q],J[q]
        if len(i)<30: print(f"  {lo}-{hi} km: {len(i)} pairs, too few"); continue
        def st(p): a,b=i[p],j[p]; s2=((u[a]**2).sum(1).mean()+(u[b]**2).sum(1).mean())/2; return np.array([shared(u[a],u[b],s2),np.sqrt(s2),np.sqrt(((r[a]-r[b])**2).sum(1).mean()/2),np.sqrt(((u[a]-u[b])**2).sum(1).mean()/2)])
        blk=np.array([f"{int(v//60)}" for v in d[i]]); ub=np.unique(blk); ix={b:np.flatnonzero(blk==b) for b in ub}; g=np.random.default_rng(0); B=np.array([st(np.concatenate([ix[b] for b in g.choice(ub,len(ub))])) for _ in range(500)]); L,H=np.percentile(B,[2.5,97.5],0); v=st(np.arange(len(i)))
        print(f"  {lo}-{hi} km: {len(i)} pairs, {len(ub)} two-month blocks | shared part of the squared miss {v[0]:.2f} [{L[0]:.2f},{H[0]:.2f}] | rms miss {v[1]:.0f} km, left if the shared part were known {v[3]:.0f} km [{L[3]:.0f},{H[3]:.0f}]")
print("== same place (within 150 km), different bergs, by time apart: does the miss repeat (map error) or fade (weather, currents)?")
UU=[]
for w in "ABC":
    z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); x=z["x0"][k]; UU.append((x,z["day0"][k].astype(float),z["seg"][k].astype(str),z["xe"][k]-z["cl"][k].astype(float).mean(1),w))
for lo,hi in ((0,7),(7,30),(30,60),(60,120),(120,240),(330,400),(400,1500)):
    out=[]
    for sets in (UU[:1],UU[1:2],UU[2:],UU):
        P=[];Q=[];Z=[];C=[]
        for x,d,s,u,w in sets:
            I,J=np.triu_indices(len(x),1); t=abs(d[I]-d[J]); q=(t>=lo)&(t<=hi if lo==0 else t<hi)&(s[I]!=s[J])&(np.hypot(*(x[I]-x[J]).T)<150); I,J=I[q],J[q]
            P.append((u[I]*u[J]).sum(1)); Q.append(((u[I]**2).sum(1)+(u[J]**2).sum(1))/2); C+=[f"{w}{int(a//500)}_{int(b//500)}" for a,b in x[I]]
        P,Q,C=np.concatenate(P),np.concatenate(Q),np.array(C)
        if len(P)<30: out.append("few"); continue
        ub=np.unique(C); ix={b:np.flatnonzero(C==b) for b in ub}; g=np.random.default_rng(0); B=[(lambda p:P[p].sum()/Q[p].sum())(np.concatenate([ix[b] for b in g.choice(ub,len(ub))])) for _ in range(500)]
        out.append(f"{P.sum()/Q.sum():+.2f} [{np.percentile(B,2.5):+.2f},{np.percentile(B,97.5):+.2f}] n={len(P)}")
    print(f"  {lo}-{hi} days: A {out[0]} | B {out[1]} | C {out[2]} | all {out[3]}")
