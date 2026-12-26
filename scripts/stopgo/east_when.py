"""When does v14 fall behind along the East Antarctic slope? Rule in PREREG.md, 2026-12-23."""
import numpy as np, os
from coastal import R,FAM,past,G,grid_at,rot
from weak_sectors import sector
H=[2,5,10,20,30]; import pandas as pd
d=pd.read_parquet(R+"fixes.parquet"); I=pd.MultiIndex.from_arrays([d.seg,d.day]); XY=d[["x","y"]].values
def at(s,t): j=I.get_indexer(pd.MultiIndex.from_arrays([s,t])); return np.where((j>=0)[:,None],XY[j],np.nan)
P=[]
for l,w,n in (("2000-09","A","edt"),("2010-13","B","ed"),("2014-17","A","ed"),("2018-26","F","ed")):
    Z={h:np.load(p,allow_pickle=True) for h in H for p in [f"{R}stopgo/detail_x_{w}_{w}_m_{n}_h{h}.npz"] if os.path.exists(p)}; z=np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{n}.npz",allow_pickle=True); Z.setdefault(30,z); s,t0,x=z["seg"],z["day0"].astype(int),z["x0"].astype(float)
    J_={h:pd.MultiIndex.from_arrays([Z[h]["seg"],Z[h]["day0"].astype(int)]).get_indexer(pd.MultiIndex.from_arrays([s,t0])) for h in H}; inall=np.all([J_[h]>=0 for h in H],0)
    g=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); L=np.hypot(*g.T); e=g/np.maximum(L,1e-9)[:,None]; h0=grid_at(np,G,"hs",x); real=np.stack([at(s,t0+h) for h in H]); k=(sector(x)==1)&(h0<2000)&(h0>50)&(L>0)&(np.hypot(*past(s,t0,x).T)>=15)&np.isfinite(real).all((0,2))&inall
    C=np.stack([Z[h]["cl"][J_[h][k]].astype(float) for h in H]); f=np.array([str(FAM.get(q,q)) for q in s])[k]
    ra=np.stack([rot(real[i][k]-x[k],e[k])[:,1] for i in range(5)],1); ma=np.stack([rot(C[i].mean(1)-x[k],e[k])[:,1] for i in range(5)],1)
    ld=lambda X:np.log(np.clip(grid_at(np,G,"hs",X.reshape(-1,2)).reshape(X.shape[:-1]),20,None))
    rd=np.stack([(ld(real[i][k])-np.log(h0[k]))**2 for i in range(5)],1); md=np.stack([((ld(C[i])-np.log(h0[k])[:,None])**2).mean(1) for i in range(5)],1); P.append((l,ra,ma,rd,md,np.array([q for q in f])))
def out(l,ra,ma,rd,md,f):
    dt=np.diff([0]+H); gp=np.diff(np.c_[np.zeros(len(ra)),ra-ma],axis=1)/dt; rv=np.diff(np.c_[np.zeros(len(ra)),ra],axis=1)/dt; mv=rv-gp; u,i=np.unique(f,return_inverse=True); J=np.random.default_rng(1).integers(0,len(u),(4000,len(u))); N=np.bincount(i); bs=lambda v:np.bincount(i,v)[J].sum(1)/N[J].sum(1); ci=lambda b:"[%+.2f, %+.2f]"%tuple(np.percentile(b,[2.5,97.5]))
    print(f"\n{l} (n={len(ra)}, {len(u)} fam)"); a=0
    for q,h in enumerate(H): print(f"  days {a}-{h}: along slope real {rv[:,q].mean():.2f}, v14 {mv[:,q].mean():.2f}, gap {gp[:,q].mean():+.2f} {ci(bs(gp[:,q]))} km/day | depth change by day {h}: real {np.sqrt(rd[:,q].mean()):.2f}, v14 {np.sqrt(md[:,q].mean()):.2f}, squared diff {ci(bs(md[:,q]-rd[:,q]))}",flush=True); a=h
    r=bs(gp[:,1])/bs(gp[:,4]); print(f"  gap days 2-5 / days 20-30: {gp[:,1].mean()/gp[:,4].mean():.2f} {ci(r)}")
for p in P: out(*p)
out("ALL SINCE 2000",*[np.concatenate([p[i] for p in P]) for i in range(1,6)])
