"""Does velocity memory by depth show one drag, or a fast drag plus a slow push? Rule in PREREG.md (slowpush)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from scipy.optimize import least_squares
from missmap import fxa,past_move
from bathy import grid_at
Bz=np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}
yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(fxa.day,"D")).dt.year.values; seg=fxa.seg.astype(str).values; day=fxa.day.values.astype(float); X=fxa[["x","y"]].values.astype(float); fa=fxa.family.astype(str).values
i=np.flatnonzero((seg[1:]==seg[:-1])&(day[1:]-day[:-1]==1)&(yr[1:]<=2013)&~fxa.grounded.values[1:].astype(bool)); mv=past_move(seg[i],day[i],X[i]); i=i[mv>=15]; u=X[i+1]-X[i]; p=X[i]; f=np.unique(fa[i],return_inverse=True)[1]; h=grid_at(np,G,"hs",p)
print("daily steps",len(i),"families",f.max()+1,flush=True)
cell=np.floor(p/100).astype(int); K={}                       # 100 km cells, sums per family; mean over the 3x3 block without the own family
for a,b,ff,uu in zip(cell[:,0],cell[:,1],f,u):
    s=K.setdefault((a,b),{}).setdefault(ff,np.zeros(3)); s+= (uu[0],uu[1],1)
tot={k:sum(v.values()) for k,v in K.items()}; memo={}
def mean(a,b,ff):
    if (a,b,ff) not in memo:
        s=np.zeros(3)
        for da in (-1,0,1):
            for db in (-1,0,1):
                k=(a+da,b+db)
                if k in tot: s+=tot[k]-K[k].get(ff,0)
        memo[a,b,ff]=s[:2]/s[2] if s[2]>=60 else np.full(2,np.nan)
    return memo[a,b,ff]
m=np.array([mean(a,b,ff) for a,b,ff in zip(cell[:,0],cell[:,1],f)]); r=u-m; cap=np.hypot(*r.T)<60; ok=np.isfinite(r).all(1)&cap; print("with a local mean",ok.mean().round(2))
L=np.arange(2,41); S=np.unique(seg[i],return_inverse=True)[1]; key={(s,d):n for n,(s,d) in enumerate(zip(S,day[i])) if ok[n]}
B=[("<1000 m",0,1000),("1000-3000 m",1000,3000),(">3000 m",3000,9999)]; nf=f.max()+1; num=np.zeros((3,nf,len(L))); den=np.zeros((3,nf,len(L)))
for n in np.flatnonzero(ok):
    b=0 if h[n]<1000 else 1 if h[n]<3000 else 2
    for j,l in enumerate(L):
        q=key.get((S[n],day[i][n]+l))
        if q is not None: num[b,f[n],j]+=r[n]@r[q]/2; den[b,f[n],j]+=1
def fit2(c):
    best=None
    for g0,s0 in ((.5,.05),(1.,.1),(.3,.03)):
        o=least_squares(lambda q:q[0]*np.exp(-q[1]*L)+q[2]*np.exp(-q[3]*L)-c,[c[0],g0,max(c[10],1e-3),s0],bounds=([0,.12,0,.002],[np.inf,3,np.inf,.12]))
        if best is None or o.cost<best.cost: best=o
    a,g,b,s=best.x; o1=least_squares(lambda q:q[0]*np.exp(-q[1]*L)-c,[c[0],.2],bounds=([0,.001],[np.inf,3])); return np.array([o1.x[1],g,b/(a+b+1e-9),1/s,2*o1.cost,2*best.cost,b])
rng=np.random.default_rng(0); est=[];bo=[]
for b in range(3): est.append(fit2(num[b].sum(0)/den[b].sum(0)))
for _ in range(300):
    J=rng.integers(0,nf,nf)
    try: bo.append([fit2(num[b][J].sum(0)/np.maximum(den[b][J].sum(0),1)) for b in range(3)])
    except Exception: pass
bo=np.array(bo); ci=lambda z:"[%.2f, %.2f]"%tuple(np.percentile(z,[2.5,97.5]))
for b,(nm,_,_) in enumerate(B):
    c=num[b].sum(0)/den[b].sum(0); print(nm,"families",int((den[b][:,0]>0).sum()),"pairs",int(den[b][:,0].sum()),"| autocov (km/day)^2 lag 2,5,10,20,40:",c[[0,3,8,18,38]].round(1)); e=est[b]
    print(f"   one decay {e[0]:.2f}/day {ci(bo[:,b,0])} | fast {e[1]:.2f}/day {ci(bo[:,b,1])} | slow share {e[2]:.2f} {ci(bo[:,b,2])}, slow size {e[6]:.1f} {ci(bo[:,b,6])}, lasting {e[3]:.0f} days {ci(bo[:,b,3])} | misfit one {e[4]:.2f} two {e[5]:.2f}")
d=bo[:,2]-bo[:,0]; e=est[2]-est[0]; print(f"deep minus shallow: one decay {e[0]:+.2f} {ci(d[:,0])} | fast rate {e[1]:+.2f} {ci(d[:,1])} | slow share {e[2]:+.2f} {ci(d[:,2])}")
