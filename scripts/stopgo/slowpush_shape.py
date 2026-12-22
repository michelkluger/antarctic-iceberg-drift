"""Exploratory follow-up of slowpush.py: day-by-day shape of the velocity memory by depth, with turning (cross) part, and what SFI's daily-step drag estimate sees."""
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

S=np.unique(seg[i],return_inverse=True)[1]; B=[("<1000 m",0,1000),("1000-3000 m",1000,3000),(">3000 m",3000,9999)]; nf=f.max()+1; T=np.full((S.max()+1,int(day[i].max()-day[i].min())+60),-1,np.int32); d0=int(day[i].min()); T[S,(day[i]-d0).astype(int)]=np.arange(len(i))
LG=[0,1,2,3,4,5,6,7,8,10,12,15,20,30]; rng=np.random.default_rng(0); J=rng.integers(0,nf,(1000,nf)); ses=((pd.Timestamp("1976-01-01")+pd.to_timedelta(day[i],"D")).month.values%12)//3
def table(sel,nm):
    C=[];X_=[];BO=[]
    for l in LG:
        n=np.flatnonzero(ok&sel); q=T[S[n],(day[i][n]-d0).astype(int)+l]; g=(q>=0)&ok[np.maximum(q,0)]; n,q=n[g],q[g]
        a=np.bincount(f[n],(r[n]*r[q]).sum(1)/2,nf); c=np.bincount(f[n],minlength=nf).astype(float); x=np.bincount(f[n],(r[n,0]*r[q,1]-r[n,1]*r[q,0])/2,nf); C.append(a.sum()/c.sum()); X_.append(x.sum()/c.sum()); BO.append(a[J].sum(1)/np.maximum(c[J].sum(1),1))
    C=np.array(C); BO=np.array(BO); print(f"{nm} steps {(ok&sel).sum()} families {len(np.unique(f[ok&sel]))}"); print("  lag  ",LG); print("  cov  ",C.round(1)); print("  /lag2",(C/C[2]).round(2)); print("  turn ",np.array(X_).round(1))
    for a,b in ((2,3),(3,5),(5,8)): 
        ja,jb=LG.index(a),LG.index(b); v=np.log(BO[ja]/np.maximum(BO[jb],1e-6))/(b-a); print(f"  decay rate between lag {a} and {b}: {np.log(C[ja]/max(C[jb],1e-6))/(b-a):.2f}/day [{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}]")
for nm,a,b in B: table((h>=a)&(h<b),nm)
big=pd.Series((r[ok&(h>=3000)]**2).sum(1)).groupby(f[ok&(h>=3000)]).sum().sort_values(ascending=False); print("deep: share of the variance in the top 3 families",(big[:3].sum()/big.sum()).round(2))
north=X[i][:,0]**2+X[i][:,1]**2>3000**2; table((h>=3000)&north,">3000 m, far from the pole (>3000 km)"); table((h>=3000)&~north,">3000 m, nearer")
