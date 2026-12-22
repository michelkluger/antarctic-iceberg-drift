"""Kick factor for the far offshore region from training-year velocities. Rule in PREREG.md (kick=). usage: kick_fit.py"""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from missmap import R
from scipy.optimize import least_squares
from missmap import fxa,past_move
from bathy import grid_at
Bz=np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}

yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(fxa.day,"D")).dt.year.values; seg=fxa.seg.astype(str).values; day=fxa.day.values.astype(float); X=fxa[["x","y"]].values.astype(float); fa=fxa.family.astype(str).values
far=lambda p:(grid_at(np,G,"hs",p)>=3000)&(np.hypot(*p.T)>3000)
def K(y0,y1):
    i=np.flatnonzero((seg[1:]==seg[:-1])&(day[1:]-day[:-1]==1)&(yr[1:]>=y0)&(yr[1:]<=y1)&~fxa.grounded.values[1:].astype(bool)); i=i[past_move(seg[i],day[i],X[i])>=15]; u=X[i+1]-X[i]; p=X[i]; f=np.unique(fa[i],return_inverse=True)[1]
    c=np.unique(np.floor(p/100).astype(int),axis=0,return_inverse=True); cc,ci=c[0],c[1].ravel(); S=np.zeros((len(cc),3)); np.add.at(S,ci,np.c_[u,np.ones(len(u))]); own={}
    for a,b,uu in zip(ci,f,u): own[a,b]=own.get((a,b),0)+np.r_[uu,1]
    ix={tuple(q):k for k,q in enumerate(cc)}; nb=[[ix[(a+da,b+db)] for da in (-1,0,1) for db in (-1,0,1) if (a+da,b+db) in ix] for a,b in cc]; memo={}
    def mean(a,b):
        if (a,b) not in memo: s=sum(S[k]-own.get((k,b),0) for k in nb[a]); memo[a,b]=s[:2]/s[2] if s[2]>=60 else np.full(2,np.nan)
        return memo[a,b]
    r=u-np.array([mean(a,b) for a,b in zip(ci,f)]); ok=np.isfinite(r).all(1)&(np.hypot(*r.T)<60)&far(p); sid=np.unique(seg[i],return_inverse=True)[1]; pos={(s,d):n for n,(s,d) in enumerate(zip(sid,day[i])) if np.isfinite(r[n]).all() and np.hypot(*r[n])<60}
    t=0.
    for l in range(9):
        q=[(n,pos[sid[n],day[i][n]+l]) for n in np.flatnonzero(ok) if (sid[n],day[i][n]+l) in pos]; a,b=np.array(q).T; t+=(.5 if l==0 else 1)*(r[a]*r[b]).sum(1).mean()/2
    return t,ok.sum(),len(np.unique(f[ok]))
for w,(a,b) in dict(A=(1900,2013),B=(1900,2009),C=(2000,2017),F=(2000,2017)).items():
    k,n,nf=K(a,b); z=np.load(f"{R}stopgo/detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True); s=~z["gpast"].astype(bool)&far(z["x0"]); c=z["cl"][s].astype(float); v=((c-c.mean(1,keepdims=True))**2).sum(2).mean()
    print(f"{w} K {k:.0f} km2/day from {n} steps of {nf} families | cloud rms {v**.5:.0f} km | F = {112*k/v:.2f}",flush=True)
