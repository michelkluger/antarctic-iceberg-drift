"""East Antarctic shortfall along the slope without looking ahead: v14 with stops against all real outcomes. Rule in PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
from coastal import R,FAM,past,G,grid_at,rot
from weak_sectors import sector
def ci(v,f):
    u,i=np.unique(f,return_inverse=True); N,Z=np.bincount(i),np.bincount(i,v); J=np.random.default_rng(1).integers(0,len(u),(4000,len(u))); b=Z[J].sum(1)/N[J].sum(1); q=np.percentile(b,[2.5,97.5]); return f"{v.mean():+.1f} [{q[0]:+.1f}, {q[1]:+.1f}]{'*' if q[0]*q[1]>0 else ''}"
for l,w,n in (("1992-99","C","ff"),("2000-09","A","fft"),("2010-13","B","ff"),("2014-17","A","ff"),("2018-26","F","ff")):
    z=np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{n}.npz",allow_pickle=True); x=z["x0"].astype(float); f=np.array([str(FAM.get(s,s)) for s in z["seg"]]); g=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); L=np.hypot(*g.T); e=g/np.maximum(L,1e-9)[:,None]; pm=np.hypot(*past(z["seg"],z["day0"],x).T); c=z["cl"].astype(float)-x[:,None]; y=z["xe"].astype(float)-x; mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"].astype(float),"D")).month.values
    b=(grid_at(np,G,"hs",x)<2000)&(L>0)&np.isfinite(y).all(1)&np.isfinite(pm); sec=sector(x); a,m=rot(y,e)[:,1],rot(c.mean(1),e)[:,1]
    for t,k in (("East, past >15",(sec==1)&(pm>=15)),("East, past >60",(sec==1)&(pm>=60)),("East >15, Mar-Aug",(sec==1)&(pm>=15)&(mo>=3)&(mo<=8)),("East >15, Sep-Feb",(sec==1)&(pm>=15)&((mo<3)|(mo>8))),("Weddell, past >15",(sec==0)&(pm>=15))):
        k=k&b
        if len(set(f[k]))<5: print(f"{l}, {t}: too few"); continue
        print(f"{l}, {t} (n={k.sum()}, {len(set(f[k]))} fam): along slope {ci((a-m)[k],f[k])} km per 10 d; real {a[k].mean():.0f}, v14 {m[k].mean():.0f}; under 5 km real {np.mean(np.hypot(*y[k].T)<5):.0%}, v14 {np.mean(np.hypot(c[k][...,0],c[k][...,1])<5):.0%}",flush=True)
