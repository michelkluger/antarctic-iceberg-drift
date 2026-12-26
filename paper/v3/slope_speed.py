"""Does the iceberg's own speed before the start tell whether it leaves the slope? Rule in stopgo/PREREG.md."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")

from scipy.stats import rankdata
gy_,gx_=np.gradient(h,10.); at=lambda A,q:mc(A,[(q[...,1]+5000)/10,(q[...,0]+5000)/10],order=1,mode="nearest")
f=pd.read_parquet(OUT+"tracks.parquet").drop_duplicates(["berg","day"]).set_index(["berg","day"])[["x","y"]]
def num(y,v): a=y.sum(); b=len(y)-a; return (rankdata(v)[y].sum()-a*(a+1)/2,a*b) if a and b else (0.,0.)
def auc(y,v,s): q=np.array([num(y[s==k],v[s==k]) for k in np.unique(s)]).sum(0); return q[0]/q[1] if q[1] else np.nan
for lab,fl in (("1992-2020","slope_trigger.parquet"),("2020-2026","slope_trigger_new.parquet")):
    d=pd.read_parquet(R+"paper/v3/out/"+fl); p=d[["x","y"]].values.astype(float); u=np.stack([at(gx_,p),at(gy_,p)],-1); u/=np.maximum(np.hypot(*u.T),1e-9)[:,None]; V={}
    for l in (10,30): b=f.reindex(pd.MultiIndex.from_arrays([d.berg,d.day-l])).values.astype(float); V[l]=(p-b)/l
    for nm,v in (("total speed, 30 d before",np.hypot(*V[30].T)),("speed offshore, 30 d before",(V[30]*u).sum(1)),("speed offshore, 10 d before",(V[10]*u).sum(1))):
        k=np.isfinite(v); y,w,fa,se=d.dep.values.astype(bool)[k],v[k],d.fam.values[k],np.floor(d.lon.values[k]/30); o=np.zeros(len(y)); U=np.unique(fa); g=[np.flatnonzero(fa==q) for q in U]; B_=[]
        for _ in range(2000): j=np.concatenate([g[q] for q in rg.integers(0,len(U),len(U))]); B_.append((auc(y[j],w[j],o[j]),auc(y[j],w[j],se[j])))
        c=np.nanpercentile(B_,[.85,99.15],axis=0); print(f"{lab} {nm:28s} n {len(y)} left {y.sum()} | AUC {auc(y,w,o):.2f} [{c[0,0]:.2f}, {c[1,0]:.2f}] | within sectors {auc(y,w,se):.2f} [{c[0,1]:.2f}, {c[1,1]:.2f}] | median left {np.median(w[y]):.2f} stayed {np.median(w[~y]):.2f} km/day")
