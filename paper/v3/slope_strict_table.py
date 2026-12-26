"""All conditions of Table S22 with the strict slope definition (slope_strict.py). 99.5% intervals up to 2020 (ten conditions), 95% later."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")

from scipy.stats import rankdata
gy_,gx_=np.gradient(h,10.); at=lambda A,q:mc(A,[(q[...,1]+5000)/10,(q[...,0]+5000)/10],order=1,mode="nearest")
f=pd.read_parquet(OUT+"tracks.parquet").drop_duplicates(["berg","day"]).set_index(["berg","day"])[["x","y"]]; A=pd.read_parquet(R+"paper/v3/out/leave_ice_strict.parquet"); p=A[["x","y"]].values.astype(float); u=np.stack([at(gx_,p),at(gy_,p)],-1); u/=np.maximum(np.hypot(*u.T),1e-9)[:,None]; V=(p-f.reindex(pd.MultiIndex.from_arrays([A.berg,A.day-30])).values.astype(float))/30; A["total speed before"]=np.hypot(*V.T); A["speed offshore before"]=(V*u).sum(1); cut=(pd.Timestamp("2020-11-26")-T0).days
def num(y,v): a=y.sum(); b=len(y)-a; return (rankdata(v)[y].sum()-a*(a+1)/2,a*b) if a and b else (0.,0.)
def auc(y,v,s): q=np.array([num(y[s==k],v[s==k]) for k in np.unique(s)]).sum(0); return q[0]/q[1] if q[1] else np.nan
for lab,m,lv in (("to 2020",A.day<cut,.25),("new",A.day>=cut,2.5)):
    d=A[m]; print(lab,"starts",len(d),"departures",int(d.dep.sum()),"families",d.fam.nunique(),dates([d.day.min(),d.day.max()]))
    for c in ("real","ice_along","steepness","bend_towards_coast","speed_along_before","speed offshore before","total speed before","length","ice_cover","winter"):
        v=d[c].values.astype(float); k=np.isfinite(v); y,w,fa,se=d.dep.values.astype(bool)[k],v[k],d.fam.values[k],np.floor(d.lon.values[k]/30); o=np.zeros(len(y)); U=np.unique(fa); g=[np.flatnonzero(fa==q) for q in U]; B_=[]
        for _ in range(3000): j=np.concatenate([g[q] for q in rg.integers(0,len(U),len(U))]); B_.append((auc(y[j],w[j],o[j]),auc(y[j],w[j],se[j])))
        x=np.nanpercentile(B_,[lv,100-lv],axis=0); print(f"  {c:24s} n {len(y)} {auc(y,w,o):.2f} ({x[0,0]:.2f}, {x[1,0]:.2f}) | within sectors {auc(y,w,se):.2f} ({x[0,1]:.2f}, {x[1,1]:.2f})")
q=A[np.isfinite(A.real)]; s=np.floor(q.lon/30)*30; print(q.groupby(s).dep.agg(["sum","count"]).T.to_string())
