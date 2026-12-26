"""Icebergs that leave the slope for the open sea or for the shelf, against ice motion across the slope. Rule in stopgo/PREREG.md."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")


from scipy.stats import rankdata
A=pd.read_parquet(R+"paper/v3/out/leave_ice_strict.parquet"); f=pd.read_parquet(OUT+"tracks.parquet").drop_duplicates(["berg","day"]).set_index(["berg","day"])[["x","y"]]; p=A[["x","y"]].values.astype(float); e=np.full((len(A),2),np.nan)
for o_ in (0,-1,1): q=f.reindex(pd.MultiIndex.from_arrays([A.berg,A.day+30+o_])).values.astype(float); m=np.isnan(e[:,0]); e[m]=q[m]
ok=np.isfinite(e[:,0]); print("starts",len(A),"no end",int((~ok).sum())); e0=np.where(ok[:,None],e,p); mv=pos(e0)-pos(p); A["move"]=mv; A["shelf"]=ok&(mv<=-50)&(dp(e0)<1000); A["shelf25"]=ok&(mv<=-25)&(dp(e0)<1000); A.to_parquet(R+"paper/v3/out/leave_ice_both.parquet")
cut=(pd.Timestamp("2020-11-26")-T0).days; W=[c for c in A.columns if re.match(r"w-?\d+$",c)]
def auc(y,v): k=np.isfinite(v); y,v=y[k],v[k]; a=y.sum(); b=len(y)-a; return (rankdata(v)[y].sum()-a*(a+1)/2)/(a*b) if a and b else np.nan
for c,s in (("shelf",-1),("shelf25",-1),("dep",1)):
    for lab,k in (("to 2020",A.day<cut),("new",A.day>=cut),("all",A.day>0)):
        d=A[k&np.isfinite(A.real)]; y=d[c].values.astype(bool); fa=d.fam.values; U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]
        F=lambda i:(auc(y[i],s*d.real.values[i]),np.nanmean([auc(y[i],s*d[w].values[i]) for w in W])); t=F(np.arange(len(d))); B=np.array([F(np.concatenate([g[j] for j in rg.integers(0,len(U),len(U))])) for _ in range(1500)]); D=B[:,0]-B[:,1]
        print(f"{c:8s} {lab:8s} starts {len(d)} cases {int(y.sum())} families {len(np.unique(fa[y]))} | AUC {t[0]:.2f} [{np.nanpercentile(B[:,0],2.5):.2f}, {np.nanpercentile(B[:,0],97.5):.2f}] other years {t[1]:.2f} | difference {t[0]-t[1]:+.2f} [{np.nanpercentile(D,2.5):+.2f}, {np.nanpercentile(D,97.5):+.2f}]")
E_=[-99,-3,-2,-1,0,1,2,3,4,99]; d=A[np.isfinite(A.real)]
for c in ("shelf","shelf25","dep"): print(c,[(a,b,int(d[c][(d.real>=a)&(d.real<b)].sum()),int(((d.real>=a)&(d.real<b)).sum()),round(100*d[c][(d.real>=a)&(d.real<b)].mean(),1)) for a,b in zip(E_[:-1],E_[1:])])
q=d[d["shelf"]]; print("where",q.groupby(np.floor(q.lon/30)*30).agg(n=("fam","size"),fam=("fam","nunique")).T.to_string()); print("families",q.fam.value_counts().head(8).to_dict())
