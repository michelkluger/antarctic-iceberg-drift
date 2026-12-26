"""Loader of steady_side.py: free 10-day forecasts and their departures."""
import sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from why_stops import spells,R
from coastal import FAM,past,G,grid_at
def load(p,src,fam=None):
    z=dict(np.load(p,allow_pickle=True)); d=pd.read_parquet(src).sort_values(["seg","day"]).reset_index(drop=True); on,beg=spells(d); sg=d.seg.to_numpy(object); t=d.day.values; k=np.flatnonzero(on)
    du=np.zeros(len(d)); du[k]=pd.Series(t[k]).groupby([sg[k],beg[k]]).transform("max").values-beg[k]+1; lg=on&(du>=10); lo=pd.Series(np.arange(len(d))).groupby(sg).agg(["min","max"]); ok=np.zeros(len(z["seg"]),bool)
    X=d[["x","y"]].values; pv=np.full((len(ok),2),np.nan)
    for i,(s,d0) in enumerate(zip(z["seg"],z["day0"].astype(int))):
        a,b=lo.loc[s]; q=slice(a,b+1); tt=t[q]; w=(tt>=d0-(30 if fam is None else 10))&(tt<=d0+10); ok[i]=not lg[q][w].any() and tt[0]<=d0-(30 if fam is None else 5)
    if fam is None: ok&=np.hypot(*past(z["seg"],z["day0"],z["x0"]).T)>=15
    r=z["xe"].astype(float)-z["cl"].astype(float).mean(1); ok&=np.isfinite(r).all(1)
    f=np.array([str(FAM.get(s,s)) if fam is None else s for s in z["seg"]]); return pd.DataFrame(dict(seg=z["seg"],day=z["day0"].astype(int),x=z["x0"][:,0],y=z["x0"][:,1],rx=r[:,0],ry=r[:,1],fam=f))[ok].reset_index(drop=True)
