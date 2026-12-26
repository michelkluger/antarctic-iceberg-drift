"""Which tracks are the same recorded positions under two names? Same day, under 1 km apart, for at least 20 days. Exploratory data check, 2026-12-23."""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from coastal import R,FAM
d=pd.read_parquet(R+"fixes.parquet").sort_values(["day","seg"]).reset_index(drop=True); print(len(d),"daily positions,",d.seg.nunique(),"tracks; columns",list(d.columns))
X=d[["x","y"]].values; day=d.day.values.astype(float); T=cKDTree(np.c_[X,day*1e4]); p=T.query_pairs(1.,output_type="ndarray"); s=d.seg.astype(str).values; k=s[p[:,0]]!=s[p[:,1]]; p=p[k]
dist=np.hypot(*(X[p[:,0]]-X[p[:,1]]).T); step=d.groupby("seg")[["x","y"]].diff(); mv=np.hypot(step.x,step.y).reindex(d.index).values
q=pd.DataFrame(dict(a=np.minimum(s[p[:,0]],s[p[:,1]]),b=np.maximum(s[p[:,0]],s[p[:,1]]),dist=dist,day=day[p[:,0]],i=p[:,0],j=p[:,1],mv=mv[p[:,0]]))
g=q.groupby(["a","b"]).agg(days=("day","nunique"),same=("dist",lambda v:(v<.05).mean()),dist=("dist","median"),d0=("day","min"),d1=("day","max"),km=("mv","sum")).reset_index(); n=d.groupby(d.seg.astype(str)).size(); g["len_a"],g["len_b"]=g.a.map(n),g.b.map(n); g["fam_a"],g["fam_b"]=g.a.map(FAM),g.b.map(FAM)
for c in ("d0","d1"): g[c]=(pd.Timestamp("1976-01-01")+pd.to_timedelta(g[c],"D")).dt.date
g=g[g.days>=20].sort_values("days",ascending=False); print(len(g),"track pairs"); print(g.head(40).round(2).to_string())
idx=set(q.merge(g[["a","b"]],on=["a","b"])["j"]); print(f"positions that repeat another track: {len(idx)} = {len(idx)/len(d):.2%} of all")
yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(d.day,"D")).dt.year; dup=np.zeros(len(d),bool); dup[list(idx)]=True
for l,a,b in (("before 1992",1970,1991),("1992-99",1992,1999),("2000-09",2000,2009),("2010-13",2010,2013),("2014-17",2014,2017),("2018-26",2018,2026)): k=(yr>=a)&(yr<=b); print(f"  {l}: {dup[k].mean():.2%} of {k.sum()}")
if "sensor" in d: print(d[dup].sensor.value_counts().head(6).to_string())
