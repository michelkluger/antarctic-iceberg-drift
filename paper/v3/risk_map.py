"""Chance of getting stuck within a month from water depth (counts to 2019), tested on 2020-2026. Rule in PREREG."""
import json,sys,numpy as np,pandas as pd
src=open("C:/Users/miche/iceberg-drift/paper/v3/month_fate.py",encoding="utf-8").read().split("\nfam=")[0]; exec(src)
from scipy.stats import rankdata
hs=grid_at(np,G,"hs",f[["x","y"]].values); fam=f.seg.astype(str).str.split("/").str[0].str.lower().str.replace(r"[a-z]+$","",regex=True).values
E=[200,400,600,1000,2000]; old=np.isfinite(fate)&~on&(yr<=2019); new=np.isfinite(fate)&~on&(yr>=2020)
P=np.array([fate[old&(b==q)].mean() for q in range(6)]); MD=np.array([np.median(hs[old&(b==q)]) for q in range(6)]); risk=lambda h: np.interp(np.sqrt(np.maximum(h,0)),np.sqrt(MD),P)
print("chance to 2019",(100*P).round(1).tolist(),"at median depth",MD.round().tolist()); print("chance 2020-26",[(round(100*fate[new&(b==q)].mean(),1),int((new&(b==q)).sum()),len(set(fam[new&(b==q)]))) for q in range(6)])
def auc(p,y): r=rankdata(p); n1=y.sum(); n0=len(y)-n1; return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
p,y,fm=risk(hs[new]),fate[new],fam[new]; A=auc(p,y); u,fi=np.unique(fm,return_inverse=True); I=[np.flatnonzero(fi==k) for k in range(len(u))]; g=np.random.default_rng(0); bt=[auc(p[q],y[q]) for q in (np.concatenate([I[k] for k in g.integers(0,len(u),len(u))]) for _ in range(500))]
print("AUC",round(A,3),np.percentile(bt,[2.5,97.5]).round(3),"days",len(y),"families",len(u),"expected share",round(p.mean(),3),"observed",round(y.mean(),3))
xy=f[["x","y"]].values[new]; c=[]
for d in range(30,360,30):
    t_=np.deg2rad(d); r_=xy@np.array([[np.cos(t_),-np.sin(t_)],[np.sin(t_),np.cos(t_)]]).T; hh=grid_at(np,G,"hs",r_); k=hh>0; c.append(round(auc(risk(hh[k]),y[k]),3))
print("controls",c); ok_=A>=.6 and np.percentile(bt,2.5)>.5 and A>max(c); print("PASS" if ok_ else "FAIL")
k=np.flatnonzero(on&(t==beg)&(yr>=2020)); prev=np.r_[False,(f.seg.values[1:]==f.seg.values[:-1])&~on[:-1]]; k=k[prev[k]]; z=pd.DataFrame(dict(seg=f.seg.astype(str).values[k],x=f.x.values[k],y=f.y.values[k],h=hs[k],day=t[k])); e=pd.DataFrame(dict(seg=f.seg.astype(str).values[on],beg=beg[on],day=t[on])).groupby(["seg","beg"]).day.max(); z["dur"]=[e[(s,d)]-d+1 for s,d in zip(z.seg,z.day)]; z["risk"]=risk(z.h); print("stops 2020-26",len(z),z.dur.describe().round().to_dict()); print("share of stops in water with chance >25%",(z.risk>.25).mean().round(2),"drifting days there",(p>.25).mean().round(2))
z.to_parquet("C:/Users/miche/iceberg-drift/paper/v3/out/risk_stops.parquet"); json.dump(dict(MD=MD.tolist(),P=P.tolist()),open("C:/Users/miche/iceberg-drift/paper/v3/out/risk.json","w")); q=z.assign(cx=(z.x//300)*300,cy=(z.y//300)*300).groupby(["cx","cy"]).agg(n=("dur","size"),b=("seg","nunique")).sort_values("b",ascending=False).head(8); print(q)
