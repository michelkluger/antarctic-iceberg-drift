"""Unblind radar_labels.json against raw/radar_chips/key.json."""
import json, numpy as np, pandas as pd
R="C:/Users/miche/iceberg-drift/"; L=json.load(open(R+"scripts/stopgo/radar_labels.json"))["labels"]; K=pd.DataFrame(json.load(open(R+"raw/radar_chips/key.json"))); K["lab"]=[L[str(n)] for n in K.n]; K["summer"]=K.month.isin([10,11,12,1,2,3]); K["gone"]=K.lab.isin(["G","M"]); K["clear"]=K.lab.isin(["G","M","S"])
print(pd.crosstab(K.leave.map({True:"leaver",False:"stayer"}),K.lab))
def ci(q,n=4000):
    u,i=np.unique(q.fam,return_inverse=True); a,b=np.bincount(i,q.gone),np.bincount(i); J=np.random.default_rng(0).integers(0,len(u),(n,len(u))); r=a[J].sum(1)/b[J].sum(1); return f"{q.gone.mean():.0%} [{np.percentile(r,2.5):.0%},{np.percentile(r,97.5):.0%}] {int(q.gone.sum())}/{len(q)}, families {len(u)}"
c=K[K.clear]; print("stayers STILL THERE",f"{(~c[~c.leave].gone).mean():.0%} of {(~c.leave).sum()}"); lv=c[c.leave]; print("leavers GONE",ci(lv),"| strict G only",f"{(lv.lab=='G').mean():.0%}"); print("  no berg at the listed place before:",(K[K.leave].lab=="N").sum(),"of",K.leave.sum(),"leavers,",(K[~K.leave].lab=="N").sum(),"of",(~K.leave).sum(),"stayers")
for s in (True,False): print("  ","Oct-Mar" if s else "Apr-Sep",ci(lv[lv.summer==s]))
for y0,y1 in ((2014,2017),(2018,2026)): q=lv[(lv.year>=y0)&(lv.year<=y1)]; print("  ",y0,y1,ci(q))
D=lambda t:str((pd.Timestamp("1976-01-01")+pd.Timedelta(days=int(t))).date()); K["left"]=K.t0.map(D); K["img0"]=K.tb.map(D); K["img1"]=K.ta.map(D)
print(K[K.leave].sort_values(["lab","left"])[["n","name","lab","left","img0","img1","since"]].to_string(index=False)); print(K[(~K.leave)&K.lab.isin(["G","M","N"])][["n","name","lab","left","img0","img1"]].to_string(index=False))
r=(K[K.leave&K.clear&K.gone]).copy(); print("real releases by month",r.month.value_counts().sort_index().to_dict(),"| not real",K[K.leave&(K.lab=="S")].month.value_counts().sort_index().to_dict())
