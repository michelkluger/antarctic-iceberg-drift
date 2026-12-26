"""What happens within a month, counted directly (tracks to 2019): a drifting iceberg gets stuck / a stuck iceberg gets free, by water depth at the start day.
Stuck = the stop definition of stop_counts.py. Starts with an unknown outcome (track ends first) are left out. 95% range: resampling iceberg families."""
import json,sys,numpy as np,pandas as pd
sys.path[:0]=["C:/Users/miche/iceberg-drift/scripts","C:/Users/miche/iceberg-drift/scripts/stopgo"]
from bathy import grid_at
from why_stops import spells
R="C:/Users/miche/iceberg-drift/"; f=pd.read_parquet(R+"out/forces/fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); G={k:v.astype(float) for k,v in np.load(R+"raw/bathy/depth_3031_10km.npz").items()}
b=np.digitize(grid_at(np,G,"hs",f[["x","y"]].values),[200,400,600,1000,2000]); on,beg=spells(f); t=f.day.values; yr=pd.to_datetime(f.day,unit="D",origin="1976-01-01").dt.year.values; H=30
fate=np.full(len(f),np.nan)                                   # 1 = state changed within H days, 0 = did not
for k in f.groupby("seg",observed=True).indices.values():
    d,o=t[k],on[k]
    for i in range(len(k)):
        j=np.searchsorted(d,d[i]+H,"right"); c=(o[i+1:j]!=o[i]) if not o[i] else ((~o[i+1:j])|(beg[k][i+1:j]!=beg[k][i]))
        if c.any(): fate[k[i]]=1
        elif d[-1]>=d[i]+H and j-i>H*.6: fate[k[i]]=0
fam=f.seg.astype(str).str.split("/").str[0].str.lower().str.replace(r"[a-z]+$","",regex=True).values; u,fi=np.unique(fam,return_inverse=True); W=np.random.default_rng(0).multinomial(len(u),np.ones(len(u))/len(u),4000); ok=np.isfinite(fate)&(yr<=2019); out={}
for nm,m in (("gets_stuck",~on),("gets_free_all",on),("gets_free_first60",on&(t-beg<60)),("gets_free_day0",on&(t==beg))):
    r=[]
    for q in range(6):
        s=ok&m&(b==q); D_=np.bincount(fi[s],minlength=len(u)); N_=np.bincount(fi[s],fate[s],len(u)); z=(W@N_)/np.maximum(W@D_,1); r.append([100*N_.sum()/D_.sum(),*(100*np.percentile(z,[2.5,97.5])),int(D_.sum()),int((D_>0).sum())])
    out[nm]=r; print(nm,"unknown",round((m&(yr<=2019)&~np.isfinite(fate)).sum()/(m&(yr<=2019)).sum(),3)); [print("   ",[round(x,1) for x in a]) for a in r]
json.dump(out,open(R+"paper/v3/out/month_fate.json","w"))
