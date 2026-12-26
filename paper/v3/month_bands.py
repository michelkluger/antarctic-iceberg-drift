"""Monthly chance of getting stuck for the four depth bands of Figure 4b, with 95% family ranges; and the check on 2020-2026."""
import json,sys,numpy as np,pandas as pd
exec(open("C:/Users/miche/iceberg-drift/paper/v3/month_fate.py",encoding="utf-8").read().split("\nout={}")[0].split("; out={}")[0])
q4=np.array([0,0,1,1,2,3])[b]; res={}
for nm,per in (("to2019",yr<=2019),("from2020",yr>=2020)):
    s=np.isfinite(fate)&~on&per; r=[]
    for k in [0,1,2,3,None]:
        z=s if k is None else s&(q4==k); D_=np.bincount(fi[z],minlength=len(u)); N_=np.bincount(fi[z],fate[z],len(u)); w=(W@N_)/np.maximum(W@D_,1); r.append([round(100*N_.sum()/D_.sum(),1),*(100*np.percentile(w,[2.5,97.5])).round(1).tolist(),int(D_.sum()),int((D_>0).sum())])
    res[nm]=r; print(nm,r)
json.dump(res,open(R+"paper/v3/out/month_bands.json","w"))
