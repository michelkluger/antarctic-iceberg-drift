"""Force map accuracy card with comparators: stays put, boosted trees, physics model (hykg), half-half mix. Moving bergs, same starts, median miss km; family-block 95% intervals."""
import json, numpy as np, pandas as pd
import os; MODEL=os.environ.get("MODEL","hykg"); R="C:/Users/miche/iceberg-drift/out/forces/"; FAM=pd.read_parquet(R+"fixes.parquet",columns=["seg","family"]).groupby("seg").family.first()
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
NAME=pd.read_parquet(R+"fixes.parquet",columns=["seg","name"]).groupby("seg").name.first(); PTS={}
L=lambda p: dict(np.load(p,allow_pickle=True)); out={}
for h in (30,90):
    s="" if h==30 else f"_d{h}"; A={}
    for w in "ABC":
        z=L(f"{R}stopgo/detail_x_{w}_{w}_m_{MODEL}{s}.npz"); t=L(f"{R}detail_x_B_mc_treesplushistcloud_past{s}.npz") if w=="B" else L(f"{R}detail_x_{w}_mc_treesplushist_past{s}.npz")
        if "cl" not in t: print(w,h,"trees keys",list(t)); raise SystemExit
        key=lambda q: pd.MultiIndex.from_arrays([q["seg"].astype(str),q["day0"].astype(int)]); j=key(t).get_indexer(key(z)); assert (j>=0).all() and np.allclose(t["x0"][j],z["x0"]) and np.allclose(t["xe"][j],z["xe"])
        k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); ct=t["cl"][j][k].astype(float); y=z["xe"][k]; n=min(c.shape[1],ct.shape[1]); d=lambda p: np.hypot(*(y-p).T); f=FAM.reindex(z["seg"][k].astype(str)).fillna("?").to_numpy(object).astype(str)
        PTS.setdefault(h,[]).append((np.stack([y-p for p in (z["x0"][k],gm(ct),gm(c),gm(np.concatenate([c[:,:n:2],ct[:,:n:2]],1)))],1),NAME.reindex(z["seg"][k].astype(str)).to_numpy(object).astype(str),z["day0"][k].astype(int)))
        A[w]=dict(stay=d(z["x0"][k]),trees=d(gm(ct)),model=d(gm(c)),mix=d(gm(np.concatenate([c[:,:n:2],ct[:,:n:2]],1))),f=f)
    A["all"]={q:np.concatenate([A[w][q] for w in "ABC"]) for q in A["A"]}
    for w,a in A.items():
        out[f"{h}_{w}"]={q:round(float(np.median(a[q])),1) for q in ("stay","trees","model","mix")}; u=np.unique(a["f"]); ix=[np.flatnonzero(a["f"]==v) for v in u]; r=np.random.default_rng(0); D=[]
        for _ in range(1500): i=np.concatenate([ix[v] for v in r.integers(0,len(u),len(u))]); m=np.median(a["model"][i]); D.append((m-np.median(a["trees"][i]),np.median(a["mix"][i])-np.median(a["trees"][i]),np.median(a["mix"][i])-m))
        lo,hi=np.percentile(D,[2.5,97.5],0); print(h,w,len(a["f"]),out[f"{h}_{w}"],"model-trees [%.1f,%.1f] mix-trees [%.1f,%.1f] mix-model [%.1f,%.1f]"%(lo[0],hi[0],lo[1],hi[1],lo[2],hi[2]),"| mean",{q:round(float(a[q].mean()),1) for q in ("stay","trees","model","mix")})
print(json.dumps(out))

import sys                                                                         # misses.json for the force map: 400 forecasts per length, the random draw whose medians best match all forecasts, [x, y] km of the real end point from each forecast point (map axes)
if len(sys.argv)>1:
    J={}
    for h,v in PTS.items():
        d,nm,t=(np.concatenate(q) for q in zip(*v)); E_=np.hypot(d[...,0],d[...,1]); full=np.median(E_,0); C_=[np.random.default_rng(q).choice(len(d),400,replace=False) for q in range(3000)]; i=np.sort(min(C_,key=lambda c: np.abs(np.median(E_[c],0)/full-1).max())); m=[float(np.median(np.hypot(*d[:,q].T))) for q in range(4)]; ref=out[f"{h}_all"]; assert np.allclose(m,list(ref.values()),atol=.06)
        rim={30:200,90:500}[h]; print(h,"sample medians",[round(float(np.median(np.hypot(*d[i,q].T)))) for q in range(4)],"beyond rim",[f"{(np.hypot(*d[:,q].T)>rim).mean():.0%}" for q in range(4)])
        J[h]=dict(n=len(d),rim=rim,med=[round(q) for q in m],out=[round(100*float((np.hypot(*d[:,q].T)>rim).mean())) for q in range(4)],name=nm[i].tolist(),start=[str((pd.Timestamp("1976-01-01")+pd.Timedelta(days=int(q))).date()) for q in t[i]],p=np.round(d[i]).astype(int).reshape(400,8).tolist())
    json.dump(J,open(sys.argv[1],"w"),separators=(",",":"))
