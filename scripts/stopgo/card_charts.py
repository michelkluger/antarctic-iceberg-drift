"""Force map charts: three example bergs and the share of bergs within each distance (keys ex and err[90] of docs/forces/misses.json)."""
import json, sys, numpy as np, pandas as pd
import os; MODEL=os.environ.get("MODEL","hykg"); R="C:/Users/miche/iceberg-drift/out/forces/"; fx=pd.read_parquet(R+"fixes.parquet",columns=["seg","name","day","x","y"]).sort_values(["seg","day"]); NAME=fx.groupby("seg").name.first()
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
L=lambda p: dict(np.load(p,allow_pickle=True)); out={"err":{}}; EX=None
for h in (30,90):
    s="" if h==30 else f"_d{h}"; E=[]; 
    for w in "ABC":
        z=L(f"{R}stopgo/detail_x_{w}_{w}_m_{MODEL}{s}.npz"); t=L(f"{R}detail_x_B_mc_treesplushistcloud_past{s}.npz") if w=="B" else L(f"{R}detail_x_{w}_mc_treesplushist_past{s}.npz")
        key=lambda q: pd.MultiIndex.from_arrays([q["seg"].astype(str),q["day0"].astype(int)]); j=key(t).get_indexer(key(z)); assert (j>=0).all()
        k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); ct=t["cl"][j][k].astype(float); y=z["xe"][k]; n=min(c.shape[1],ct.shape[1]); P=[z["x0"][k],gm(ct),gm(c),gm(np.concatenate([c[:,:n:2],ct[:,:n:2]],1))]; e=np.stack([np.hypot(*(y-p).T) for p in P],1); E.append(e)
        if h==90 and w=="A":
            r=e[:,2]; sg=z["seg"][k].astype(str); d0=z["day0"][k].astype(int); far=np.hypot(*(y-P[0]).T); used=set(); ex=[]
            for lab,q in (("Good",.2),("Typical",.5),("Bad",.85)):                     # chosen by rank of our miss, first berg not used yet that moved > 100 km
                o=np.argsort(abs(r-np.quantile(r,q))); i=next(i for i in o if NAME[sg[i]] not in used and far[i]>100); used.add(NAME[sg[i]])
                tr=fx[(fx.seg==sg[i])&(fx.day>=d0[i])&(fx.day<=d0[i]+90)]; ex.append(dict(lab=lab,name=NAME[sg[i]],start=str((pd.Timestamp("1976-01-01")+pd.Timedelta(days=int(d0[i]))).date()),x0=P[0][i].round().tolist(),end=y[i].round().tolist(),track=tr[["x","y"]].values.round().tolist()[::2],cloud=c[i].round().tolist(),pts=[p[i].round().tolist() for p in P],miss=e[i].round().tolist()))
            out["ex"]=ex
    E=np.concatenate(E); g=np.arange(0,{30:301,90:801}[h],{30:5,90:12}[h]); den=[]
    for q in range(4):
        b={30:9,90:24}[h]; v=E[:,q]; u=np.exp(-.5*((g[:,None]-v)/b)**2)+np.exp(-.5*((g[:,None]+v)/b)**2); den.append((u.mean(1)/b/2.5066).round(6).tolist())
    out["err"][h]=dict(med=np.median(E,0).round().tolist(),g=g.tolist(),den=den,cdf=[[round(float((E[:,q]<=a).mean()*100),1) for a in g] for q in range(4)],w={a:[round(float((E[:,q]<=a).mean()*100)) for q in range(4)] for a in (50,100,200)})
print([(e["lab"],e["name"],e["start"],e["miss"]) for e in out["ex"]],out["err"][30]["w"],out["err"][90]["w"]); json.dump(out,open(sys.argv[1],"w"))
