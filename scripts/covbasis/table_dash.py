"""The dashboard's change table (median and average miss, moving and stuck) for a covariate version against the current model; miss as in stopgo/table_v8.py. usage: table_dash.py VERSION"""
import sys, numpy as np, pandas as pd
O="C:/Users/miche/iceberg-drift/out/forces/"; V=sys.argv[1]; FAM=pd.read_parquet(O+"cov/fixes.parquet",columns=["seg","family"]).groupby("seg").family.first()
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
for g0,lab in ((False,"moving"),(True,"stuck")):
    for h,x in ((30,"_h30"),(90,"")):
        for w,yr in (("J","2015-19"),("I","2010-14")):
            a,b=[np.load(p+x+".npz",allow_pickle=True) for p in (f"{O}blind/detail_x_{w}_{w}_m_9a7fa2b9",f"{O}cov/detail_x_{w}_{w}_m_dev_{V}_typical")]
            assert (a["seg"]==b["seg"]).all() and (a["day0"]==b["day0"]).all() and np.allclose(a["xe"],b["xe"]) and (a["gpast"]==b["gpast"]).all()
            k=a["gpast"].astype(bool)==g0; e=np.stack([np.hypot(*(z["xe"]-gm(z["cl"].astype(float))).T)[k] for z in (a,b)]); u,i=np.unique(FAM.reindex(a["seg"][k].astype(str)).fillna("?").astype(str),return_inverse=True); ix=[np.flatnonzero(i==q) for q in range(len(u))]; r=np.random.default_rng(0); D=[]
            for _ in range(2000): q=np.concatenate([ix[j] for j in r.integers(0,len(u),len(u))]); m=np.median(e[:,q],1); n=e[:,q].mean(1); D.append((m[1]-m[0],n[1]-n[0]))
            lo,hi=np.percentile(D,[2.5,97.5],0); c=lambda j: "CLEAR" if hi[j]<0 or lo[j]>0 else "-"; md,av=np.median(e,1),e.mean(1)
            print(f"{V} {lab:6} {h}d {yr} n={k.sum()} fam={len(u)} median {md[0]:.1f} -> {md[1]:.1f} {100*(md[1]/max(md[0],1e-9)-1):+.1f}% {c(0)} | average {av[0]:.1f} -> {av[1]:.1f} {100*(av[1]/av[0]-1):+.1f}% {c(1)}")
