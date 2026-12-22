"""Numbers for the force map's accuracy card: physics model (hykg) vs "stays put", moving and stuck bergs, fair starts, family-block 95% intervals."""
import json, numpy as np, pandas as pd
R="C:/Users/miche/iceberg-drift/out/forces/"; fx=pd.read_parquet(R+"fixes.parquet",columns=["seg","name","family"]); FAM=fx.groupby("seg").family.first(); NAME=fx.groupby("seg").name.first()
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
rng=np.random.default_rng(0); P={}; names=set(); tot=0; saved=json.load(open(R+"stopgo/best_summary.json")); saved=saved if isinstance(saved,list) else saved.get("rows") or list(saved.values())[0]
for h in (30,90):
    for w in "ABC":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_hykg{'' if h==30 else '_d90'}.npz",allow_pickle=True)); y,x0=z["xe"],z["x0"]; st=z["gpast"].astype(bool)
        e=np.hypot(*(y-gm(z["cl"].astype(float))).T); s=np.hypot(*(y-x0).T); sg=pd.Index(z["seg"].astype(str)); f=FAM.reindex(sg).fillna("?").to_numpy(object).astype(str); names|=set(NAME.reindex(sg)); tot+=len(e) if h==30 else 0
        for lab,k in (("Moving",~st),("Stuck",st)):
            u=np.unique(f[k]); ix=[np.flatnonzero(f[k]==a) for a in u]; a,b=e[k],s[k]; D=[]
            for _ in range(2000): j=np.concatenate([ix[i] for i in rng.integers(0,len(u),len(u))]); D.append((np.median(a[j])-np.median(b[j]),a[j].mean()-b[j].mean()))
            lo,hi=np.percentile(D,[2.5,97.5],0); ref=[r for r in saved if r["model"]=="current where measured + stop-go" and r["window"]==w and r["days"]==h and r["state"]==lab][0]; assert abs(ref["median"]-np.median(a))<0.2,(ref["median"],np.median(a))
            print(f"{h:2d} d {w} {lab:6s} n {k.sum()} median {np.median(a):.1f} vs {np.median(b):.1f} diff [{lo[0]:+.1f},{hi[0]:+.1f}] | mean {a.mean():.1f} vs {b.mean():.1f} diff [{lo[1]:+.1f},{hi[1]:+.1f}] | in90 {(z['d2'][k]<=4.605).mean():.0%} | beats stays put in {(a<b).mean():.0%}")
            P.setdefault((h,lab),[]).append((a,b))
for k,v in P.items(): a,b=(np.concatenate(q) for q in zip(*v)); print("pooled",k,len(a),f"median {np.median(a):.1f} vs {np.median(b):.1f}, mean {a.mean():.1f} vs {b.mean():.1f}")
print("different bergs",len(names),"30-day forecasts",tot)
