"""infer() joint fit (A_mtc10band_d5f) against the linear fit with the same terms (A_mtc10d5f_past), window A, 30 days. Rule in PREREG.md."""
import sys, numpy as np, pandas as pd
R="C:/Users/miche/iceberg-drift/out/forces/"; new,old=sys.argv[1:3]; W=sys.argv[3] if len(sys.argv)>3 else "A"
L=lambda n: dict(np.load(f"{R}detail_x_{W}_{W}_{n}.npz",allow_pickle=True)); a,b=L(old),L(new); assert np.array_equal(a["x0"],b["x0"]) and np.array_equal(a["xe"],b["xe"])
fx=pd.read_parquet(R+"fixes.parquet"); f=fx.groupby("seg").family.first().reindex(a["seg"]).fillna("?").to_numpy(object).astype(str)
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it):
        q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
def met(z):
    c=z["cl"].astype(float); y=z["xe"]; pair=np.array([np.hypot(u[:,None,0]-u[None,:,0],u[:,None,1]-u[None,:,1]).mean() for u in c])
    return np.hypot(*(c-y[:,None]).transpose(2,0,1)).mean(1)-.5*pair, np.hypot(*(y-gm(c)).T), z["d2"]<=4.605
(ea,ma,ia),(eb,mb,ib)=met(a),met(b); k0=~a["gpast"].astype(bool)
def ci(fn,k,n=2000):
    r=np.random.default_rng(0); u=np.unique(f[k]); ix={q:np.flatnonzero(k&(f==q)) for q in u}; v=[fn(np.concatenate([ix[q] for q in r.choice(u,len(u))])) for _ in range(n)]
    return "[%+.1f, %+.1f]"%tuple(np.percentile(v,[2.5,97.5]))

import sys as _s; _s.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from bathy import grid_at
Bz=np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}; h=grid_at(np,G,"hs",a["x0"])
def go(z): d=gm(z["cl"].astype(float))-a["x0"]; return np.hypot(*d.T)
ga,gb,re=go(a),go(b),np.hypot(*(a["xe"]-a["x0"]).T)
for lo,hi in ((0,500),(500,1000),(1000,2000),(2000,3500),(3500,9999)):
    k=k0&(h>=lo)&(h<hi); E=lambda j: 100*(eb[j].mean()/ea[j].mean()-1)
    print(f"{lo}-{hi} m n={k.sum()} fam={len(set(f[k]))} energy {E(np.flatnonzero(k)):+.1f}% {ci(E,k)} | typical distance real {np.median(re[k]):.0f}, old {np.median(ga[k]):.0f}, new {np.median(gb[k]):.0f} km")
