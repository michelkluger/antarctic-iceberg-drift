"""Is the forecast cloud too wide or too narrow by water depth and distance from the pole? hykg, moving bergs, 30 and 90 days, windows A, B, C, F. Exploratory."""
import sys, numpy as np
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from missmap import R,es
from missmap90 import fam
from bathy import grid_at
Bz=np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}; rng=np.random.default_rng(0)
for d,s in ((30,""),(90,"_d90")):
    P=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_hykg{s}.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); m=c.mean(1); y=z["xe"][k]; x=z["x0"][k]
        P.append(np.c_[grid_at(np,G,"hs",x),np.hypot(*x.T),((y-m)**2).sum(1),((c-m[:,None])**2).sum(2).mean(1),z["d2"][k]<=4.605,es(c,y),np.full(len(x),"ABCF".index(w))]); P[-1]=(P[-1],fam(z,k))
    D=np.concatenate([p[0] for p in P]); f=np.unique(np.concatenate([p[1].astype(str) for p in P]),return_inverse=True)[1]; h,rr=D[:,0],D[:,1]
    for nm,q in (("<500 m",h<500),("500-1000",(h>=500)&(h<1000)),("1000-3000",(h>=1000)&(h<3000)),(">3000 near pole",(h>=3000)&(rr<=3000)),(">3000 far",(h>=3000)&(rr>3000))):
        nf=f.max()+1; a,b,o,n=(np.bincount(f[q],D[q,j],nf) for j in (2,3,4,5)); c=np.bincount(f[q],minlength=nf); J=rng.integers(0,nf,(1000,nf)); r=np.sqrt(a[J].sum(1)/b[J].sum(1)); t=np.minimum(D[q,2],np.quantile(D[q,2],.95)).sum()/np.minimum(D[q,3],1e18).sum()
        by=" ".join(f"{'ABCF'[v]} {np.sqrt(D[q&(D[:,6]==v),2].sum()/max(D[q&(D[:,6]==v),3].sum(),1)):.2f}" for v in range(4) if (q&(D[:,6]==v)).sum()>20)
        print(f"{d} d {nm:16s} n={q.sum()} fam={(c>0).sum()} | real miss rms {np.sqrt(D[q,2].mean()):.0f}, cloud rms {np.sqrt(D[q,3].mean()):.0f} km, ratio {np.sqrt(a.sum()/b.sum()):.2f} [{np.percentile(r,2.5):.2f}, {np.percentile(r,97.5):.2f}] (top 5% clipped {np.sqrt(t):.2f}) | median {np.sqrt(np.median(D[q,2])):.0f} vs {np.sqrt(np.median(D[q,3])):.0f} | in 90% area {D[q,4].mean():.0%} | {by}")
