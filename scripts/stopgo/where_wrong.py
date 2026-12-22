"""Which part of the 30-day forecast is wrong, by start depth (moving bergs)? Frozen share, distance of moving paths, direction, bias. Exploratory."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from bathy import grid_at
R="C:/Users/miche/iceberg-drift/out/forces/"; Bz=np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}
FAM=pd.read_parquet(R+"fixes.parquet",columns=["seg","family"]).groupby("seg").family.first(); rng=np.random.default_rng(0)
def run(lab,p):
    z=dict(np.load(p,allow_pickle=True)); k0=~z["gpast"].astype(bool); x0=z["x0"]; f=FAM.reindex(z["seg"]).fillna("?").to_numpy(object).astype(str)
    c=z["cl"].astype(float)-x0[:,None]; c=c+rng.normal(0,2.4*2**.5,c.shape); r=z["xe"]-x0; h=grid_at(np,G,"hs",x0); dc,dr=np.hypot(*c.transpose(2,0,1)),np.hypot(*r.T); mu=c.mean(1)
    R0=np.hypot(*x0.T)[:,None]; E=np.c_[x0[:,1],-x0[:,0]]/R0; N=-x0/R0
    print("##",lab)
    for lo,hi in ((0,350),(350,1000),(1000,2000),(2000,3500),(3500,9999)):
        k=k0&(h>=lo)&(h<hi)
        def st(j):
            m,q=mu[j],r[j]; b=(m*q).sum()/(m*m).sum(); u=q-m; mv=dr[j]>=10; pm=dc[j]>=10
            return np.array([100*(~pm).mean(),100*(~mv).mean(),np.median(dc[j][pm]),np.median(dr[j][mv]),b,(u*E[j]).sum(1).mean(),(u*N[j]).sum(1).mean()])
        i=np.flatnonzero(k); u=np.unique(f[k]); ix={q:np.flatnonzero(k&(f==q)) for q in u}; g=np.random.default_rng(0); s=st(i); B=np.array([st(np.concatenate([ix[q] for q in g.choice(u,len(u))])) for _ in range(300)]); L,H=np.percentile(B,[2.5,97.5],0)
        gap=B[:,0]-B[:,1]; q=np.percentile(gap,[2.5,97.5]); rt=np.percentile(B[:,2]/B[:,3],[2.5,97.5])
        print(f"{lo}-{hi} n={k.sum()} fam={len(u)} | under 10 km: paths {s[0]:.0f}% real {s[1]:.0f}% gap {s[0]-s[1]:+.0f} [{q[0]:+.0f},{q[1]:+.0f}] | distance if moved: paths {s[2]:.0f} real {s[3]:.0f} ratio {s[2]/s[3]:.2f} [{rt[0]:.2f},{rt[1]:.2f}] | slope real on forecast {s[4]:.2f} [{L[4]:.2f},{H[4]:.2f}] | miss east {s[5]:+.0f} [{L[5]:+.0f},{H[5]:+.0f}] north {s[6]:+.0f} [{L[6]:+.0f},{H[6]:+.0f}]")
for a in sys.argv[1:]: run(*a.split("=",1))
