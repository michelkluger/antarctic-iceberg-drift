"""Exploratory: moving bergs starting in water under 500 m: who are the big misses? Real against simulated (v5), windows A, B, C, F."""
import sys, numpy as np
V=sys.argv[1] if len(sys.argv)>1 else "v5"
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from missmap import R,past_move,fxa
from missmap90 import fam
from bathy import grid_at
Bz=np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}; rng=np.random.default_rng(0)
for d,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{V}{s}.npz",allow_pickle=True)); x=z["x0"]; h=grid_at(np,G,"hs",x); k=~z["gpast"].astype(bool)&(h<500); c=z["cl"][k].astype(float); y=z["xe"][k]; x=x[k]; m=c.mean(1); pr=np.hypot(*(c-x[:,None]).transpose(2,0,1)); re=np.hypot(*(y-x).T); pm=past_move(z["seg"][k].astype(str),z["day0"][k].astype(float),x)
        o.append(np.c_[re,np.median(pr,1),(pr<10).mean(1),(pr>50*d/30).mean(1),np.hypot(*(y-m).T),pm,grid_at(np,G,"hs",y),(grid_at(np,G,"hs",c.reshape(-1,2)).reshape(pr.shape)>=1000).mean(1),z["d2"][k]<=4.605]); o[-1]=(o[-1],fam(z,k).astype(str),np.stack([c-x[:,None]],0)[0],y-x)
    D=np.concatenate([q[0] for q in o]); f=np.unique(np.concatenate([q[1] for q in o]),return_inverse=True)[1]; nf=f.max()+1; J=rng.integers(0,nf,(1000,nf)); L=50*d/30
    def ci(a,b): u=np.bincount(f,a-b,nf); n=np.bincount(f,minlength=nf); v=100*u[J].sum(1)/n[J].sum(1); return f"real {a.mean():.0%} model {b.mean():.0%} (real minus model {100*(a-b).mean():+.0f} points [{np.percentile(v,2.5):+.0f}, {np.percentile(v,97.5):+.0f}])"
    print(f"== {d} days, n={len(D)} families={nf}"); print("  under 10 km:",ci((D[:,0]<10)*1.,D[:,2])); print(f"  over {L:.0f} km:",ci((D[:,0]>L)*1.,D[:,3])); print("  ends in water over 1000 m:",ci((D[:,6]>=1000)*1.,D[:,7]))
    big=D[:,4]>=np.quantile(D[:,4],.9); print(f"  worst 10%: share of squared miss {(D[big,4]**2).sum()/(D[:,4]**2).sum():.0%}, from {len(np.unique(f[big]))} families; real distance {np.median(D[big,0]):.0f} km, model median {np.median(D[big,1]):.0f}; past 30 d move {np.nanmedian(D[big,5]):.0f} km (others {np.nanmedian(D[~big,5]):.0f}); real end deeper than 1000 m {(D[big,6]>=1000).mean():.0%} (others {(D[~big,6]>=1000).mean():.0%})")
    for a,b in ((15,30),(30,60),(60,1e9)):
        q=(D[:,5]>=a)&(D[:,5]<b); print(f"  moved {a}-{b:.0f} km before: n={q.sum()} | median distance real {np.median(D[q,0]):.0f} model {np.median(D[q,1]):.0f} | frozen real {(D[q,0]<10).mean():.0%} model {D[q,2].mean():.0%} | far real {(D[q,0]>L).mean():.0%} model {D[q,3].mean():.0%} | in 90% area {D[q,8].mean():.0%}")
