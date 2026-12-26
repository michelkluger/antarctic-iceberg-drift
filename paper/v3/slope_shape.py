"""Do most icebergs stay put across the slope while a few go far? Real against simulated. Rule in stopgo/PREREG.md."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")

def load(p,l):                                   # end points at l days for one saved run
    z=np.load(p,allow_pickle=True); return z,{k:n for n,k in enumerate(zip(z["seg"].astype(str),z["day0"].astype(int)))}
def run(lab,p30_,p90_):
    F=[]
    for l,p in ((30,p30_),(90,p90_)):
        z,_=load(p,l); x0=z["x0"].astype(float); d0=dp(x0); xe=z["xe"].astype(float); J=np.flatnonzero((z["gpast"].astype(int)==0)&(d0>=500)&(d0<2000)&np.isfinite(xe).all(1)); fa=np.array([re.match(r"[a-z]+\d+",str(s).lower())[0] for s in z["seg"][J]]); s0=pos(x0[J]); r=pos(xe[J])-s0; s=pos(z["cl"][J].astype(float))-s0[:,None]
        U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]; W=[np.concatenate([g[k] for k in rg.integers(0,len(U),len(U))]) for _ in range(3000)]
        print(f"{lab} day {l}: n {len(J)} families {len(U)} | median size real {np.median(abs(r)):.0f} simulated {np.median(abs(s)):.0f} km")
        for nm,fn in (("within 20 km",lambda v:abs(v)<=20),("more than 100 km offshore",lambda v:v>100),("more than 50 km offshore",lambda v:v>50),("more than 20 km onshore",lambda v:v<-20)):
            a,b=fn(r).astype(float),fn(s).mean(1); q=[(a[w]-b[w]).mean() for w in W]; print(f"   {nm:26s} real {a.mean():.2f} simulated {b.mean():.2f} | real minus simulated {(a-b).mean():+.2f} [{np.percentile(q,2.5):+.2f}, {np.percentile(q,97.5):+.2f}]")
B=R+"out/forces/blind_test/detail_x_G_G_m_"; run("FINAL 2020-2026",B+"final_d30.npz",B+"final_d90.npz")
for w in "ABC":
    p=R+f"out/forces/stopgo/detail_x_{w}_{w}_m_v14"; 
    if os.path.exists(p+".npz") and os.path.exists(p+"_d90.npz"): z=np.load(p+".npz",allow_pickle=True); print("\nstarts",dates([z["day0"].min(),z["day0"].max()])); run("OLDER "+w,p+".npz",p+"_d90.npz")
