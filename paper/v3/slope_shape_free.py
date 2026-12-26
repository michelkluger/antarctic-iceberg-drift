"""slope_shape.py without icebergs that get stuck on the way, same definition for real and simulated. Rule in stopgo/PREREG.md."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")

def run(lab,p):
    Z={l:np.load(p+("" if l==90 else f"_h{l}")+".npz",allow_pickle=True) for l in (30,60,90)}; D_={l:{k:n for n,k in enumerate(zip(Z[l]["seg"].astype(str),Z[l]["day0"].astype(int)))} for l in Z}; K=[k for k in D_[90] if k in D_[30] and k in D_[60]]; ix={l:np.array([D_[l][k] for k in K]) for l in Z}
    x0=Z[90]["x0"][ix[90]].astype(float); d0=dp(x0); E=[x0]+[Z[l]["xe"][ix[l]].astype(float) for l in (30,60,90)]; mv=Z[90]["gpast"][ix[90]].astype(int)==0; J=np.flatnonzero(mv&(d0>=500)&(d0<2000)&np.isfinite(np.hstack(E)).all(1)); s0=pos(x0[J]); fa=np.array([re.match(r"[a-z]+\d+",K[n][0].lower())[0] for n in J])
    C=[Z[l]["cl"][ix[l]][J].astype(float) for l in (30,60,90)]; C=[np.repeat(x0[J][:,None],C[0].shape[1],1)]+C; go=np.min([np.hypot(*(E[k+1][J]-E[k][J]).T) for k in range(3)],0)>=15; gs=np.min([np.hypot(*np.moveaxis(C[k+1]-C[k],-1,0)) for k in range(3)],0)>=15
    r=pos(E[3][J])-s0; s=pos(C[3])-s0[:,None]; U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]; W=[np.concatenate([g[k] for k in rg.integers(0,len(U),len(U))]) for _ in range(3000)]; print(f"{lab}: n {len(J)} families {len(U)} | free throughout: real {go.mean():.2f} simulated {gs.mean():.2f}")
    for nm,fn in (("within 20 km",lambda v:abs(v)<=20),("more than 50 km offshore",lambda v:v>50),("more than 100 km offshore",lambda v:v>100)):
        A=lambda w:fn(r[w])[go[w]].mean(); Bq=lambda w:(fn(s[w])&gs[w]).sum()/gs[w].sum(); a=np.arange(len(J)); q=[A(w)-Bq(w) for w in W]; print(f"   {nm:26s} real {A(a):.2f} simulated {Bq(a):.2f} | {A(a)-Bq(a):+.2f} [{np.nanpercentile(q,2.5):+.2f}, {np.nanpercentile(q,97.5):+.2f}]")
run("2020-2026",R+"out/forces/blind_test/detail_x_G_G_m_paths_d90")
for w,y in (("A","2014-2017"),("B","2011-2013"),("C","1992-1999")): run(y,R+f"out/forces/stopgo/detail_x_{w}_{w}_m_v14_d90")
