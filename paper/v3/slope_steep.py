"""Steepness and departures: within regions, and in the forecast model. Rule in stopgo/PREREG.md."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")

d=pd.read_parquet(R+"paper/v3/out/slope_trigger.parquet"); y=d.dep.values; v=d.steepness.values; ic=d.ice_offshore.values; sec=np.floor(d.lon.values/30).astype(int); fam=d.fam.values
from scipy.stats import rankdata
def num(y,v): a=y.sum(); b=len(y)-a; return (rankdata(v)[y].sum()-a*(a+1)/2,a*b) if a and b else (0.,0.)
def sauc(w,v): q=np.array([num(y[w][sec[w]==s],v[w][sec[w]==s]) for s in np.unique(sec)]).sum(0); return q[0]/q[1]
def boots(fa,F,n=2000):
    U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]; return np.nanpercentile([F(np.concatenate([g[k] for k in rg.integers(0,len(U),len(U))])) for _ in range(n)],[2.5,97.5]).round(2)
a=np.arange(len(d)); print("(a) steepness within sectors",round(sauc(a,v),2),boots(fam,lambda w:sauc(w,v))); m=np.isfinite(ic); a2=np.flatnonzero(m); print("    ice offshore within sectors",round(sauc(a2,ic),2))
for s in np.unique(sec): k=sec==s; print("   ",s*30,s*30+30,"n",k.sum(),"departures",y[k].sum(),"AUC steepness",round(num(y[k],v[k])[0]/max(num(y[k],v[k])[1],1),2)) if y[k].sum()>=10 else None
md=np.median(v); print("median steepness",round(md,1),"m per km"); iq=np.nanmedian(ic)
for sn,ks in (("steep",v>=md),("gentle",v<md)):
    for inn,ki in (("ice offshore under 1.2 km/day",ic<1.2),("1.2-2.4",(ic>=1.2)&(ic<2.4)),("over 2.4",ic>=2.4)): k=ks&ki; print(f"    {sn:6s} {inn:30s} left {y[k].sum()} of {k.sum()} = {y[k].mean():.2f}")
gy_,gx_=np.gradient(h,10.); at=lambda A,q:mc(A,[(q[...,1]+5000)/10,(q[...,0]+5000)/10],order=1,mode="nearest")
print("(b) share at least 50 km further offshore after 30 days")
for lab,p in (("2020-2026",R+"out/forces/blind_test/detail_x_G_G_m_final_d30.npz"),("2014-2017",R+"out/forces/stopgo/detail_x_A_A_m_v14.npz"),("2011-2013",R+"out/forces/stopgo/detail_x_B_B_m_v14.npz"),("1992-1999",R+"out/forces/stopgo/detail_x_C_C_m_v14.npz")):
    z=np.load(p,allow_pickle=True); x0=z["x0"].astype(float); xe=z["xe"].astype(float); d0=dp(x0); sl=np.hypot(at(gx_,x0),at(gy_,x0)); ok=(z["gpast"].astype(int)==0)&(d0>=500)&(d0<2000)&np.isfinite(xe).all(1)
    for sn,ks in (("steep",sl>=md),("gentle",sl<md)):
        J=np.flatnonzero(ok&ks); s0=pos(x0[J]); r=(pos(xe[J])-s0>=50).astype(float); s=(pos(z["cl"][J].astype(float))-s0[:,None]>=50).mean(1); fa=np.array([re.match(r"[a-z]+\d+",str(q).lower())[0] for q in z["seg"][J]]); print(f"    {lab} {sn:6s} n {len(J)} families {len(set(fa))} | real {r.mean():.3f} simulated {s.mean():.3f} | simulated minus real {(s-r).mean():+.3f}",np.round(np.percentile([(s-r)[w].mean() for w in [np.concatenate([np.flatnonzero(fa==u) for u in rg.choice(np.unique(fa),len(set(fa)))]) for _ in range(2000)]],[2.5,97.5]),3))
