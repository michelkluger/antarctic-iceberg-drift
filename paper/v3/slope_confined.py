"""Does wandering across the slope level off with time? Rule in stopgo/PREREG.md."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
f=pd.read_parquet(OUT+"tracks.parquet"); T=Tracks(f); i=np.flatnonzero((f.day.values%10==0)&(f.past30.values>=15)); sg,t=T.id[i],f.day.values[i]; X={0:T.P[i]}; P30={}
kk=T.key; pv=f.past30.values
def p30(d): k=sg.astype(np.int64)*100000+d; j=np.clip(np.searchsorted(kk,k),0,len(kk)-1); return np.where(kk[j]==k,pv[j],np.nan)
for l in (30,90,180): X[l]=T.at(sg,t+l,1)
dep=dp(X[0]); fam=T.fam[sg]; lon=f.lon.values[i]; base=(dep>=500)&(dep<2000)&np.isfinite(X[30]).all(1)&np.isfinite(X[90]).all(1); fr=base&(p30(t+30)>=15)&(p30(t+60)>=15)&(p30(t+90)>=15); q={l:pos(np.nan_to_num(X[l])) for l in X}
var=lambda v:np.mean((v-v.mean())**2)
def vr(a,b,k): return var(b)/(k*var(a))
def bt(F,fa,n=2000):
    U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]; o=[F(np.concatenate([g[k] for k in rg.integers(0,len(U),len(U))])) for _ in range(n)]; return "[%.2f, %.2f]"%tuple(np.percentile(o,[2.5,97.5])),len(U)
wed=(lon>-65)&(lon<-20)
for lab,k in (("ALL free starts",base),("never stuck on the way",fr),("never stuck, outside the southern and western Weddell Sea",fr&~wed),("never stuck, Weddell Sea",fr&wed)):
    J=np.flatnonzero(k); a,b=q[30][J]-q[0][J],q[90][J]-q[0][J]; c,n=bt(lambda z:vr(a[z],b[z],3),fam[J]); J2=np.flatnonzero(k&np.isfinite(X[180]).all(1)); a2,b2=q[30][J2]-q[0][J2],q[180][J2]-q[0][J2]; c2,_=bt(lambda z:vr(a2[z],b2[z],6),fam[J2])
    print(f"{lab}: n {len(J)} families {n} | 90-day ratio {vr(a,b,3):.2f} {c} | 180-day ratio {vr(a2,b2,6):.2f} {c2} (n {len(J2)}) | offshore 90th pct 30/90/180 d {np.percentile(a,90):.0f}/{np.percentile(b,90):.0f}/{np.percentile(b2,90):.0f} km, onshore 10th {np.percentile(a,10):.0f}/{np.percentile(b,10):.0f}/{np.percentile(b2,10):.0f} | median size {np.median(abs(a)):.0f}/{np.median(abs(b)):.0f}/{np.median(abs(b2)):.0f}")
B=R+"out/forces/blind_test/detail_x_G_G_m_paths_d90"; Z={l:np.load(B+("" if l==90 else f"_h{l}")+".npz",allow_pickle=True) for l in (30,90)}; D_={l:{k:n for n,k in enumerate(zip(Z[l]["seg"].astype(str),Z[l]["day0"].astype(int)))} for l in Z}; K=[k for k in D_[90] if k in D_[30]]; ix={l:np.array([D_[l][k] for k in K]) for l in Z}
x0=Z[90]["x0"][ix[90]].astype(float); mv=Z[90]["gpast"][ix[90]].astype(int)==0; d0=dp(x0); E={l:Z[l]["xe"][ix[l]].astype(float) for l in Z}; J=np.flatnonzero(mv&(d0>=500)&(d0<2000)&np.isfinite(E[30]).all(1)&np.isfinite(E[90]).all(1)); fa=np.array([re.match(r"[a-z]+\d+",K[n][0].lower())[0] for n in J]); s0=pos(x0[J]); ra,rb=pos(E[30][J])-s0,pos(E[90][J])-s0
sa,sb=[pos(Z[l]["cl"][ix[l]][J].astype(float))-s0[:,None] for l in (30,90)]
c1,n=bt(lambda z:vr(ra[z],rb[z],3),fa); c2,_=bt(lambda z:vr(sa[z],sb[z],3),fa); c3,_=bt(lambda z:vr(sa[z],sb[z],3)-vr(ra[z],rb[z],3),fa)
print(f"\nSAME STARTS 2020-2026: n {len(J)} families {n} | 90-day ratio real {vr(ra,rb,3):.2f} {c1} simulated {vr(sa,sb,3):.2f} {c2} | simulated minus real {vr(sa,sb,3)-vr(ra,rb,3):.2f} {c3}")
print("offshore 90th pct 30/90 d real",np.percentile(ra,90).round(),np.percentile(rb,90).round(),"simulated",np.percentile(sa,90).round(),np.percentile(sb,90).round(),"| median size real",np.median(abs(ra)).round(),np.median(abs(rb)).round(),"simulated",np.median(abs(sa)).round(),np.median(abs(sb)).round())
