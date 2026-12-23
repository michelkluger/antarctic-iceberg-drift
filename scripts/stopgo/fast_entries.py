"""Exploratory: do fast coastal bergs enter stops as often as the depth x speed table expects? Real tracks, training years. See PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
from why_stops import spells,grid_at,R
G={k:v.astype(float) for k,v in np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz").items()}
d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); d["yr"]=pd.to_datetime(d.day,unit="D",origin="1976-01-01").dt.year; on,beg=spells(d); s=d.seg.to_numpy(object); t=d.day.values; X=d[["x","y"]].values; h=grid_at(np,G,"hs",X); gs=d.groupby("seg")
sp=np.hypot(gs.x.diff(4),gs.y.diff(4)).values/gs.day.diff(4).values; s1=np.hypot(gs.x.diff(1),gs.y.diff(1)).values/gs.day.diff(1).values; sp=np.nan_to_num(np.where(np.isfinite(sp),sp,s1),nan=5.)
b=d[["seg","day","x","y"]].copy(); b["day"]+=30; m=pd.merge_asof(d[["seg","day","x","y"]].reset_index().sort_values("day"),b.sort_values("day"),on="day",by="seg",direction="backward",tolerance=3,suffixes=("","p")).set_index("index").sort_index(); pm=np.hypot(m.x-m.xp,m.y-m.yp).values
nx=np.r_[(s[1:]==s[:-1])&(np.diff(t)==1),False]; new=np.r_[on[1:]&(~on[:-1]|(beg[1:]!=beg[:-1])),False]; free=nx&(~on|new); ent=nx&new; row={(a,int(c)):i for i,(a,c) in enumerate(zip(s,t))}; fam=d.family.astype(str).values
for w,(a0,a1) in {"A":(0,2013),"B":(0,2009),"C, F":(2000,2017)}.items():
    tr=(d.yr>=a0).values&(d.yr<=a1).values; qb=np.digitize(h,[200,400,600,1000,2000]); vb=np.digitize(sp,[1,2,4,8]); T=np.zeros((6,5))
    for q in range(6):
        for v in range(5): k=free&tr&(qb==q)&(vb==v); k=k if k.sum()>=50 else free&tr&(qb==q); T[q,v]=ent[k].sum()/k.sum()
    ex=T[qb,vb]
    for lab,lo,hi in (("fast (over 60 km)",60,1e9),("moved 15-60 km",15,60)):
        st=np.flatnonzero(tr&(h<500)&(pm>=lo)&(pm<hi)&(t%10==0)&~on); out=[]
        for a,b_ in ((0,30),(30,60),(60,90)):
            I=[(row.get((s[i],int(t[i])+k),-1),fam[i]) for i in st for k in range(a,b_)]; j=np.array([q for q,_ in I]); f=np.array([q for _,q in I]); ok=(j>=0); j,f=j[ok],f[ok]; k=free[j]; j,f=j[k],f[k]; u,ii=np.unique(f,return_inverse=True); O=np.bincount(ii,ent[j]*1.); E=np.bincount(ii,ex[j]); J=np.random.default_rng(0).integers(0,len(u),(3000,len(u))); r=O[J].sum(1)/E[J].sum(1); out.append(f"days {a}-{b_}: {O.sum()/E.sum():.2f} [{np.percentile(r,2.5):.2f}, {np.percentile(r,97.5):.2f}] ({1000*O.sum()/len(j):.0f} per 1000 free days)")
        print(f"fit {w}, {lab}: starts {len(st)}, families {len(np.unique(fam[st]))} | real/expected entries "+"; ".join(out))
