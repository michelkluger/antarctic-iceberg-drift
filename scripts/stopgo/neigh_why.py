"""What do nearby bergs share when v14 misses both the same way: place, ice motion, wind? Rule in PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.signal import fftconvolve
from pyproj import Transformer
import steady_side_load as S
from coastal import R,G,grid_at
from seaice import Ice; from wind import Wind
O=R+"stopgo/"; RW="C:/Users/miche/iceberg-drift/raw"
a=pd.concat([S.load(f"{O}detail_x_{w}_{w}_m_{n}.npz",R+"fixes.parquet").assign(w=l) for l,w,n in (("1992-99","C","sp"),("2000-09","A","spt"),("2010-13","B","sp"),("2014-17","A","sp"))],ignore_index=True); a=a[a.fam!="A43"].reset_index(drop=True)   # A43 is a copy of A34 (twins.py)
P,r,t,f,sg=a[["x","y"]].values.astype(float),a[["rx","ry"]].values,a.day.values.astype(int),a.fam.values,a.seg.values; N=len(a); T=cKDTree(P); print(N,"starts,",len(set(f)),"families")
pm=np.full((N,2),np.nan)
for i,j in enumerate(T.query_ball_point(P,100)):
    j=np.array(j); j=j[(np.abs(t[j]-t[i])>60)&(f[j]!=f[i])]
    if len(j)>=5 and len(set(f[j]))>=2: pm[i]=r[j].mean(0)
z=np.load(RW+"/icemotion.npz"); gx,gy,gd,V=z["x"],z["y"],z["day"],z["v"]; D0=gd[0]; TL=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); X_,Y_=TL.transform(P[:,0]*1000,P[:,1]*1000); I,J=np.clip(np.round((gy[0]-Y_)/75).astype(int),0,143),np.clip(np.round((X_-gx[0])/75).astype(int),0,143)
o=np.arange(-4,5)*75.; q=np.hypot(*np.meshgrid(o,o)); K=((q>100)&(q<=250)).astype("f4")
def ice(off):
    s,n=np.zeros((N,2)),np.zeros(N)
    for d in np.unique(np.concatenate([t+off+k for k in range(1,11)])):
        if d<D0 or d>gd[-1]: continue
        ix=np.flatnonzero((t+off<d)&(t+off>=d-10)); v=V[d-D0].astype("f4"); ok=np.isfinite(v[...,0]); w=fftconvolve(ok.astype("f4"),K,"same")[I[ix],J[ix]]; h=w>2.5; u=np.stack([fftconvolve(np.where(ok,v[...,c],0),K,"same")[I[ix],J[ix]] for c in (0,1)],-1); s[ix[h]]+=u[h]/w[h][:,None]; n[ix[h]]+=1
    return np.where((n>=7)[:,None],s/np.maximum(n,1)[:,None]*10,0.),n>=7
W=Wind(RW,"era5"); wd=lambda off:np.mean([W.at(P[:,0],P[:,1],t+off+k) for k in range(10)],0)*.2; cv=np.asarray(Ice(RW).at(P[:,0],P[:,1],t.astype(float)),float); cv=np.nan_to_num(cv)
U,has=ice(0); U0,_=ice(-365); Q,Q0=wd(0),wd(-365); keep=np.isfinite(pm[:,0])&(has|(cv<.15)); print(f"ice motion or open water and a place mean: {keep.sum()} starts; ice motion {has.mean():.0%}; cover dense (>=86%) {np.mean(cv>=.86):.0%}, open {np.mean(cv<.15):.0%}")
C=cv[:,None]
def left(*M):
    o=np.full((N,2),np.nan); A=np.column_stack([np.ones(N)]+list(M))[keep]; o[keep]=r[keep]-A@np.linalg.lstsq(A,r[keep],rcond=None)[0]; return o
E={"nothing (mean only)":left(),"place":left(pm),"place + ice":left(pm,U*C),"place + wind":left(pm,Q,Q*C),"place + ice + wind":left(pm,U*C,Q,Q*C),"CONTROL place + ice + wind of the year before":left(pm,U0*C,Q0,Q0*C)}
for n,e in E.items(): print(f"  taking out {n}: explains {1-(e[keep]**2).sum()/((r[keep]-r[keep].mean(0))**2).sum():.1%}")
pr=T.query_pairs(800,output_type="ndarray"); dt=np.abs(t[pr[:,0]]-t[pr[:,1]]); ok=(f[pr[:,0]]!=f[pr[:,1]])&keep[pr[:,0]]&keep[pr[:,1]]; same=pr[ok&(dt<=2)]; yr=pr[ok&(np.abs(dt-365)<=5)]; hs=grid_at(np,G,"hs",P)
u,fi=np.unique(f,return_inverse=True)
def ci(e,p):
    if len(p)<80: return f"too few ({len(p)})"
    x,y=e[p[:,0]],e[p[:,1]]; nu,da,db=(x*y).sum(1),(x*x).sum(1),(y*y).sum(1); m=[]; rg=np.random.default_rng(1); ia,ib=fi[p[:,0]],fi[p[:,1]]
    for _ in range(1000): c=np.bincount(rg.integers(0,len(u),len(u)),minlength=len(u)); w=c[ia]*c[ib]; m.append((w*nu).sum()/max(np.sqrt((w*da).sum()*(w*db).sum()),1e-9))
    q=np.percentile(m,[2.5,97.5]); return f"{nu.sum()/np.sqrt(da.sum()*db.sum()):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] ({len(p)} pairs, {len(set(ia)|set(ib))} fam)"
D=lambda p:np.hypot(*(P[p[:,0]]-P[p[:,1]]).T)
for a_,b_ in ((0,100),(100,200),(200,400),(400,800)): p=same[(D(same)>=a_)&(D(same)<b_)]; print(f"\n{a_}-{b_} km, same days"); [print(f"  after {n}: {ci(e,p)}",flush=True) for n,e in E.items()]
p=yr[D(yr)<200]; print("\nCONTROL pairs under 200 km, one year apart: raw",ci(E["nothing (mean only)"],p),"; after place",ci(E["place"],p))
p=same[D(same)<200]; print("\nMAIN under 200 km"); [print(f"  after {n}: {ci(e,p)}",flush=True) for n,e in E.items()]
mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(t,"D")).month.values; cl=lambda k:p[k[p[:,0]]&k[p[:,1]]]
for n,k in (("under 2000 m",hs<2000),("over 2000 m",hs>=2000),("dense ice Apr-Oct",(cv>=.86)&(mo>=4)&(mo<=10)),("open water <15%",cv<.15),("Dec-Feb",np.isin(mo,[12,1,2])))+tuple((l,(a.w==l).values) for l in a.w.unique()): print(f"{n}: raw {ci(E['nothing (mean only)'],cl(k))}; after place {ci(E['place'],cl(k))}; after all {ci(E['place + ice + wind'],cl(k))}",flush=True)
