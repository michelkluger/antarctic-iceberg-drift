"""Does the mean coastal current explain why fast bergs near the coast go farther than the model (v8)? Rule in PREREG.md, 2026-12-23."""
import os, sys, numpy as np, pandas as pd
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts"); sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/stopgo")
from bathy import grid_at
RT="C:/Users/miche/iceberg-drift/"; R=RT+"out/forces/"; RC=RT+"raw/currents_daily/"; LL=Transformer.from_crs(3031,4326,always_xy=True); KM=86.4
Bz=np.load(RT+"raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}
ax=np.load(RC+"2010_2017_axes.npz"); lat,lon=ax["lat"],ax["lon"]; CF=RT+"raw/currents_mean_2010_2017.npz"
if not os.path.exists(CF):
    UV=np.load(RC+"2010_2017.npy",mmap_mode="r"); M=[]; W=[]
    for j in range(0,len(lon),96): q=np.asarray(UV[:,:,j:j+96]); wet=(q!=-32768).all((0,3)); m=q.astype("f4").mean(0)/1000*KM; m[~wet]=np.nan; M.append(m); W.append(wet)
    np.savez(CF,m=np.concatenate(M,1),wet=np.concatenate(W,1))
z=np.load(CF); MU,wet=z["m"],z["wet"]; ii=distance_transform_edt(~wet,return_distances=False,return_indices=True); FILL=MU[tuple(ii)]
assert np.nanmax(np.hypot(MU[...,0],MU[...,1]))<200, "km/day: units or filler values wrong"
def cur(xy):                                          # mean current km/day in map x, y; nearest wet cell on land; distance to that cell, km
    lo,la=LL.transform(xy[:,0]*1000,xy[:,1]*1000); i=np.clip(np.rint((la-lat[0])/(lat[1]-lat[0])).astype(int),0,len(lat)-1); j=np.rint((lo-lon[0])/(lon[1]-lon[0])).astype(int)%len(lon)
    a,b=ii[0][i,j],ii[1][i,j]; dl=(lon[b]-lo+180)%360-180; d=111.2*np.hypot(lat[a]-la,dl*np.cos(np.radians(la))); u=FILL[i,j]; L=np.radians(lo)
    return np.stack([u[:,0]*np.cos(L)+u[:,1]*np.sin(L),-u[:,0]*np.sin(L)+u[:,1]*np.cos(L)],-1),d,wet[i,j]
fx=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]); FAM=fx.groupby("seg").family.first()
def past(seg,day,x):
    b=fx[["seg","day","x","y"]].copy(); b["day"]=b.day.astype("int64")+30; b["seg"]=b.seg.astype(str); q=pd.DataFrame(dict(seg=seg.astype(str),day=day.astype("int64"),i=range(len(day)))).sort_values("day")
    return x-pd.merge_asof(q,b.sort_values("day"),on="day",by="seg",direction="backward",tolerance=3).sort_values("i")[["x","y"]].values
def load(h):
    o=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v8{'' if h==30 else '_d90'}.npz",allow_pickle=True)); x=z["x0"]; P=past(z["seg"],z["day0"],x); s=np.hypot(*P.T); k=(s>=15)&(grid_at(np,G,"hs",x)<500)
        c=z["cl"][k].astype(float); x=x[k]; y=z["xe"][k]; u,d,wt=cur(x); go=np.hypot(*(c-x[:,None]).transpose(2,0,1)); free=go>=10
        gx=np.stack([grid_at(np,G,"gx",x),grid_at(np,G,"gy",x)],-1); e=gx/np.maximum(np.hypot(*gx.T),1e-9)[:,None]
        o.append(dict(w=np.full(len(x),w),x=x,y=y,r=y-c.mean(1),rf=y-(c*free[...,None]).sum(1)/np.maximum(free.sum(1),1)[:,None],C=u*h,P=P[k]*h/30,s=s[k],d=d,wet=wt,f=FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),e=e,real=np.hypot(*(y-x).T),nf=free.sum(1),c=c))
    return {q:np.concatenate([a[q] for a in o]) for q in o[0]}
def fit(r,*T):                                        # least squares of a vector on vector terms, both components stacked
    A=np.stack([t.ravel() for t in T],1); return np.linalg.lstsq(A,r.ravel(),rcond=None)[0]
def boot(r,T,f,n=2000):
    u,i=np.unique(f,return_inverse=True); A=np.stack(T,-1); X=np.einsum("nkp,nkq->npq",A,A); Y=np.einsum("nkp,nk->np",A,r); Xf=np.zeros((len(u),)+X.shape[1:]); Yf=np.zeros((len(u),Y.shape[1])); np.add.at(Xf,i,X); np.add.at(Yf,i,Y)
    J=np.random.default_rng(0).integers(0,len(u),(n,len(u))); return np.linalg.solve(Xf[J].sum(1),Yf[J].sum(1)[...,None])[...,0]
rot=lambda v,e: np.stack([(v*e).sum(1),v[:,1]*e[:,0]-v[:,0]*e[:,1]],-1)          # map -> (downslope, along-slope)
inv=lambda q,e: np.stack([q[:,0]*e[:,0]-q[:,1]*e[:,1],q[:,0]*e[:,1]+q[:,1]*e[:,0]],-1)
t_=np.random.default_rng(0).normal(size=(5,2)); e_=t_/np.hypot(*t_.T)[:,None]; assert np.allclose(inv(rot(t_[::-1],e_),e_),t_[::-1])
def report(q,k,lab,key="r",n=1000):
    r,C,P,f,e=(q[a][k] for a in (key,"C","P","f","e")); b=fit(r,C,P); B=boot(r,(C,P),f); b1=fit(r,C)[0]; B1=boot(r,(C,),f)[:,0]; rng=np.random.default_rng(1); L=rot(C,e)
    pb=np.array([fit(r,inv(L[rng.permutation(len(L))],e),P)[0] for _ in range(n)]); ci=lambda v:"[%+.2f, %+.2f]"%tuple(np.percentile(v,[2.5,97.5]))
    print(f"{lab}: n={k.sum()} families={len(np.unique(f))} | current b={b[0]:+.2f} {ci(B[:,0])} | staying fast a={b[1]:+.2f} {ci(B[:,1])} | current alone {b1:+.2f} {ci(B1)} | wrong place: median {np.median(pb):+.2f}, 95th {np.percentile(pb,95):+.2f}, real b beats {np.mean(b[0]>pb):.1%} | smallest visible effect {2*B[:,0].std():.2f}",flush=True); return b[0],np.percentile(B[:,0],2.5),np.percentile(pb,95)
if __name__=="__main__":
    for h in (30,90):
        q=load(h); ok=q["d"]<=50; fast=q["s"]>60; print(f"\n== {h} days. Data: {len(ok)} moving starts under 500 m, {fast.sum()} fast; on GLORYS land {np.mean(~q['wet']):.0%} (fast {np.mean(~q['wet'][fast]):.0%}); over 50 km from water, dropped: {np.sum(~ok)}")
        k=ok&fast; sp=np.hypot(*q["C"][k].T)/h; al=rot(q["C"][k],q["e"][k])[:,1]/h; ra=rot(q["r"][k],q["e"][k])
        print(f"fast: current speed median {np.median(sp):.1f} km/day (10-90%: {np.percentile(sp,10):.1f}-{np.percentile(sp,90):.1f}); real distance {np.median(q['real'][k]):.0f} km; shortfall along the slope {ra[:,1].mean():+.0f}, down the slope {ra[:,0].mean():+.0f} km; current along the slope {al.mean():+.1f} km/day")
        res=report(q,k,"FAST, all"); 
        if h==30: print("STEP 1 (primary):","PASS" if res[1]>0 and res[0]>res[2] else "FAIL")
        for w in "ABCF": report(q,k&(q["w"]==w),"  fast "+w,n=200)
        m=k&(q["real"]>=10)&(q["nf"]>=20); report(q,m,"fast, stopped bergs and paths left out","rf"); report(q,ok,"all moving under 500 m")
