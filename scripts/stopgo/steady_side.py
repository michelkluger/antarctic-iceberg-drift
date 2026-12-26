"""Do departures from v14's 10-day forecasts keep their direction for weeks? Rule in PREREG.md, 2026-12-23."""
import sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from why_stops import spells,R
from coastal import FAM,past,G,grid_at
def load(p,src,fam=None):
    z=dict(np.load(p,allow_pickle=True)); d=pd.read_parquet(src).sort_values(["seg","day"]).reset_index(drop=True); on,beg=spells(d); sg=d.seg.to_numpy(object); t=d.day.values; k=np.flatnonzero(on)
    du=np.zeros(len(d)); du[k]=pd.Series(t[k]).groupby([sg[k],beg[k]]).transform("max").values-beg[k]+1; lg=on&(du>=10); lo=pd.Series(np.arange(len(d))).groupby(sg).agg(["min","max"]); ok=np.zeros(len(z["seg"]),bool)
    X=d[["x","y"]].values; pv=np.full((len(ok),2),np.nan)
    for i,(s,d0) in enumerate(zip(z["seg"],z["day0"].astype(int))):
        a,b=lo.loc[s]; q=slice(a,b+1); tt=t[q]; w=(tt>=d0-(30 if fam is None else 10))&(tt<=d0+10); ok[i]=not lg[q][w].any() and tt[0]<=d0-(30 if fam is None else 5)
    if fam is None: ok&=np.hypot(*past(z["seg"],z["day0"],z["x0"]).T)>=15
    r=z["xe"].astype(float)-z["cl"].astype(float).mean(1); ok&=np.isfinite(r).all(1)
    f=np.array([str(FAM.get(s,s)) if fam is None else s for s in z["seg"]]); return pd.DataFrame(dict(seg=z["seg"],day=z["day0"].astype(int),x=z["x0"][:,0],y=z["x0"][:,1],rx=r[:,0],ry=r[:,1],fam=f))[ok].reset_index(drop=True)
def ci(num,da,db,f):
    u,i=np.unique(f,return_inverse=True)
    if len(u)<6: return f"too few ({len(num)} pairs, {len(u)} fam)",None
    N,A,B=(np.bincount(i,q) for q in (num,da,db)); J=np.random.default_rng(1).integers(0,len(u),(4000,len(u))); b=N[J].sum(1)/np.sqrt(A[J].sum(1)*B[J].sum(1)); q=np.percentile(b,[2.5,97.5]); v=N.sum()/np.sqrt(A.sum()*B.sum()); return f"{v:+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]{'*' if q[0]*q[1]>0 else ''} ({len(num)}, {len(u)} fam)",v
def lag(e,Ls,c=("rx","ry")):
    a=e[list(c)].values; I=pd.MultiIndex.from_arrays([e.seg,e.day]); o=[[],[],[],[]]
    for L in Ls:
        j=I.get_indexer(pd.MultiIndex.from_arrays([e.seg,e.day+L])); k=np.flatnonzero(j>=0); p,q=a[k],a[j[k]]; g=np.isfinite(p).all(1)&np.isfinite(q).all(1); p,q,k=p[g],q[g],k[g]
        for s,v in zip(o,((p*q).sum(1),(p**2).sum(1),(q**2).sum(1),e.fam.values[k])): s.append(v)
    return ci(*[np.concatenate(s) for s in o])[0]
O=R+"stopgo/"; W=[("2010-13 (main)",load(O+"detail_x_B_B_m_sp.npz",R+"fixes.parquet")),("2014-17",load(O+"detail_x_A_A_m_sp.npz",R+"fixes.parquet")),("2000-09",load(O+"detail_x_A_A_m_spt.npz",R+"fixes.parquet"))]
try: F=load(R+"fake_exact0/detail_x_A_A_m_sp.npz",R+"fake_exact0/fixes.parquet",fam=1); print(f"CONTROL fake bergs, {len(F)} starts: "+"; ".join(f"{L} d {lag(F,[L])}" for L in (10,20,30,40))+f"; 20-30 d {lag(F,[20,30])}",flush=True)
except Exception as x: print("CONTROL not available:",repr(x)[:200])
for l,e in W: e["h"]=grid_at(np,G,"hs",e[["x","y"]].values)
al=pd.concat([e.assign(w=i) for i,(l,e) in enumerate(W)],ignore_index=True); P=al[["x","y"]].values; Rv=al[["rx","ry"]].values; T=cKDTree(P); day,fm,sg=al.day.values,al.fam.values,al.seg.values; pm=np.full((len(al),2),np.nan); nb=np.full((len(al),2),np.nan)
for i,js in enumerate(T.query_ball_point(P,200)):
    j=np.array(js); far=np.hypot(*(P[j]-P[i]).T); a=j[(far<100)&(np.abs(day[j]-day[i])>60)&(fm[j]!=fm[i])]
    if len(a)>=5 and len(set(fm[a]))>=2: pm[i]=Rv[a].mean(0)
    b=j[(np.abs(day[j]-day[i])<=2)&(sg[j]!=sg[i])]
    if len(b): nb[i]=Rv[b].mean(0)
al[["px","py"]],al[["nx","ny"]]=pm,nb
for i,(l,_) in enumerate(W):
    for dn,m in (("under 2000 m",al.h<2000),("over 2000 m",al.h>=2000)):
        e=al[(al.w==i)&m].reset_index(drop=True); print(f"\n{l}, {dn}: {len(e)} starts, {e.fam.nunique()} families; departure rms {np.sqrt((e.rx**2+e.ry**2).mean()):.0f} km per 10 days")
        print("  same berg, days apart: "+"; ".join(f"{L}: {lag(e,[L])}" for L in (10,20,30,40,60))); print("  20 and 30 together:",lag(e,[20,30]),flush=True)
        r,p,n=e[["rx","ry"]].values,e[["px","py"]].values,e[["nx","ny"]].values; k=np.isfinite(p[:,0]); q=np.isfinite(n[:,0])
        print("  place, other families' mean departure:",ci((r[k]*p[k]).sum(1),(r[k]**2).sum(1),(p[k]**2).sum(1),e.fam.values[k])[0]); print("  another berg within 200 km, same days:",ci((r[q]*n[q]).sum(1),(r[q]**2).sum(1),(n[q]**2).sum(1),e.fam.values[q])[0] if q.any() else "none")
        s=(r[k]*p[k]).sum()/(p[k]**2).sum(); e[["qx","qy"]]=np.where(k[:,None],r-s*np.nan_to_num(p),np.nan); e["ox"],e["oy"]=np.where(k,e.rx,np.nan),np.where(k,e.ry,np.nan); print(f"  20-30 d where a place mean exists: {lag(e,[20,30],('ox','oy'))}; after taking the place out (factor {s:.2f}): {lag(e,[20,30],('qx','qy'))}",flush=True)
