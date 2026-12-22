"""Screen: which known push (current, wind, ice motion, slope) explains the repeated 30-day misses of hykg? Rule in PREREG.md."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from missmap import R,fxa,past_move,es,gm
from missmap90 import boot,en,md,fam
from currents import Currents; from wind import Wind; from seaice import Ice; from bathy import grid_at
RAW="C:/Users/miche/iceberg-drift/raw"; EP=pd.Timestamp("1976-01-01")
Bz=np.load(RAW+"/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}; cur=Currents(RAW,fill=True); wd=Wind(RAW,"era5"); ice=Ice(RAW)
yrs=(EP+pd.to_timedelta(wd.day,"D")).year.values; WU=np.stack([[wd.u[(wd.month==m)&(yrs<=2009)].mean(0),wd.v[(wd.month==m)&(yrs<=2009)].mean(0)] for m in range(12)])
z=np.load(RAW+"/icemotion.npz"); ix,iy,im=z["x"],z["y"],(EP+pd.to_timedelta(z["day"],"D")).month.values; V=z["v"]; IM=np.stack([np.nan_to_num(np.nanmean(V[im==m+1].astype("f4"),0)) for m in range(12)]); sc=1. if abs(ix).max()>1000 else 1000.
print("ice-motion grid",ix[:2],"median speed",np.median(np.hypot(*IM[6].reshape(-1,2).T)[np.hypot(*IM[6].reshape(-1,2).T)>0]).round(2),flush=True)
def month(d): return (EP+pd.to_timedelta(np.asarray(d),"D")).month.values
def feats(x,mu,day):
    p=(x+mu)/2; m=month(day+15); n=len(p); C=np.zeros((n,2)); W=np.zeros((n,2)); I=np.zeros((n,2))
    for k in range(1,13):
        q=m==k
        if q.any():
            C[q]=cur._bil(*cur.clim[k],p[q,0],p[q,1]); W[q]=wd._bil(WU[k-1][0][None],WU[k-1][1][None],p[q,0],p[q,1],np.zeros(q.sum(),int))
            I[q]=IM[k-1][np.abs(iy[:,None]-p[q,1][None]).argmin(0),np.abs(ix[:,None]-p[q,0][None]).argmin(0)]
    c=np.nan_to_num(ice.at(p[:,0],p[:,1],np.asarray(day).astype(int)-30)); e=15.; h=lambda dx,dy: grid_at(np,G,"hs",p+np.array([dx,dy])); s=np.c_[h(e,0)-h(-e,0),h(0,e)-h(0,-e)]/(2*e); s=s/np.maximum(np.hypot(*s.T),1.)[:,None]
    dp=np.clip(grid_at(np,G,"hs",p),0,None); return {"GLORYS current":C,"wind":W,"ice motion x cover":I*c[:,None],"slope, shallow":s*np.exp(-dp/1000)[:,None],"slope, deep":s*(1-np.exp(-dp/1000))[:,None],"forecast move":mu-x}
rot=lambda v: np.c_[-v[:,1],v[:,0]]
def fit(vs,u,s):                         # strength and turning of each push: u ~ sum a v + b rot(v)
    A=np.concatenate([np.stack([v,rot(v)],-1) for v in vs],-1); w=1/s; X=(A*w[:,None,None]).reshape(-1,A.shape[-1]); y=(u*w[:,None]).ravel(); b=np.linalg.lstsq(X,y,rcond=None)[0]
    for _ in range(25 if ROB else 0):         # least total distance instead of least squares: a few huge misses no longer decide
        r=np.hypot(*(y-X@b).reshape(-1,2).T); q=np.repeat(1/np.sqrt(np.maximum(r,.05)),2); b=np.linalg.lstsq(X*q[:,None],y*q,rcond=None)[0]
    return b
def app(vs,b): return (np.concatenate([np.stack([v,rot(v)],-1) for v in vs],-1)@b)
RES={}; ROB="robust" in sys.argv
for w,tn in (("A","trainpred_A_A_m_hykg_tp"),("B","trainpred_B_B_m_hykg_tp"),("C","trainpred_C_C_m_hykg_tp"),("F","trainpred_F_F_m_hykg")):
    tp=np.load(f"{R}stopgo/{tn}.npz",allow_pickle=True); a=tp["a"].astype(int); x0=fxa[["x","y"]].values[a]; t=fxa.day.values[a].astype(float); mv=past_move(tp["seg"].astype(str),t,x0)>=15; x0,t,mu,xe=(v[mv] for v in (x0,t,tp["mu"],tp["xe"])); u=xe-mu
    q=np.load(f"{R}stopgo/missmap2_{'C' if w=='F' else w}.npz")["c"]; size=lambda g:np.sqrt(q[0]+q[1]*g**2); ftr=feats(x0,mu,t); str_=size(np.hypot(*(mu-x0).T))
    d=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True)); k=~d["gpast"].astype(bool); X=d["x0"][k]; c=d["cl"][k].astype(float); y=d["xe"][k]; f=fam(d,k); M=c.mean(1); fte=feats(X,M,d["day0"][k].astype(float)); e0=es(c,y); uu=y-M
    for nm in list(ftr)+["all six"]:
        ks=list(ftr) if nm=="all six" else [nm]; b=fit([ftr[n] for n in ks],u,str_); sh=app([fte[n] for n in ks],b); e1=es(c+sh[:,None],y); RES.setdefault(nm,[]).append((e0,e1,f))
        o=fit([fte[nm]],uu,size(np.hypot(*(M-X).T))) if nm!="all six" else [np.nan]*2
        ang=lambda b: f"{np.hypot(b[0],b[1]):.2f} at {np.degrees(np.arctan2(b[1],b[0])):+.0f} deg"
        print(f"{w} {nm:20s} energy % {boot([(e0,e1,f)],en)} | shift {np.median(np.hypot(*sh.T)):.1f} km"+("" if nm=="all six" else f" | strength train {ang(b)}, test {ang(o)}, median push {np.median(np.hypot(*fte[nm].T)):.1f}"),flush=True)
print("== pooled over four windows"); [print(f"{nm:20s} energy % {boot(v,en)}") for nm,v in RES.items()]
