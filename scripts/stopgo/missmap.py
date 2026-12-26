"""Can the shared part of the 30-day miss be fixed? Kriging of past misses (place + fading place + own berg), then shift moving bergs' clouds. Rule in PREREG.md.
usage: missmap.py [tp=hykg|tp=v14] [base=mtc10] [frozen] A B C   (base=mtc10: shift the older model whose training misses are used, with the parameters already fitted)"""
import sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize
R="C:/Users/miche/iceberg-drift/out/forces/"; EPOCH=pd.Timestamp("1976-01-01"); H=30; KNN=150
fxa=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); FAM=fxa.groupby("seg").family.first()
fx=fxa                                    # starts=past runs index all fixes, stuck ones too
def past_move(seg,day,x):
    b=fxa[["seg","day","x","y"]].copy(); b["day"]=b["day"].astype("int64")+30; b["seg"]=b.seg.astype(str)
    q=pd.DataFrame(dict(seg=np.asarray(seg).astype(str),day=np.asarray(day).astype("int64"),i=range(len(day)))).sort_values("day")
    m=pd.merge_asof(q,b.sort_values("day"),on="day",by="seg",direction="backward",tolerance=3).sort_values("i"); return np.hypot(*(x-m[["x","y"]].values).T)
def kern(p,D,T,S):                       # p: log L1, log L2, log T2, log T3, log a1, a2, a3 (noise 1)
    L1,L2,T2,T3,a1,a2,a3=np.exp(p); return a1*np.exp(-D/L1)+a2*np.exp(-D/L2-T/T2)+a3*S*np.exp(-T/T3)
def predict(p,P,Q,elig,sc,chunk=100):    # P past obs, Q queries: dict(x,t,s id,z); elig (nq,np)
    out=np.zeros((len(Q["t"]),2))
    for c in range(0,len(out),chunk):
        j=slice(c,c+chunk); D=np.hypot(Q["x"][j][:,None,0]-P["x"][None,:,0],Q["x"][j][:,None,1]-P["x"][None,:,1]); T=np.abs(Q["t"][j][:,None]-P["t"][None]); S=Q["s"][j][:,None]==P["s"][None]
        k=np.where(elig[j],kern(p,D,T,S),0.); n=min(KNN,k.shape[1]); ix=np.argpartition(-k,n-1,1)[:,:n]; kq=np.take_along_axis(k,ix,1); X,t,s,z=P["x"][ix],P["t"][ix],P["s"][ix],P["z"][ix]
        K=kern(p,np.hypot(X[:,:,None,0]-X[:,None,:,0],X[:,:,None,1]-X[:,None,:,1]),np.abs(t[:,:,None]-t[:,None]),s[:,:,None]==s[:,None]); ok=kq>0; K=K*(ok[:,:,None]&ok[:,None])+np.eye(n)*np.where(ok,1.,1.)[:,:,None]
        out[j]=np.einsum("ni,nij->nj",kq,np.linalg.solve(K,z*ok[...,None]))
    return out*sc[:,None]
def es(c,y):
    b=np.array([np.hypot(u[:,None,0]-u[None,:,0],u[:,None,1]-u[None,:,1]).mean() for u in c]); return np.hypot(*(c-y[:,None]).transpose(2,0,1)).mean(1)-.5*b
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it):
        q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
def cip(a,b,f,fn,n=2000):
    r=np.random.default_rng(0); u,iv=np.unique(f,return_inverse=True); ix=[np.flatnonzero(iv==i) for i in range(len(u))]; v=[fn(a[j],b[j]) for j in (np.concatenate([ix[i] for i in r.integers(0,len(u),len(u))]) for _ in range(n))]; return "%+.1f [%+.1f, %+.1f]"%(fn(a,b),*np.percentile(v,[2.5,97.5]))
def main(w):
    tp=np.load(f"{R}stopgo/trainpred_{w}_{w}_m_{MOD}_tp.npz" if HY else f"{R}trainpred_{w}_{w}_mtc10_tp.npz",allow_pickle=True); a=tp["a"].astype(int); assert (fx.seg.values[a].astype(str)==tp["seg"].astype(str)).all()
    x0=fx[["x","y"]].values[a]; t=fx.day.values[a].astype(float); sg=tp["seg"].astype(str); mv=past_move(sg,t,x0)>=15; yr=(EPOCH+pd.to_timedelta(t,"D")).year.values
    keep=mv&(np.random.default_rng(0).random(len(a))<(1 if HY else 1/3)); x0,t,sg,yr,mu,xe=(v[keep] for v in (x0,t,sg,yr,tp["mu"],tp["xe"])); u=xe-mu; go=np.hypot(*(mu-x0).T)
    A_=np.c_[np.ones(len(u)),go**2]; c=np.maximum(np.linalg.lstsq(A_/(500+go**2)[:,None],(u**2).sum(1)/(500+go**2),rcond=None)[0],[50,.01]); size=lambda g:np.sqrt(c[0]+c[1]*g**2)
    ids={s:i for i,s in enumerate(np.unique(sg))}; T_=dict(x=x0,t=t,s=np.array([ids[s] for s in sg]),z=u/size(go)[:,None])
    last=yr>yr.max()-5; qi=np.flatnonzero(last); qi=np.random.default_rng(1).permutation(qi)[:500]; Q=dict(x=x0[qi],t=t[qi],s=T_["s"][qi]); el=T_["t"][None]+H<=Q["t"][:,None]; sc=size(go[qi]); base=np.hypot(*u[qi].T).mean()
    obj=lambda p: np.hypot(*(u[qi]-predict(p,T_,Q,el,sc)).T).mean()+.02*((p-p0)**2).sum()
    out={}; p0=np.log([150,150,90,90,.1,.2,.2])
    print(f"## {w}: {len(t)} past misses to {yr.max()}, tuned on {len(qi)} starts {yr.max()-4}-{yr.max()}: mean miss {base:.1f} km",flush=True)
    r=None if BASE or FRZ else minimize(obj,p0,method="Nelder-Mead",options=dict(maxfev=140,initial_simplex=np.vstack([p0]+[p0+.7*np.eye(7)[i] for i in range(7)]))); p=np.load(f"{R}stopgo/missmap1_{w}.npz")["p"] if BASE else np.load(f"{R}stopgo/missmap2_{w}.npz")["p"] if FRZ else r.x
    print("  fitted: place reach %.0f km, fading reach %.0f km for %.0f d, own berg %.0f d; weights %.2f %.2f %.2f"%tuple(np.exp(p)),f"| tuning years: miss {base:.1f} -> {np.hypot(*(u[qi]-predict(p,T_,Q,el,sc)).T).mean():.1f} km",flush=True)
    z=dict(np.load(f"{R}detail_x_{w}_{w}_mtc10_v4_past.npz" if BASE else f"{R}stopgo/detail_x_{w}_{w}_m_{MOD if HY else 'hykg'}.npz",allow_pickle=True)); k0=~z["gpast"].astype(bool); X=z["x0"][k0]; day=z["day0"][k0].astype(float); S=z["seg"][k0].astype(str); C=z["cl"][k0].astype(float); y=z["xe"][k0]; f=FAM.reindex(z["seg"][k0]).fillna("?").to_numpy(object).astype(str)
    M=C.mean(1); g=np.hypot(*(M-X).T); ss=size(g); nid=np.array([ids.setdefault(s,len(ids)) for s in S]); P=dict(x=np.r_[T_["x"],X],t=np.r_[T_["t"],day],s=np.r_[T_["s"],nid],z=np.r_[T_["z"],(y-M)/ss[:,None]]); QQ=dict(x=X,t=day,s=nid)
    E=np.c_[(T_["t"][None]+H<=day[:,None]) if w!="C" else (T_["t"][None]>=day[:,None]+365), day[None]+H<=day[:,None]]
    e0=es(C,y); m0=np.hypot(*(y-gm(C)).T); print(f"  test n={len(y)} energy {e0.mean():.2f} median miss {np.median(m0):.1f}")
    for nm,mask in (("all parts",[0,0,0]),("place only",[0,1,1]),("own berg only",[1,1,0])):
        q=p.copy(); q[4:]=np.where(np.array(mask,bool),-30,q[4:]); sh=predict(q,P,QQ,E,ss); assert np.isfinite(sh).all(); C1=C+sh[:,None]; e1=es(C1,y); m1=np.hypot(*(y-gm(C1)).T)
        print(f"  {nm:14s} energy % {cip(e0,e1,f,lambda a,b:100*(b.mean()/a.mean()-1))} | median miss {np.median(m1):.1f} km, change {cip(m0,m1,f,lambda a,b:np.median(b)-np.median(a))} | rms miss change % {cip(m0,m1,f,lambda a,b:100*((b**2).mean()**.5/(a**2).mean()**.5-1))} | typical shift {np.median(np.hypot(*sh.T)):.1f} km",flush=True)
        out[nm]=sh
    if MOD=="v14":                          # wrong-place control: the same past misses turned 180 degrees about the pole
        q=p.copy(); q[5:]=-30; sh=predict(q,P|dict(x=-P["x"],z=-P["z"]),QQ,E,ss); assert np.isfinite(sh).all(); e1=es(C+sh[:,None],y); out["turned"]=sh
        print(f"  {'turned 180 deg':14s} energy % {cip(e0,e1,f,lambda a,b:100*(b.mean()/a.mean()-1))}",flush=True)
    if not BASE: np.savez(f"{R}stopgo/missmap{'_v14' if MOD=='v14' else 2 if HY else 1}_{w}.npz",p=p,c=c,k0=k0,**{k.replace(" ","_"):v for k,v in out.items()})
if __name__=="__main__":
    BASE="base=mtc10" in sys.argv; HY=any(a.startswith("tp=") for a in sys.argv); FRZ="frozen" in sys.argv; MOD=next((a[3:] for a in sys.argv if a.startswith("tp=")),"hykg")
    for w in sys.argv[1:]:
        if "=" not in w and w!="frozen": main(w)
