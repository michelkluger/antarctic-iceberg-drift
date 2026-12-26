"""Does the same recent motion lead to different drift in different regions, beyond v14? Flash test on saved misses. Rule in PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
from coastal import R,FAM
from missmap import es,gm,fxa
from weak_sectors import SEC,sector
rng=np.random.default_rng(0); NS=len(SEC); J=np.array([[0,-1],[1,0.]])
def back(seg,day,x,lag,tol):                                                      # move over the last lag days, scaled to that lag; nan if there is no fix that far back
    b=fxa[["seg","day","x","y"]].copy(); b["d0"]=b["day"].astype("int64"); b["day"]=b["d0"]+lag; b["seg"]=b.seg.astype(str)
    q=pd.DataFrame(dict(seg=np.asarray(seg).astype(str),day=np.asarray(day).astype("int64"),i=range(len(day)))).sort_values("day")
    m=pd.merge_asof(q,b.sort_values("day"),on="day",by="seg",direction="backward",tolerance=tol).sort_values("i"); return (x-m[["x","y"]].values)*(lag/(np.asarray(day)-m.d0.values))[:,None]
def feats(seg,day,x):
    p,q=back(seg,day,x,30,3),back(seg,day,x,5,3)*6; ok=np.isfinite(p).all(1)&(np.hypot(*np.nan_to_num(p).T)>=15); q=np.where(np.isfinite(q),q,p); return np.stack([p,p@J.T,q,q@J.T],-1),ok   # (n, 2, 4)
def fit(X,u,w,b0=None,lam=0.):                                                    # weighted least squares; lam pulls towards b0, in units of the median information
    G=np.einsum("n,nka,nkb->ab",w,X,X); g=np.einsum("n,nka,nk->a",w,X,u)
    if b0 is None: return np.linalg.solve(G,g)
    P=lam*np.diag(np.diag(G)+1e-9*np.trace(G)); return np.linalg.solve(G+P,g+P@b0)
LAM=.25; O={}; B={}
for w in "ABCF":
    s="C" if w=="F" else w; tp=np.load(f"{R}stopgo/trainpred_{s}_{s}_m_v14_tp.npz",allow_pickle=True); a=tp["a"].astype(int); assert (fxa.seg.values[a].astype(str)==tp["seg"].astype(str)).all()
    x0=fxa[["x","y"]].values[a]; X,ok=feats(tp["seg"],fxa.day.values[a],x0); u=tp["xe"]-tp["mu"]; X,u,x0,mu=X[ok],u[ok],x0[ok],tp["mu"][ok]; wt=1/(2500+(X[:,:,0]**2).sum(1)+((mu-x0)**2).sum(1)); k=sector(x0)
    bc=fit(X,u,wt); br=np.array([fit(X[k==j],u[k==j],wt[k==j],bc,LAM) for j in range(NS)]); B[s]=(bc,br,np.bincount(k,minlength=NS))
    z=np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14.npz",allow_pickle=True); m=~z["gpast"].astype(bool); c,y,x,sg,dy=z["cl"][m].astype(float),z["xe"][m],z["x0"][m],z["seg"][m],z["day0"][m]; Q,q=feats(sg,dy,x); Q=np.where(q[:,None,None],np.nan_to_num(Q),0.); kt=sector(x)
    bl=np.zeros((len(x),4))
    for i in np.flatnonzero(q): g=wt*np.exp(-((x0-x[i])**2).sum(1)/(2*400**2)); n=g>1e-4*wt; bl[i]=fit(X[n],u[n],g[n],bc,LAM) if n.sum()>=30 else bc
    f=FAM.reindex(sg).to_numpy(object).astype(str); r=dict(f=f,w=np.full(len(x),w),k=kt,ok=q,e0=es(c,y),X=Q,u=y-c.mean(1),wt=1/(2500+(Q[:,:,0]**2).sum(1)+((c.mean(1)-x)**2).sum(1)))
    S={"common":np.tile(bc,(len(x),1)),"regional":br[kt],"smooth place":bl}|{f"swap {h}":br[(kt+h)%NS] for h in range(1,NS)}; T=np.load(f"{R}detail_x_{w}_mc_treesplushist_past.npz",allow_pickle=True)["mu"][m] if w!="F" else np.full_like(y,np.nan); mc=c.mean(1); r["t v14"]=es(c+.5*(T-mc)[:,None],y) if w!="F" else np.full(len(y),np.nan)
    for n,b in S.items():
        d=np.einsum("nka,na->nk",Q,b); r["e "+n]=es(c+d[:,None],y); r["s "+n]=np.hypot(*d.T); r["t "+n]=es(c+d[:,None]+.5*(T-mc-d)[:,None],y) if w!="F" else np.full(len(y),np.nan)
    for n,v in r.items(): O.setdefault(n,[]).append(v)
    print(f"window {w}: {len(u)} training misses, {len(y)} test forecasts, {q.sum()} with a usable past",flush=True)
O={n:np.concatenate(v) for n,v in O.items()}; O["e swapped"]=np.mean([O[f"e swap {h}"] for h in range(1,NS)],0); f=O["f"]; e0=O["e0"]
def boot(num,base,j):
    U,i=np.unique(f[j],return_inverse=True); p,s=np.bincount(i,num[j]),np.bincount(i,base[j]); I=rng.integers(0,len(U),(4000,len(U))); v=100*p[I].sum(1)/s[I].sum(1); return "%+.2f [%+.2f, %+.2f]"%(100*p.sum()/s.sum(),*np.percentile(v,[2.5,97.5]))
print("\nfitted on training misses: share of the past move added to the forecast (30 d along, 30 d left turn, 5 d along, 5 d left turn)")
for s,(bc,br,n) in B.items(): print(" fits",s,"common",bc.round(2).tolist(),"|"," ".join(f"{SEC[j]} (n={n[j]}) {br[j].round(2).tolist()}" for j in range(NS)))
print("\nenergy change in %, 30 d, moving (minus = better)"); al=f!=""; hv=np.isin(f,["B15","B09"])
for lab,j in [("ALL (the rule)",al),("without B15, B09",~hv)]+[(f"window {w}",O["w"]==w) for w in "ABCF"]+[(str(SEC[h]),O["k"]==h) for h in range(NS)]:
    print(f" {lab}: n={j.sum()}, {len(set(f[j]))} families | against v14: "+" | ".join(f"{n} {boot(O['e '+n]-e0,e0,j)}" for n in ("common","regional","smooth place","swapped"))+f" | regional minus common {boot(O['e regional']-O['e common'],e0,j)}, minus swapped {boot(O['e regional']-O['e swapped'],e0,j)}",flush=True)
U=np.unique(f); fr=lambda n:np.array([100*(O["e "+n][f==g].sum()/e0[f==g].sum()-1) for g in U]); I=rng.integers(0,len(U),(4000,len(U)))
for n in ("common","regional","smooth place"): v=fr(n); print(f" families equal, {n}: %+.2f [%+.2f, %+.2f]"%(v.mean(),*np.percentile(v[I].mean(1),[2.5,97.5])))
j=(O["k"]==NS-1)&(O["w"]!="F"); print("\ntrees' edge north of 60S (A, B, C): on v14",boot(O["t v14"]-e0,e0,j),"| on regional",boot(O["t regional"]-O["e regional"],e0,j),"| on smooth place",boot(O["t smooth place"]-O["e smooth place"],e0,j))
print("\nmeasured directly on the test misses (30 d along, 30 d left turn, 5 d along, 5 d left turn), family intervals")
for h in list(range(NS))+[None]:
    j=np.flatnonzero(O["ok"]&((O["k"]==h) if h is not None else True)); U,i=np.unique(f[j],return_inverse=True); X,u,wt=O["X"][j],O["u"][j],O["wt"][j]
    G=np.zeros((len(U),4,4)); g=np.zeros((len(U),4)); np.add.at(G,i,np.einsum("n,nka,nkb->nab",wt,X,X)); np.add.at(g,i,np.einsum("n,nka,nk->na",wt,X,u)); I=rng.integers(0,len(U),(3000,len(U))); bb=np.linalg.solve(G[I].sum(1)+1e-9*np.eye(4),g[I].sum(1)[...,None])[...,0]; b=np.linalg.solve(G.sum(0),g.sum(0)); lo,hi=np.percentile(bb,[2.5,97.5],axis=0)
    print(f" {SEC[h] if h is not None else 'all':24s} n={len(j)}, {len(U)} families: "+"  ".join(f"{b[q]:+.2f} [{lo[q]:+.2f}, {hi[q]:+.2f}]" for q in range(4)))
