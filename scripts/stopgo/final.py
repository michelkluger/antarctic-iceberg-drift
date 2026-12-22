
"""Screen from saved forecasts: (1) is SFI's miss shared with nearby bergs / past miss, (2) blends, (3) adversary: classifier real-vs-simulated, used to reweight the cloud."""
import sys, numpy as np, pandas as pd, os
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from bathy import grid_at
R="C:/Users/miche/iceberg-drift/"; O=R+"out/forces/"
Bz=np.load(R+"raw/bathy/depth_3031_10km.npz"); GRID={k:Bz[k].astype(float) for k in Bz.files}; print("grid",list(GRID))
fx=pd.read_parquet(O+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True)
FAM=fx.groupby("seg").family.first()
L=lambda w,r: dict(np.load(f"{O}detail_x_{w}_{r}.npz",allow_pickle=True))
fam=lambda z: FAM.reindex(z["seg"]).fillna("?").to_numpy(object)
def ci(ea,eb,f,n=1000):
    rng=np.random.default_rng(0); u=np.unique(f); ix={k:np.flatnonzero(f==k) for k in u}; b=[]
    for _ in range(n):
        j=np.concatenate([ix[k] for k in rng.choice(u,len(u))]); b.append(np.median(eb[j])-np.median(ea[j]))
    return f"{np.median(ea):.1f}->{np.median(eb):.1f} ({np.percentile(b,2.5):+.1f}..{np.percentile(b,97.5):+.1f})"
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score
def ctx(z,dd):
    b=fx[["seg","day","x","y"]].copy(); b["day"]+=dd; q=pd.DataFrame({"seg":z["seg"].astype(str),"day":z["day0"].astype("int64"),"i":range(len(z["seg"]))}).sort_values("day"); b["day"]=b["day"].astype("int64"); b["seg"]=b.seg.astype(str)
    m=pd.merge_asof(q,b.sort_values("day"),on="day",by="seg",direction="backward",tolerance=3).sort_values("i"); return z["x0"]-m[["x","y"]].values
def prep(z):
    m=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"].astype(float),"D")).month.values; d30,d10=ctx(z,30),ctx(z,10)
    return np.c_[z["x0"],np.cos(2*np.pi*m/12),np.sin(2*np.pi*m/12),grid_at(np,GRID,"hs",z["x0"]),d30,d10,np.hypot(*d30.T),np.hypot(*d10.T)]
def F(C,x0,E):       # C (N,c) context, E (N,2) endpoint
    u=E-x0; sp=np.hypot(*u.T); r=np.maximum(C[:,10],1e-6); a=(u*C[:,7:9]).sum(1)/r; b=(u[:,0]*C[:,8]-u[:,1]*C[:,7])/r
    return np.c_[C,u,sp,a,b,grid_at(np,GRID,"h",E),grid_at(np,GRID,"hs",E)]
NM=["x","y","cos","sin","depth0","d30x","d30y","d10x","d10y","s30","s10","ux","uy","dist","along","across","depthEnd","depthEndS"]
def train(z,C,sel,K=20,seed=0):
    rng=np.random.default_rng(seed); i=np.flatnonzero(sel); j=np.repeat(i,K); p=rng.integers(0,300,len(j))
    X=np.r_[F(C[i],z["x0"][i],z["xe"][i]),F(C[j],z["x0"][j],z["cl"][j,p].astype(float))]; y=np.r_[np.ones(len(i)),np.zeros(len(j))]; W=np.r_[np.ones(len(i)),np.full(len(j),1/K)]
    return H(max_iter=120,learning_rate=0.05,max_leaf_nodes=8,min_samples_leaf=200,l2_regularization=10,random_state=0).fit(X,y,sample_weight=W)
def gm(c,w,it=40):
    m=(c*w[...,None]).sum(1)
    for _ in range(it):
        q=w/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
def es(c,w,y):
    a=(np.hypot(*(c-y[:,None]).transpose(2,0,1))*w).sum(1); b=np.array([w[n]@np.hypot(c[n,:,None,0]-c[n,None,:,0],c[n,:,None,1]-c[n,None,:,1])@w[n] for n in range(len(c))]); return a-.5*b
def cim(d,f,n=2000):                      # mean paired difference, family-block CI
    rng=np.random.default_rng(0); u,iv=np.unique(f.astype(str),return_inverse=True); s=np.bincount(iv,d); c=np.bincount(iv); J=rng.integers(0,len(u),(n,len(u))); b=s[J].sum(1)/c[J].sum(1)
    return f"{d.mean():+.2f} ({np.percentile(b,2.5):+.2f}..{np.percentile(b,97.5):+.2f})"
def esu(c,y): return es(c,np.full(c.shape[:2],1/c.shape[1]),y)

W0="C:/Users/miche/iceberg-drift/out/forces/stopgo/"
def N(w,t,h):
    if t=="b1" and h==7: return L(w,f"{w}_mtc10_v4_d7_past")
    return dict(np.load(f"{W0}detail_x_{w}_{w}_m_{t}{'' if h==30 else f'_d{h}'}.npz",allow_pickle=True))
def T(w,h):
    s="" if h==30 else f"_d{h}"; return dict(np.load(f"C:/Users/miche/iceberg-drift/out/forces/detail_x_B_mc_treesplushistcloud_past{s}.npz",allow_pickle=True)) if w=="B" else L(w,f"mc_treesplushist_past{s}")
def cov(c,y):
    r=y-c.mean(1); q=c-c.mean(1,keepdims=True); C=np.einsum("nki,nkj->nij",q,q)/(c.shape[1]-1)+1e-6*np.eye(2); return np.einsum("ni,ni->n",r,np.linalg.solve(C,r[...,None])[...,0])<=4.605
def prev(z,h,age=60):                     # index of the latest earlier forecast of the same track that ended before this start, -1 if none
    s=z["seg"].astype(str); d=z["day0"].astype(float); out=np.full(len(s),-1)
    for q in np.unique(s):
        i=np.flatnonzero(s==q); D=d[i][:,None]-d[i][None]; ok=(D>=h)&(D<=h+age); D=np.where(ok,D,np.inf); j=D.argmin(1); out[i]=np.where(ok.any(1),i[j],-1)
    assert all(d[out[i]]+h<=d[i] for i in np.flatnonzero(out>=0)); return out
YR={"A":"2014–17","B":"2010–13","C":"1992–99"}; ROWS=[]
def cip(d,f,n=2000):
    rng=np.random.default_rng(0); q,i=np.unique(f,return_inverse=True); s=np.bincount(i,d); c=np.bincount(i); J=rng.integers(0,len(q),(n,len(q))); return np.percentile(s[J].sum(1)/c[J].sum(1),[2.5,97.5])
for h in (7,30,90):
  for w in "ABC":
    b,s,t=N(w,"b1",h),N(w,"sg",h),T(w,h); assert np.allclose(b["x0"],s["x0"]) and np.allclose(b["x0"],t["x0"]); y=b["xe"]; g=b["gpast"].astype(bool); f=fam(b).astype(str); cb,cs,ct=[a["cl"].astype(float) for a in (b,s,t)]; u=np.full(cb.shape[:2],1/300)
    P={"SFI":cb,"stop-go":cs,"SFI+trees":np.where(g[:,None,None],cb,np.concatenate([cb[:,::2],ct[:,::2]],1)),"stop-go+trees":np.where(g[:,None,None],cs,np.concatenate([cs[:,::2],ct[:,::2]],1))}
    P={"stays put":np.repeat(b["x0"][:,None],300,1).astype(float),"SFI":cb,"trees":ct,**P}
    if h!=7:
        P["current map"]=N(w,"c1",h)["cl"].astype(float)
        if os.path.exists(f"{W0}detail_x_{w}_{w}_m_hy{'' if h==30 else f'_d{h}'}.npz"): P["current blended"],P["current blended + stop-go"]=[N(w,t,h)["cl"].astype(float) for t in ("hy","hyg")]
        if os.path.exists(f"{W0}detail_x_{w}_{w}_m_hykg{'' if h==30 else f'_d{h}'}.npz"):
            P["current where measured"],k2=N(w,"hyk",h)["cl"].astype(float),N(w,"hykg",h)["cl"].astype(float); P["current where measured + stop-go"]=k2
            P["current + stop-go + trees"]=np.where(g[:,None,None],k2,np.concatenate([k2[:,::2],ct[:,::2]],1))
        a_={30:.05,90:.1}[h]; j=prev(b,h); km=(~g)&(j>=0); km[km]&=~g[j[km]]      # berg memory: a picked on 2014-17 (memory.py)
        r_=y-gm(cb,u); P["berg memory"]=cb+(a_*np.where(km,1,0)[:,None]*r_[j])[:,None]
    E={k:esu(v,y) for k,v in P.items()}; M={k:np.hypot(*(y-gm(v,u)).T) for k,v in P.items()}; print(f"## {w} {h} d")
    for k in P:
        for nm,mm in (("Moving",~g),("Stuck",g)):
            d=(E[k]-E["SFI"])[mm]; e0=E["SFI"][mm].mean(); lo,hi=(0,0) if k=="SFI" else cip(d,f[mm]); ROWS.append(dict(model=k,window=w,years=YR[w],days=h,state=nm,n=int(mm.sum()),bergs=int(len(set(f[mm]))),median=round(float(np.median(M[k][mm])),1),mean=round(float(M[k][mm].mean()),1),energy=round(float(E[k][mm].mean()),2),change_pct=round(float(100*d.mean()/e0),1),lo_pct=round(float(100*lo/e0),1),hi_pct=round(float(100*hi/e0),1),in90=None if k=="stays put" else round(float(100*cov(P[k],y)[mm].mean())),verdict="reference" if k=="SFI" else "better" if hi<0 else "worse" if lo>0 else "no clear change"))
        o=[]
        for nm,m in (("moving",~g),("stuck",g)):
            o.append(f"{nm}: energy {E[k][m].mean():.2f} ({100*(E[k][m].mean()/E['SFI'][m].mean()-1):+.1f}%) {cim((E[k]-E['SFI'])[m],f[m]) if k!='SFI' else ''} mean {M[k][m].mean():.1f} med {np.median(M[k][m]):.1f} in90 {cov(P[k],y)[m].mean():.0%}")
        print(f"  {k:14s} "+" | ".join(o))
    m=~g; print("   stop-go+trees vs SFI+trees, moving:",cim((E["stop-go+trees"]-E["SFI+trees"])[m],f[m]),"| stop-go alone vs SFI mean miss:",cim((M["stop-go"]-M["SFI"])[m],f[m]))
    ds=lambda c:np.hypot(*(c[g]-b["x0"][g][:,None]).transpose(2,0,1)); r=np.hypot(*(y-b["x0"])[g].T); print(f"   stuck bergs that moved >15 km: typical distance real {np.median(r[r>15]):.0f}, SFI {np.median(ds(cb)[ds(cb)>15]):.0f}, stop-go {np.median(ds(cs)[ds(cs)>15]):.0f}; share >15 km real {np.mean(r>15):.2f}, SFI {np.mean(ds(cb)>15):.2f}, stop-go {np.mean(ds(cs)>15):.2f}")

import json; json.dump({"rows":ROWS,"meta":[{"label":"Script","value":"scripts/stopgo/final.py"}]},open(W0+"best_summary.json","w",encoding="utf-8"),indent=0,ensure_ascii=False); print(len(ROWS),"rows")
