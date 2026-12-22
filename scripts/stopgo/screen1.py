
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
print("\n== 1. shared miss, 30 d, moving bergs")
for w in "ABC":
    z=L(w,f"{w}_mtc10_v4_past_gm"); m=~z["gpast"].astype(bool); r=(z["xe"]-z["mu"])[m]; x=z["x0"][m]; d=z["day0"][m].astype(float); f=fam(z)[m]; s=z["seg"][m]
    q=np.minimum(1,150/np.maximum(np.hypot(*r.T),1e-9))[:,None]*r   # clip giant misses at 150 km
    v=(q**2).sum(1).mean()
    D=np.hypot(x[:,None,0]-x[None,:,0],x[:,None,1]-x[None,:,1]); dt=d[:,None]-d[None,:]; dot=q@q.T; same=f[:,None]==f[None,:]
    for lab,T in (("same time (not usable)",np.abs(dt)<=3),("30 d earlier (usable)",np.abs(dt-30)<=5)):
        for lo,hi in ((0,150),(150,400),(400,1000)):
            k=T&~same&(D>=lo)&(D<hi)&(D>0)
            print(w,lab,f"{lo}-{hi} km: corr {dot[k].mean()/v if k.any() else np.nan:+.2f} n={k.sum()} starts with a neighbour {k.any(1).mean():.0%}")
    k=(np.abs(dt-30)<=5)&(s[:,None]==s[None,:]); print(w,f"own miss 30 d earlier: corr {dot[k].mean()/v:+.2f} n={k.sum()}")
print("\n== 2. blends, 30 d")
for w in "AC":
    S=L(w,f"{w}_mtc10_v4_past_gm"); gp=S["gpast"].astype(bool); f=fam(S); M={k:L(w,f"mc_{k}plushist_past") for k in ("trees","lgbm","xgb","catboost")}
    assert all(np.allclose(M[k]["x0"],S["x0"]) for k in M)
    e=lambda p:np.hypot(*(S["xe"]-p).T); boost=np.mean([M[k]["mu"] for k in M],0)
    c={"4 boosters":boost,"SFI+4 boosters 50/50":(boost+S["mu"])/2,"5-way mean":np.mean([M[k]["mu"] for k in M]+[S["mu"]],0),"median of 5":np.median([M[k]["mu"] for k in M]+[S["mu"]],0)}
    c["moving: 50/50, stuck: SFI"]=np.where(gp[:,None],S["mu"],c["SFI+4 boosters 50/50"])
    for n,p in c.items(): print(w,f"{n:27s} moving vs SFI {ci(S['err'][~gp],e(p)[~gp],f[~gp])} | vs trees {ci(M['trees']['err'][~gp],e(p)[~gp],f[~gp])} | stuck med {np.median(e(p)[gp]):.1f} mean all {e(p).mean():.1f} (SFI {S['err'].mean():.1f}, trees {M['trees']['err'].mean():.1f})")
print("\n== 3. adversary")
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
for h in ("_d7","","_d90"):
    Z={w:L(w,f"{w}_mtc10_v4{h}_past") for w in "ABC"}; CX={w:prep(Z[w]) for w in Z}
    for a,bs in (("A","BC"),("B","AC")):
        z=Z[a]; ga=z["gpast"].astype(bool); mods={g:train(z,CX[a],ga==g) for g in (False,True)}
        for b in bs:
            t=Z[b]; g=t["gpast"].astype(bool); c=t["cl"].astype(float); N=len(c); w=np.zeros((N,300)); pr=np.zeros(N)
            for st in (False,True):
                k=np.flatnonzero(g==st); P=mods[st].predict_proba(F(np.repeat(CX[b][k],300,0),np.repeat(t["x0"][k],300,0),c[k].reshape(-1,2)))[:,1].reshape(-1,300)
                w[k]=np.clip(P/(1-P),.05,20); pr[k]=mods[st].predict_proba(F(CX[b][k],t["x0"][k],t["xe"][k]))[:,1]
                auc=roc_auc_score(np.r_[np.ones(len(k)),np.zeros(P.size)],np.r_[pr[k],P.ravel()]); print(f"h{h or '_d30'} train {a} test {b} {'stuck' if st else 'moving'} AUC {auc:.3f}")
            w/=w.sum(1,keepdims=True); u=np.full((N,300),1/300); e0=np.hypot(*(t["xe"]-gm(c,u)).T); e1=np.hypot(*(t["xe"]-gm(c,w)).T); s0,s1=es(c,u,t["xe"]),es(c,w,t["xe"]); f=fam(t)
            for lab,k in (("moving",~g),("stuck",g)):
                print(f"   {lab}: median {ci(e0[k],e1[k],f[k])} energy {s0[k].mean():.2f}->{s1[k].mean():.2f}  ESS {np.mean(1/(w[k]**2).sum(1)):.0f}")
