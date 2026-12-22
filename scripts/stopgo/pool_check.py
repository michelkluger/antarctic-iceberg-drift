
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

def cov(c,y):
    r=y-c.mean(1); q=c-c.mean(1,keepdims=True); C=np.einsum("nki,nkj->nij",q,q)/(c.shape[1]-1)+1e-6*np.eye(2); return np.mean(np.einsum("ni,ni->n",r,np.linalg.solve(C,r[...,None])[...,0])<=4.605)
for h in ("_d7","","_d90"):
  for w in "BAC":
    z=L(w,f"{w}_mtc10_v4{h}_past"); T=dict(np.load(f"C:/Users/miche/iceberg-drift/out/forces/detail_x_B_mc_treesplushistcloud_past{h}.npz",allow_pickle=True)) if w=="B" else L(w,f"mc_treesplushist_past{h}"); assert np.allclose(z["x0"],T["x0"]) and np.allclose(z["xe"],T["xe"])
    if w=="B": print("B rerun vs saved trees points, max diff km",round(float(np.abs(T["mu"]-L("B",f"mc_treesplushist_past{h}")["mu"]).max()),3))
    k=~z["gpast"].astype(bool); f=fam(z)[k]; y=z["xe"][k]; c=z["cl"][k].astype(float); t=T["cl"][k].astype(float); P=np.concatenate([c[:,::2],t[:,::2]],1); assert P.shape[1]==300
    u=np.full(c.shape[:2],1/300); e=lambda q:np.hypot(*(y-gm(q,u)).T); a,b,m=esu(c,y),esu(t,y),esu(P,y); ea,eb,em=e(c),np.hypot(*(y-T["mu"][k]).T),e(P)
    g=c.mean(1,keepdims=True); ctl=esu(g+1.2*(c-g),y)
    print(w,h or "_d30",f"n={k.sum()} families={len(set(f))} energy SFI {a.mean():.2f} trees {b.mean():.2f} POOL {m.mean():.2f} ({m.mean()/a.mean()-1:+.1%}) | pool-SFI {cim(m-a,f)} pool-trees {cim(m-b,f)} | control: SFI x1.2 wider {ctl.mean():.2f}")
    print("      mean miss",f"{ea.mean():.1f}/{eb.mean():.1f}/{em.mean():.1f} pool-SFI {cim(em-ea,f)} pool-trees {cim(em-eb,f)} | median {np.median(ea):.1f}/{np.median(eb):.1f}/{np.median(em):.1f} | in 90% area {cov(c,y):.0%}/{cov(t,y):.0%}/{cov(P,y):.0%}")
