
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

from sklearn.inspection import permutation_importance
def cim(d,f,n=2000):                      # mean paired difference, family-block CI
    rng=np.random.default_rng(0); u,iv=np.unique(f.astype(str),return_inverse=True); s=np.bincount(iv,d); c=np.bincount(iv); J=rng.integers(0,len(u),(n,len(u))); b=s[J].sum(1)/c[J].sum(1)
    return f"{d.mean():+.2f} ({np.percentile(b,2.5):+.2f}..{np.percentile(b,97.5):+.2f})"
def esu(c,y): return es(c,np.full(c.shape[:2],1/c.shape[1]),y)
print("== what gives the simulation away")
for w in "ABC":
  for h in ("_d7","","_d90"):
    z=L(w,f"{w}_mtc10_v4{h}_past"); g=z["gpast"].astype(bool); c=z["cl"].astype(float); dr=np.hypot(*(z["xe"]-z["x0"]).T); ds=np.hypot(*(c-z["x0"][:,None]).transpose(2,0,1))
    hr=grid_at(np,GRID,"h",z["xe"]); hs=grid_at(np,GRID,"h",c.reshape(-1,2)).reshape(ds.shape)
    for st,k in (("moving",~g),("stuck",g)):
        q=[.1,.25,.5,.75,.9]
        print(w,h or "_d30",st,f"moved exactly 0: real {np.mean(dr[k]==0):.0%} sim {np.mean(ds[k]<1e-3):.0%} | <3 km: real {np.mean(dr[k]<3):.0%} sim {np.mean(ds[k]<3):.0%} | dist quantiles real {np.quantile(dr[k],q).round(1).tolist()} sim {np.quantile(ds[k],q).round(1).tolist()} | on land (h<=0) real {np.mean(hr[k]<=0):.1%} sim {np.mean(hs[k]<=0):.1%}; h<150: real {np.mean((hr[k]<150)):.1%} sim {np.mean(hs[k]<150):.1%}")
z=L("A","A_mtc10_v4_past"); C=prep(z); g=z["gpast"].astype(bool); t=L("B","B_mtc10_v4_past"); CB=prep(t); gb=t["gpast"].astype(bool)
for st in (False,True):
    m=train(z,C,g==st); k=np.flatnonzero(gb==st); X=np.r_[F(CB[k],t["x0"][k],t["xe"][k]),F(CB[k],t["x0"][k],t["cl"][k,0].astype(float))]; y=np.r_[np.ones(len(k)),np.zeros(len(k))]
    p=permutation_importance(m,X,y,scoring="roc_auc",n_repeats=5,random_state=0).importances_mean; o=np.argsort(-p)[:6]; print("adversary clues 30 d","stuck" if st else "moving",[(NM[i],round(p[i],3)) for i in o])
print("\n== fix: measurement noise on the endpoints (sd per axis picked on A by energy, checked on B, C)")
rng=np.random.default_rng(1); G={}
for h in ("_d7","","_d90"):
    z=L("A",f"A_mtc10_v4{h}_past"); g=z["gpast"].astype(bool); c=z["cl"].astype(float); n=rng.standard_normal(c.shape)
    sc={s:esu(c+s*n,z["xe"])[g].mean() for s in (0,1,2,3,4,6)}; s=min(sc,key=sc.get); print("A",h or "_d30","stuck energy by sd",{a:round(b,2) for a,b in sc.items()},"pick",s)
    for w in "BC":
        t=L(w,f"{w}_mtc10_v4{h}_past"); gg=t["gpast"].astype(bool); c=t["cl"].astype(float); n=rng.standard_normal(c.shape); d=esu(c+s*n,t["xe"])-esu(c,t["xe"]); f=fam(t)
        print("  ",w,"stuck",cim(d[gg],f[gg]),"moving",cim(d[~gg],f[~gg]))
print("\n== pooled cloud (half SFI paths + half trees paths; stuck bergs keep SFI): energy and mean miss, moving bergs")
for w in "ABC":
  for h in ("_d7","","_d90"):
    z=L(w,f"{w}_mtc10_v4{h}_past"); T=L(w,f"mc_treesplushist_past{h}"); assert np.allclose(z["x0"],T["x0"])
    k=~z["gpast"].astype(bool); f=fam(z)[k]; y=z["xe"][k]; c=z["cl"][k].astype(float); u=np.full(c.shape[:2],1/300); ps=gm(c,u); pt=T["mu"][k]; e=lambda p:np.hypot(*(y-p).T); av=(ps+pt)/2
    print(w,h or "_d30",f"mean miss SFI {e(ps).mean():.1f} trees {e(pt).mean():.1f} avg {e(av).mean():.1f} | avg-SFI {cim(e(av)-e(ps),f)} avg-trees {cim(e(av)-e(pt),f)}")
    if "cl" in T:
        ct=T["cl"][k].astype(float); a,b,m=esu(c,y),esu(ct,y),esu(np.concatenate([c[:,::2],ct[:,::2]],1),y); print("     energy",f"SFI {a.mean():.2f} trees {b.mean():.2f} pool {m.mean():.2f} | pool-SFI {cim(m-a,f)} pool-trees {cim(m-b,f)}")
