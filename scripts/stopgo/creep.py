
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

def rb(num,den,f,n=1000):
    rng=np.random.default_rng(0); u,i=np.unique(f,return_inverse=True); a,b=np.bincount(i,num),np.bincount(i,den); J=rng.integers(0,len(u),(n,len(u))); r=a[J].sum(1)/np.maximum(b[J].sum(1),1e-9); return f"{num.sum()/den.sum():+.3f} [{np.percentile(r,2.5):+.3f},{np.percentile(r,97.5):+.3f}]"
F0=np.load("C:/Users/miche/iceberg-drift/out/forces/fixgrid_A_A_ae_fine100.npz")["F0"]; GF={"x":F0[...,0],"y":F0[...,1]}   # map trained <=2013
z=np.load("C:/Users/miche/iceberg-drift/out/forces/exp_A_A_ae_fine100.npz",allow_pickle=True); K=len(z["CF"]); Gam=z["c"][2*K+2:2*K+6].reshape(2,2); print("friction",Gam.round(2).tolist())
X=fx[["x","y"]].values; f=np.stack([grid_at(np,GF,k,X) for k in "xy"],-1); U=-np.linalg.solve(Gam,f.T).T; print("map speed km/d quantiles",np.quantile(np.hypot(*U.T),[.1,.5,.9]).round(1))
def sh(dd):
    b=fx[["seg","day","x","y"]].copy(); b["day"]-=dd; m=fx[["seg","day"]].reset_index().sort_values("day"); return pd.merge_asof(m,b.sort_values("day"),on="day",by="seg",direction="nearest",tolerance=1).set_index("index").sort_index()[["x","y"]].values-X
D={t:sh(t) for t in (-30,1,7,15,30,60,90)}; n=lambda a:np.hypot(*a.T)
yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(fx.day,"D")).dt.year.values; fam_=fx.family.to_numpy(object).astype(str); sens=fx.sensor.to_numpy(object).astype(str); dep=grid_at(np,GRID,"hs",X); sub=fx.day.values%5==0
for lab,era in (("train <=2013, QuikSCAT+ASCAT",(yr<=2013)&np.isin(sens,["qscat","ascat"])),("2014-26 ASCAT (map never saw it)",(yr>=2014)&(sens=="ascat"))):
    print("\n##",lab)
    for st,k0 in (("stuck past 30 d and next 30 d",(n(D[-30])<15)&(n(D[30])<15)),("moving before, stops now",(n(D[-30])>=15)&(n(D[30])<15))):
        k0=k0&era&sub&(n(U)>0.5)
        ms=[]
        for t in (1,7,15,30):
            d=D[t]; k=k0&np.isfinite(d[:,0]); u=U[k]/n(U[k])[:,None]; al=(d[k]*u).sum(1); ac=d[k][:,0]*-u[:,1]+d[k][:,1]*u[:,0]
            ms.append(f"{t} d: along {rb(al,np.ones(k.sum()),fam_[k])} km, sd along {al.std():.1f} across {ac.std():.1f}")
        print(st,f"n={k0.sum()}"); print("   "+" | ".join(ms))
        k=k0&np.isfinite(D[30][:,0]); print("   creep as share of the map speed:",rb((D[30][k]*U[k]).sum(1),30*(U[k]**2).sum(1),fam_[k]),"moved exactly 0:",f"{(n(D[30][k])==0).mean():.0%}")
        for lo,hi in ((-9999,200),(200,400),(400,1000),(1000,9999)):
            j=k&(dep>=lo)&(dep<hi)
            if j.sum()>100: print(f"      depth {lo}-{hi}: share {rb((D[30][j]*U[j]).sum(1),30*(U[j]**2).sum(1),fam_[j])} n={j.sum()}")
    k=era&sub&(n(D[-30])<15)&(n(D[90])<30)&np.isfinite(D[90][:,0])&(n(U)>.5); print("long-stuck, sd per axis by lag (noise is flat, creep grows):",{t:round(float(np.sqrt((D[t][k&np.isfinite(D[t][:,0])]**2).mean())),2) for t in (1,7,15,30,60,90)})
