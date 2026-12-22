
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

W0="C:/Users/miche/iceberg-drift/out/forces/stopgo/"; g=np.load(W0+"GM_A.npz"); U=g["U"]; GU={"x":U[...,0],"y":U[...,1]}
X=fx[["x","y"]].values; u=np.stack([grid_at(np,GU,k,X) for k in "xy"],-1); cov=np.hypot(*u.T)>0
b=fx[["seg","day","x","y"]].copy(); b["day"]-=10; m=fx[["seg","day"]].reset_index().sort_values("day"); D=(pd.merge_asof(m,b.sort_values("day"),on="day",by="seg",direction="nearest",tolerance=1).set_index("index").sort_index()[["x","y"]].values-X)/10
yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(fx.day,"D")).dt.year.values; F_=fx.family.to_numpy(object).astype(str); dep=grid_at(np,GRID,"hs",X); from seaice import Ice; I=np.asarray(Ice(R+"raw").at(X[:,0],X[:,1],fx.day.values),float)
sp=np.hypot(*D.T); base=np.isfinite(sp)&cov&(fx.day.values%5==0)&(sp<100)
def reg(k,lab,n=2000):
    a=u[k,0]+1j*u[k,1]; v=D[k,0]+1j*D[k,1]; q,i=np.unique(F_[k],return_inverse=True); num=np.bincount(i,(np.conj(a)*v).real)+1j*np.bincount(i,(np.conj(a)*v).imag); den=np.bincount(i,abs(a)**2); rng=np.random.default_rng(0); J=rng.integers(0,len(q),(n,len(q))); s=num[J].sum(1)/den[J].sum(1); c=num.sum()/den.sum()
    print(f"{lab:38s} n={k.sum():6d} fam={len(q):3d} ratio {abs(c):.2f} [{np.percentile(abs(s),2.5):.2f},{np.percentile(abs(s),97.5):.2f}] turn {np.degrees(np.angle(c)):+.0f} [{np.percentile(np.degrees(np.angle(s)),2.5):+.0f},{np.percentile(np.degrees(np.angle(s)),97.5):+.0f}] deg; explained {1-(abs(v-c*a)**2).sum()/(abs(v)**2).sum():.0%}")
print("== direct regression of 10-day berg velocity on drifter climatology (drifters <=2013)")
mv=base&(sp>0.5); reg(mv,"all moving fixes"); reg(mv&(yr<=2013),"1978-2013"); reg(mv&(yr>=2014),"2014-26")
for a,c in ((-9999,1000),(1000,3000),(3000,9999)): reg(mv&(dep>=a)&(dep<c),f"depth {a}-{c}")
for a,c in ((0,.15),(.15,.85),(.85,1.01)): reg(mv&(I>=a)&(I<c),f"sea ice {a}-{c}")
print("\n== where/when does the current map help or hurt? moving bergs, energy current-base")
for h in (30,90):
  for w in "ABC":
    H="" if h==30 else "_d90"; gw=np.load(W0+f"GM_{w}.npz")["U"]; GG={"x":gw[...,0],"y":gw[...,1]}
    P,Q=[dict(np.load(f"{W0}detail_x_{w}_{w}_m_{t}{H}.npz",allow_pickle=True)) for t in ("b1","c1")]; k=~P["gpast"].astype(bool); f=fam(P).astype(str)[k]; y=P["xe"][k]; d=esu(Q["cl"][k].astype(float),y)-esu(P["cl"][k].astype(float),y); x=P["x0"][k]
    us=np.hypot(grid_at(np,GG,"x",x),grid_at(np,GG,"y",x)); cl=P["cl"][k].astype(float); pc=(np.hypot(grid_at(np,GG,"x",cl.reshape(-1,2)),grid_at(np,GG,"y",cl.reshape(-1,2)))>0).reshape(len(x),-1).mean(1); lon=np.degrees(np.arctan2(x[:,0],x[:,1])); Y=(pd.Timestamp("1976-01-01")+pd.to_timedelta(P["day0"][k].astype(float),"D")).year.values
    print(f"-- {w} {h} d all {cim(d,f)}")
    for n,j in (("start covered",us>0),("start uncovered",us==0),("starts uncovered, paths enter coverage",(us==0)&(pc>.2)),("starts & paths uncovered",(us==0)&(pc<=.2))):
        if j.sum()>30: print(f"     {n}: n={j.sum()} {cim(d[j],f[j])}")
    print("     sectors:"," ".join(f"{a}..{a+60}: {d[(lon>=a)&(lon<a+60)].mean():+.1f}(n{((lon>=a)&(lon<a+60)).sum()})" for a in range(-180,180,60) if ((lon>=a)&(lon<a+60)).sum()>25),"| years:"," ".join(f"{q}: {d[Y==q].mean():+.1f}" for q in np.unique(Y)))
    fs=pd.Series(d).groupby(f).agg(["sum","size"]).sort_values("sum"); print("     share of net change by family: best",[(i,round(r["sum"]/len(d),2)) for i,r in fs.head(3).iterrows()],"worst",[(i,round(r["sum"]/len(d),2)) for i,r in fs.tail(3).iterrows()])
