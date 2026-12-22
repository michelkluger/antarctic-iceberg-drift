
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

W0="C:/Users/miche/iceberg-drift/out/forces/stopgo/"; D=[]
Lk=fx.length_nm*1.852; LS=Lk.groupby(fx.seg).median()
for w in "ABC":
    z=dict(np.load(f"{W0}detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); x0,xe=z["x0"][k],z["xe"][k]; p=np.median(np.hypot(*(c-x0[:,None]).transpose(2,0,1)),1)
    y=np.clip(np.log(np.maximum(np.hypot(*(xe-x0).T),2)/np.maximum(p,2)),-2.5,2.5); s=z["seg"][k].astype(str)
    D.append(pd.DataFrame(dict(w=w,y=y-y.mean(),x=x0[:,0],yy=x0[:,1],d=z["day0"][k].astype(float),seg=s,fam=fam(z)[k].astype(str),L=LS.reindex(s).values)))
d=pd.concat(D,ignore_index=True); berg=fx.groupby("seg").name.first().reindex(d.seg).to_numpy(object).astype(str); Y=d.y.values; v=(Y**2).mean(); fm=d.fam.values; n=len(d); print("forecasts",n,"bergs",len(set(berg)),"families",len(set(fm)),"spread of pace (sd of log ratio)",round(v**.5,2))
u,fi=np.unique(fm,return_inverse=True); X=d[["x","yy"]].values; day=d.d.values; i,j=np.triu_indices(n,1); lag=np.abs(day[i]-day[j]); dist=np.hypot(*(X[i]-X[j]).T); same=berg[i]==berg[j]; pr=Y[i]*Y[j]
W=np.random.default_rng(0).multinomial(len(u),np.full(len(u),1/len(u)),1000).astype(float); own=np.bincount(fi,Y**2,minlength=len(u)); cnt=np.bincount(fi,minlength=len(u))
def cc(k):
    if k.sum()<60: return f"too few pairs ({k.sum()})"
    a,b=fi[i[k]],fi[j[k]]; m=np.zeros((len(u),len(u))); q=m.copy(); np.add.at(m,(a,b),pr[k]); np.add.at(q,(a,b),1.0)
    num=np.einsum("ra,ab,rb->r",W,m,W); den=np.einsum("ra,ab,rb->r",W,q,W); vb=(W@own)/(W@cnt); c=(num/np.maximum(den,1e-9)/vb)[den>0]
    return f"{pr[k].mean()/v:+.2f} [{np.percentile(c,2.5):+.2f},{np.percentile(c,97.5):+.2f}] pairs {k.sum()} bergs {len(set(berg[i[k]])|set(berg[j[k]]))}"
print("== same berg, by time apart")
for a,b in ((30,60),(60,120),(120,240),(240,365),(365,730),(730,4000)): print(f"  {a}-{b} d: {cc(same&(lag>=a)&(lag<b))}")
print("== same berg, 60-365 d apart, by distance moved between")
for a,b in ((0,200),(200,500),(500,9999)): print(f"  {a}-{b} km: {cc(same&(lag>=60)&(lag<365)&(dist>=a)&(dist<b))}")
print("== other bergs within 200 km"); 
for a,b,t in ((0,30,"same time (<30 d)"),(30,120,"30-120 d apart"),(120,365,"120-365 d"),(365,99999,">1 y (steady map error)")): print(f"  {t}: {cc(~same&(dist<200)&(lag>=a)&(lag<b))}")
print("  same time, 200-500 km:",cc(~same&(dist>=200)&(dist<500)&(lag<30)))
print("== pieces of the same parent, any place, >60 d apart:",cc(~same&(fm[i]==fm[j])&(lag>=60)&(dist>=500)))
from scipy.stats import spearmanr
g=d.assign(b=berg).groupby("b").agg(y=("y","mean"),n=("y","size"),L=("L","median")).query("n>=5").dropna(); r=spearmanr(g.y,g.L); print(f"== mean pace of a berg vs its length: rank correlation {r[0]:+.2f} (p {r[1]:.2f}), {len(g)} bergs")
