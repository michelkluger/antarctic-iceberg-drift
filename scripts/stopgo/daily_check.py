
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

import glob, os; from pyproj import Transformer
W0="C:/Users/miche/iceberg-drift/out/forces/stopgo/"; RAWC="C:/Users/miche/iceberg-drift/raw/currents_daily/"; LL=Transformer.from_crs(3031,4326,always_xy=True); KM=86.4          # m/s -> km/day
ax=np.load(RAWC+"2010_2017_axes.npz"); day,lat,lon=ax["day"],ax["lat"],ax["lon"]; D0=day[0]; UV=np.load(RAWC+"2010_2017.npy",mmap_mode="r"); assert len(set(open(RAWC+"2010_2017_done.txt").read().split()))==45
bad=UV[0,...,0]==-32768; MEAN=np.concatenate([UV[:,:,j:j+96].astype("f4").mean(0) for j in range(0,len(lon),96)],1); MEAN[bad]=0      # land: no anomaly
def dev(t,I,J): r=UV[t,I,J]-MEAN[I,J]; r[bad[I,J]]=0; return r
def anom(xy,d):                                                                  # anomaly (km/day, x/y) at points xy (n,2) on days d (n,), bilinear
    xy=np.nan_to_num(xy)                                                         # paths already past the data stay NaN through the sum
    lo,la=LL.transform(xy[:,0]*1000,xy[:,1]*1000); a=np.clip((la-lat[0])/.25,0,len(lat)-1.001); o=((lo-lon[0])/.25)%len(lon); i,j=a.astype(int),o.astype(int); fa,fo=a-i,o-j; t=(d-D0).astype(int); ok=(t>=0)&(t<len(day)); t=np.clip(t,0,len(day)-1); r=0
    for di,wi in ((0,1-fa),(1,fa)):
        for dj,wj in ((0,1-fo),(1,fo)): I,J=i+di,(j+dj)%len(lon); r=r+(wi*wj)[:,None]*dev(t,I,J)
    r=r/1000*KM; L=np.radians(lo); out=np.stack([r[:,0]*np.cos(L)+r[:,1]*np.sin(L),-r[:,0]*np.sin(L)+r[:,1]*np.cos(L)],-1); out[~ok]=np.nan; return out
# rotation self-check: at lon 0 east is +x and north is towards larger y; at lon 90 E east is -y and north is +x
for lo_,e,n in ((0,(1,0),(0,1)),(90,(0,-1),(1,0))):
    q=Transformer.from_crs(4326,3031,always_xy=True).transform([lo_,lo_+.01,lo_],[-65,-65,-64.99]); L=np.radians(lo_)
    for k,(u,v),want in ((1,(1,0),e),(2,(0,1),n)): g=np.array([q[0][k]-q[0][0],q[1][k]-q[1][0]]); g/=np.hypot(*g); assert np.allclose(g,want,atol=.01) and np.allclose((u*np.cos(L)+v*np.sin(L),-u*np.sin(L)+v*np.cos(L)),want,atol=1e-9)

def field(xy,d,which):                                                            # km/day x/y: anomaly, or the 2010-2017 mean
    a=anom(xy,d)
    if which=="anom": return a
    global MEAN; keep=MEAN; MEAN=np.zeros_like(keep); t=anom(xy,d); MEAN=keep; return t-a
def rep_(n,U,V,g):
    k=np.isfinite(U).all(1)&np.isfinite(V).all(1); U,V,g=U[k],V[k],g[k]; u,i=np.unique(g,return_inverse=True); a=np.bincount(i,(U*V).sum(1)); b=np.bincount(i,(U*U).sum(1)); J=np.random.default_rng(0).integers(0,len(u),(1000,len(u))); s=a[J].sum(1)/b[J].sum(1)
    print(f"  {n}: n {len(U)}, groups {len(u)}, slope {a.sum()/b.sum():+.2f} ({np.percentile(s,2.5):+.2f}..{np.percentile(s,97.5):+.2f}), corr {np.corrcoef(U.ravel(),V.ravel())[0,1]:+.2f}",flush=True)
b=fx[~fx.grounded].copy(); b["seg"]=b.seg.astype(str); b=b[(b.day>=D0)&(b.day<=day[-1])]
j=b[["seg","day","x","y"]].copy(); j["day"]-=10; m=b[["seg","day","x","y","family"]].merge(j,on=["seg","day"],suffixes=("","2")); P,E,t=m[["x","y"]].values,m[["x2","y2"]].values,m.day.values.astype(float)
A=0; M=0
for k in range(10): q=P+(E-P)*(k+.5)/10; A=A+anom(q,t+k); M=M+field(q,t+k,"mean")
V=E-P; g=m.family.astype(str).values; dep=grid_at(np,GRID,"hs",P); print("BERGS, 10-day moves along the real path, 2010-2017"); rep_("mean current",M,V,g); rep_("anomaly, all",A,V,g); rep_("anomaly, after taking out the mean current",A,V-M,g)
for n,k in (("under 1000 m",dep<1000),("1000-3000 m",(dep>=1000)&(dep<3000)),("over 3000 m",dep>=3000)): rep_("  anomaly, "+n,A[k],(V-M)[k],g[k])
lat_=LL.transform(P[:,0]*1000,P[:,1]*1000)[1]
for n,k in (("south of 65S",lat_<-65),("60-65S",(lat_>=-65)&(lat_<-60)),("north of 60S",lat_>=-60)): rep_("  anomaly, "+n,A[k],(V-M)[k],g[k])
d=pd.read_parquet("C:/Users/miche/iceberg-drift/raw/drifters/gdp_daily_s50.parquet"); d=d[d.drogue.values].copy(); d["day"]=(d.time.dt.tz_localize(None).dt.normalize()-pd.Timestamp("1976-01-01")).dt.days; d=d[(d.day>=D0)&(d.day<=day[-1]-10)&(d.lat<-50)]
d["x"],d["y"]=(np.array(Transformer.from_crs(4326,3031,always_xy=True).transform(d.lon.values,d.lat.values))/1000); j=d[["id","day","x","y"]].copy(); j["day"]-=1; m=d.merge(j,on=["id","day"],suffixes=("","2")); m=m.sample(min(len(m),80000),random_state=0)
P,E,t=m[["x","y"]].values,m[["x2","y2"]].values,m.day.values.astype(float); q=(P+E)/2; A,M=anom(q,t),field(q,t,"mean"); V=E-P; g=m.id.astype(str).values; ok=np.hypot(*V.T)<150; A,M,V,g,la_,t=A[ok],M[ok],V[ok],g[ok],m.lat.values[ok],t[ok]; q=q[ok]
print("BUOYS (drogued, 15 m), daily moves, 2010-2017, south of 50S"); rep_("mean current",M,V,g); rep_("anomaly, after taking out the mean current",A,V-M,g)
for n,k in (("50-60S",la_>=-60),("60-65S",(la_<-60)&(la_>=-65)),("south of 65S",la_<-65)): rep_("  anomaly, "+n,A[k],(V-M)[k],g[k])
for s in (-60,-5,5,60): rep_(f"  anomaly from {s:+d} days",anom(q,t+s),V-M,g)
