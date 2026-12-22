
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
def load(w,h):
    z=dict(np.load(f"{W0}detail_x_{w}_{w}_m_hykg{'' if h==30 else '_d90'}.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); g=gm(c,np.full(c.shape[:2],1/c.shape[1]))
    return dict(c=c,x0=z["x0"][k],y=z["xe"][k],g=g,d=z["day0"][k].astype(float),fam=fam(z)[k].astype(str),sp=np.array([np.hypot(q[:,None,0]-q[None,:,0],q[:,None,1]-q[None,:,1]).mean() for q in c]))
def en(c,sp,y): return np.hypot(*(c-y[:,None]).transpose(2,0,1)).mean(1)-.5*sp
def path(q,h,b,shift=0,tau=None):                                                 # summed anomaly along the forecast's own line, itself moved by b x the sum so far
    S=np.zeros_like(q["x0"]); st=0
    if tau: st=np.mean([anom(q["x0"],q["d"]-k) for k in range(1,8)],0)
    for k in range(h): x=q["x0"]+(q["g"]-q["x0"])*(k+.5)/h+b*S; S=S+(st*np.exp(-(k+.5)/tau) if tau else anom(x,q["d"]+k+shift))
    return S
def slope(M,r,f):
    u,i=np.unique(f,return_inverse=True); n=np.bincount(i,(M*r).sum(1)); m=np.bincount(i,(M*M).sum(1)); J=np.random.default_rng(0).integers(0,len(u),(2000,len(u))); b=n[J].sum(1)/m[J].sum(1); return f"{n.sum()/m.sum():+.2f} ({np.percentile(b,2.5):+.2f}..{np.percentile(b,97.5):+.2f}) corr {np.corrcoef(M.ravel(),r.ravel())[0,1]:+.2f}"
Q={(w,h):load(w,h) for w in "AB" for h in (30,90)}; B_=(0,.25,.5,.75,1)
def run(name,pick=None,**kw):
    out={}
    for h in (30,90):
        E={}
        for w in "AB":
            q=Q[w,h]; b0=en(q["c"],q["sp"],q["y"])
            for b in B_:
                S=path(q,h,b,**kw); ok=np.isfinite(S[:,0]); E[w,b]=(en(q["c"]+b*np.nan_to_num(S)[:,None],q["sp"],q["y"])-b0,ok,b0,S)
        k=E["A",0][1]; b=min(B_,key=lambda b:E["A",b][0][E["A",b][1]].mean()) if pick is None else pick[h]; out[h]=b; o=[]
        for w in "AB":
            q=Q[w,h]; e,ok,b0,S=E[w,b]; s0=E[w,0][3]; ok0=np.isfinite(s0[:,0]); o.append(f"{w} {100*e[ok].mean()/b0[ok].mean():+.1f}% {cim(e[ok],q['fam'][ok])} n {ok.sum()}/{len(ok)}, summed anomaly {np.hypot(*s0[ok0].T).mean():.0f} km, miss per km {slope(s0[ok0],(q['y']-q['g'])[ok0],q['fam'][ok0])}")
        print(f"{name} {h} d b={b}: "+" | ".join(o)); print("    A, B change by b: "+", ".join(f"{b}: {100*E['A',b][0][E['A',b][1]].mean()/E['A',b][2].mean():+.1f}/{100*E['B',b][0][E['B',b][1]].mean()/E['B',b][2].mean():+.1f}%" for b in B_),flush=True)
    return out
best=run("REAL currents")
one={h:max(b,.5) for h,b in best.items()}
run("PLACEBO +1 y",pick=one,shift=365); run("PLACEBO -1 y",pick=one,shift=-365)
for tau in (10,30,60): run(f"START-DAY currents, fade {tau} d",tau=tau)
