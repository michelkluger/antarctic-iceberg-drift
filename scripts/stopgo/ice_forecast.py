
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
def boot(num,den,f,n=1000):
    rng=np.random.default_rng(0); u,i=np.unique(f.astype(str),return_inverse=True); a,b=np.bincount(i,num),np.bincount(i,den); J=rng.integers(0,len(u),(n,len(u))); r=a[J].sum(1)/np.maximum(b[J].sum(1),1e-9); return f"{num.sum()/max(den.sum(),1e-9):.2f} [{np.percentile(r,2.5):.2f},{np.percentile(r,97.5):.2f}]"

from scipy.signal import fftconvolve; from seaice import Ice; from pyproj import Transformer
W0=R+"out/forces/stopgo/"; z=np.load(R+"raw/icemotion.npz"); gx,gy,gdv,VV=z["x"],z["y"],z["day"],z["v"]; D0,nT=gdv[0],len(gdv); TL=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True)
o=np.arange(-4,5)*75.; rr_=np.hypot(*np.meshgrid(o,o)); K=((rr_>100)&(rr_<=250)).astype("f4")[None]; dt=pd.Timestamp("1976-01-01")+pd.to_timedelta(gdv,"D"); GM_,GY=dt.month.values-1,dt.year.values
RG=R+"raw/icemotion_ring.npy"                                                     # every day's ice motion averaged over the 100-250 km ring; NaN with fewer than 3 cells
if not os.path.exists(RG):
    out=np.full(VV.shape,np.nan,"f2")
    for a in range(0,nT,300):
        v=VV[a:a+300].astype("f4"); ok=np.isfinite(v[...,0]); w=fftconvolve(ok.astype("f4"),K,"same",axes=(1,2))
        for c in (0,1): q=fftconvolve(np.where(ok,v[...,c],0),K,"same",axes=(1,2)); out[a:a+300,...,c]=np.where(w>2.5,q/np.maximum(w,1),np.nan)
    np.save(RG,out)
RI=np.load(RG,mmap_mode="r"); ic=Ice(R+"raw"); WY={"A":(2014,2017),"B":(2010,2013),"C":(1992,1999)}
def clim(w):                                                                      # monthly mean ring motion over years outside the test window
    y0,y1=WY[w]; s=np.zeros((12,)+RI.shape[1:],"f8"); n=np.zeros((12,)+RI.shape[1:3])
    for m in range(12):
        for i in np.array_split(np.flatnonzero((GM_==m)&((GY<y0)|(GY>y1))),8): v=RI[i].astype("f4"); ok=np.isfinite(v[...,0]); s[m]+=np.where(ok[...,None],v,0).sum(0); n[m]+=ok.sum(0)
    s/=np.maximum(n,1)[...,None]; s[n<100]=np.nan; return s
def left(w,xy,day):                                                               # leftover ice motion km/day; 0 where unknown
    X_,Y_=TL.transform(xy[:,0]*1000,xy[:,1]*1000); i,j=np.clip(np.round((gy[0]-Y_)/75).astype(int),0,143),np.clip(np.round((X_-gx[0])/75).astype(int),0,143); t=day.astype(int)-D0; ok=(t>=0)&(t<nT); t=np.clip(t,0,nT-1); r=RI[t,i,j].astype(float)-CL[w][GM_[t],i,j]; r[~ok]=np.nan; return r
CL={w:clim(w) for w in WY}; Q={}
for w in WY:
    for h in (30,90):
        q=dict(np.load(f"{W0}detail_x_{w}_{w}_m_hykg{'' if h==30 else '_d90'}.npz",allow_pickle=True)); k=~q["gpast"].astype(bool); c=q["cl"][k].astype(float); x0=q["x0"][k]; d0=q["day0"][k].astype(float); L=gm(c,np.full(c.shape[:2],1/c.shape[1]))-x0; f=fam(q).astype(str)[k]
        best=np.zeros((len(x0),2)); plc=np.zeros_like(best); seen=np.zeros(len(x0)); dn=np.zeros(len(x0)); gate=np.zeros((h,len(x0)))
        for s in range(h):
            p=x0+L*(s+.5)/h; a=left(w,p,d0+s+1); C=np.asarray(ic.at(p[:,0],p[:,1],d0+s),float)>=.86; best+=np.where(C[:,None],np.nan_to_num(a),0); b10=best.copy() if s==9 else (b10 if s>9 else None); seen+=np.isfinite(a[:,0])&C; dn+=C
            plc+=np.where(C[:,None],np.nan_to_num(left(w,p,d0+s+366)),0); gate[s]=np.asarray(ic.at(p[:,0],p[:,1],d0+s,clim=True),float)>=.86
        past={}
        for W_ in (7,30):
            u=np.stack([left(w,x0,d0-s) for s in range(W_)]); n=np.isfinite(u[...,0]).sum(0); mu=np.nan_to_num(np.nansum(u,0)/np.maximum(n,1)[:,None])*(n>=W_/2)[:,None]
            for tau in (10,30,60): past[(W_,tau)]=mu*(gate*np.exp(-(np.arange(h)+.5)/tau)[:,None]).sum(0)[:,None]
        Q[w,h]=dict(c=c,y=q["xe"][k],f=f,L=L,best=best,b10=b10,plc=plc,past=past,e=esu(c,q["xe"][k]),dense=dn>=h/2,x0=x0,d0=d0); print(w,h,"moving",len(f),f"days dense {np.mean(dn/h):.0%}, ice seen on dense days {seen.sum()/max(dn.sum(),1):.0%}, typical ice shift {np.median(np.hypot(*best[dn>0].T)):.0f} km",flush=True)
B_=np.arange(0,1.01,.125)
def en(r,S): return esu(r["c"]+S[:,None],r["y"])
def show(lab,get,b):
    for h in (30,90):
        for w in WY:
            r=Q[w,h]; e=en(r,b[h]*get(r,h)); d=(e-r["e"]); k=r["dense"]; m0=np.hypot(*(r["y"]-r["x0"]-r["L"]).T); m1=np.hypot(*(r["y"]-r["x0"]-r["L"]-b[h]*get(r,h)).T)
            print(f"  {lab} {h} d {w} b={b[h]:.2f}: energy {r['e'].mean():.2f} change {cim(d,r['f'])} = {d.mean()/r['e'].mean():+.1%} | mostly dense ice n {k.sum()}: {cim(d[k],r['f'][k]) if k.sum()>50 else '-'} = {d[k].mean()/r['e'][k].mean():+.1%} | median miss {np.median(m0):.0f}->{np.median(m1):.0f}",flush=True)
def pick(get): return {h:B_[np.argmin([en(Q["A",h],b*get(Q["A",h],h)).mean() for b in B_])] for h in (30,90)}
g_=lambda r,h: r["best"]; bb=pick(g_); print("BEST CASE (real ice motion, not a forecast)"); show("best",g_,bb); print("PLACEBO next year's ice, same b"); show("placebo",lambda r,h:r["plc"],bb)
g10=lambda r,h: r["b10"]; print("REAL ICE FOR THE FIRST 10 DAYS ONLY"); show("10d",g10,pick(g10))
ch={}
for h in (30,90): ch[h]=min(((en(Q["A",h],b*Q["A",h]["past"][k]).mean(),k,b) for k in Q["A",h]["past"] for b in B_),key=lambda q:q[0])
print("PAST ONLY, picked on A:",{h:(q[1],q[2]) for h,q in ch.items()}); show("past",lambda r,h:r["past"][ch[h][1]],{h:ch[h][2] for h in ch})
from numpy import savez; savez(W0+"ice_shift.npz",**{f"{w}{h}_{k}":Q[w,h][k] for w,h in Q for k in ("best","x0","d0","dense")})
