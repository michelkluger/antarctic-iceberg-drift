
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

from scipy.signal import fftconvolve; from seaice import Ice; from wind import Wind; from pyproj import Transformer
z=np.load(R+"raw/icemotion.npz"); gx,gy,gdv,VV,FL=z["x"],z["y"],z["day"],z["v"],z["flag"]; assert (np.diff(gdv)==1).all(); D0=gdv[0]; nT=len(gdv)
TL=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True)
o=np.arange(-4,5)*75.; rr_=np.hypot(*np.meshgrid(o,o)); K={"near":(rr_<=100).astype("f4"),"ring":((rr_>100)&(rr_<=250)).astype("f4")}
b=fx[~fx.grounded].copy(); b["seg"]=b.seg.astype(str); b=b[(b.day>=D0)&(b.day<=gdv[-1]-10)&(b.day%5==0)]
j=fx[["seg","day","x","y","grounded"]].copy(); j["seg"]=j.seg.astype(str); j["day"]-=10; m=b[["seg","day","x","y","family","length_nm"]].merge(j[~j.grounded],on=["seg","day"],suffixes=("","2")).reset_index(drop=True)
P,E,t=m[["x","y"]].values,m[["x2","y2"]].values,m.day.values.astype(int); V=E-P; g=m.family.astype(str).values; dt=pd.Timestamp("1976-01-01")+pd.to_timedelta(t,"D"); mo,yr=dt.month.values,dt.year.values; N=len(m); L_=m.length_nm.values*1.852
ic=Ice(R+"raw"); C=np.asarray(ic.at(P[:,0],P[:,1],t.astype(float)),float); print("10-day moves",N,"families",len(set(g)))
def paths(k): q=P+(E-P)*(k+.5)/10; X_,Y_=TL.transform(q[:,0]*1000,q[:,1]*1000); return np.clip(np.round((gy[0]-Y_)/75).astype(int),0,143),np.clip(np.round((X_-gx[0])/75).astype(int),0,143)
IJ=[paths(k) for k in range(10)]
def ice(off=0,kind="ring",sat=False):                                            # 10-day ice displacement near the real path (km), >=7 of 10 days needed
    S=np.zeros((N,2)); n=np.zeros(N); T_=t+off; days=np.unique(np.concatenate([T_+k+1 for k in range(10)])); by={}
    for k in range(10):
        s=T_+k+1; o_=np.argsort(s,kind="stable"); u,st=np.unique(s[o_],return_index=True)
        for d,ix in zip(u,np.split(o_,st[1:])): by.setdefault(d,[]).append((k,ix))
    for d in days:
        if d<D0 or d>gdv[-1]: continue
        v=VV[d-D0].astype("f4"); ok=np.isfinite(v[...,0])&(np.isin(FL[d-D0],[20,21,22,23,30]) if sat else True); w=fftconvolve(ok.astype("f4"),K[kind],"same"); a=[fftconvolve(np.where(ok,v[...,c],0),K[kind],"same") for c in (0,1)]
        for k,ix in by[d]:
            I,J=IJ[k][0][ix],IJ[k][1][ix]; ww=w[I,J]; h=ww>2.5; ix,I,J=ix[h],I[h],J[h]; S[ix,0]+=a[0][I,J]/ww[h]; S[ix,1]+=a[1][I,J]/ww[h]; n[ix]+=1
    S[n<7]=np.nan; return S/np.maximum(n,1)[:,None]*10
half=np.isin(mo,range(4,11)).astype(int); cell=np.unique(np.c_[np.floor(P/200),half],axis=0,return_inverse=True)[1].ravel()
def anom(U):                                                                     # minus the mean of the same 200 km cell and half-year in OTHER years
    k=np.isfinite(U).all(1); r=np.full(U.shape,np.nan); ck=np.unique(np.c_[cell,yr],axis=0,return_inverse=True)[1].ravel(); A=np.zeros((cell.max()+1,2)); n=np.bincount(cell[k],minlength=len(A)).astype(float); np.add.at(A,cell[k],U[k]); a=np.zeros((ck.max()+1,2)); c=np.bincount(ck[k],minlength=len(a)).astype(float); np.add.at(a,ck[k],U[k])
    q=n[cell]-c[ck]; h=k&(q>=20); r[h]=U[h]-(A[cell[h]]-a[ck[h]])/q[h][:,None]; return r
def rep(nm,U,W,k):
    k=k&np.isfinite(U).all(1)&np.isfinite(W).all(1)
    if k.sum()<150: print(f"  {nm}: too few ({k.sum()})"); return
    U_,W_,f=U[k],W[k],g[k]; u,i=np.unique(f,return_inverse=True); T=np.stack([np.bincount(i,q) for q in ((U_*W_).sum(1),(U_**2).sum(1),(W_**2).sum(1))]); J=np.random.default_rng(0).integers(0,len(u),(1000,len(u))); s=T[:,J].sum(2); c=s[0]/np.sqrt(s[1]*s[2]); sl=s[0]/s[1]; q=T.sum(1)
    print(f"  {nm}: n {k.sum()} fam {len(u)} corr {q[0]/np.sqrt(q[1]*q[2]):+.2f} [{np.percentile(c,2.5):+.2f},{np.percentile(c,97.5):+.2f}] slope {q[0]/q[1]:+.2f} [{np.percentile(sl,2.5):+.2f},{np.percentile(sl,97.5):+.2f}]",flush=True)
U={"ring":ice(),"near":ice(kind="near"),"ring sat-only":ice(sat=True),"ring wrong year +1":ice(365),"ring wrong year -1":ice(-365)}
W=Wind(R+"raw","era5"); wd=np.mean([W.at(*(P+(E-P)*(k+.5)/10).T,t+k) for k in range(10)],0)*10*.02      # 2% of the wind, 10 days, km
wd2=np.mean([W.at(*(P+(E-P)*(k+.5)/10).T,t+k+365) for k in range(10)],0)*10*.02
print("wind years to",(pd.Timestamp("1976-01-01")+pd.Timedelta(days=int(W.day[-1]))).year)
Va=anom(V); Ua={k:anom(v) for k,v in U.items()}; Wa,Wb=anom(wd),anom(wd2); every=np.ones(N,bool)
dense,loose,open_=C>=.86,(C>=.15)&(C<.86),C<.15; win=half==1
print("RAW, ring"); [rep(n,U["ring"],V,k) for n,k in (("dense Apr-Oct",dense&win),("dense Nov-Mar",dense&~win),("loose",loose),("open <15%",open_))]; print("components dense Apr-Oct x,y",[f"{np.corrcoef(U['ring'][q,c],V[q,c])[0,1]:+.2f}" for q in [dense&win&np.isfinite(U['ring'][:,0])] for c in (0,1)])
print("LEFTOVER (local mean of other years removed)")
for u in Ua: rep(u+", dense Apr-Oct",Ua[u],Va,dense&win)
for n,k in (("dense Nov-Mar",dense&~win),("loose Apr-Oct",loose&win),("loose Nov-Mar",loose&~win),("open",open_)): rep("ring, "+n,Ua["ring"],Va,k)
for n,k in (("<20 km",L_<20),("20-40 km",(L_>=20)&(L_<40)),(">40 km",L_>=40)): rep("ring, dense Apr-Oct, "+n,Ua["ring"],Va,k&dense&win)
dep=grid_at(np,GRID,"hs",P)
for n,k in (("<1000 m",dep<1000),("1000-3000 m",(dep>=1000)&(dep<3000)),(">3000 m",dep>=3000)): rep("ring, dense Apr-Oct, "+n,Ua["ring"],Va,k&dense&win)
for n,k in (("1991-2005",yr<=2005),("2006-2020",yr>2005)): rep("ring, dense Apr-Oct, "+n,Ua["ring"],Va,k&dense&win)
print("WIND leftover (2% of wind)"); [rep(n,Wa,Va,k) for n,k in (("dense Apr-Oct",dense&win),("dense Nov-Mar",dense&~win),("loose",loose),("open",open_))]; rep("placebo wind +1 y, dense Apr-Oct",Wb,Va,dense&win)
k=dense&win&np.isfinite(Ua["ring"]).all(1)&np.isfinite(Wa).all(1)&np.isfinite(Va).all(1); A=np.c_[Ua["ring"][k].ravel(),Wa[k].ravel()]; print("both together, dense Apr-Oct: slopes ice, wind",np.linalg.lstsq(A,Va[k].ravel(),rcond=None)[0].round(2),"ice-wind corr",round(np.corrcoef(A.T)[0,1],2))
print("typical 10-day size km, dense Apr-Oct: berg",np.median(np.hypot(*V[k].T)).round(1),"ice",np.median(np.hypot(*U["ring"][k].T)).round(1),"leftover berg",np.median(np.hypot(*Va[k].T)).round(1),"leftover ice",np.median(np.hypot(*Ua["ring"][k].T)).round(1))

print("IDEA 8 / turning: leftover berg = a x along + b x across (left of the driver)")
def turn(nm,U,W,k):
    k=k&np.isfinite(U).all(1)&np.isfinite(W).all(1); u,v,f=U[k]@[1,1j],W[k]@[1,1j],g[k]; q,i=np.unique(f,return_inverse=True); p=np.conj(u)*v; T=np.stack([np.bincount(i,x) for x in (p.real,p.imag,abs(u)**2)]); J=np.random.default_rng(0).integers(0,len(q),(1000,len(q))); s=T[:,J].sum(2); a,b=s[0]/s[2],s[1]/s[2]; t=T.sum(1); r=np.hypot(t[0],t[1])/np.sqrt(t[2]*(abs(v)**2).sum())
    print(f"  {nm}: n {k.sum()} along {t[0]/t[2]:+.2f} [{np.percentile(a,2.5):+.2f},{np.percentile(a,97.5):+.2f}] across {t[1]/t[2]:+.2f} [{np.percentile(b,2.5):+.2f},{np.percentile(b,97.5):+.2f}] corr {r:.2f}")
for n,k in (("wind, open water",open_),("wind, loose",loose),("wind, dense Apr-Oct",dense&win),("wind, dense, Ross/Weddell shelf <1000 m",dense&(dep<1000))): turn(n,Wa,Va,k)
turn("ice, dense Apr-Oct",Ua["ring"],Va,dense&win); turn("placebo wind +1 y, open",Wb,Va,open_)
