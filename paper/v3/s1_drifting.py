"""As s1_giants_new.py, with ice patches fixed to the coast removed (moved under 0.35 km). Correction in PREREG."""
import os,numpy as np,pandas as pd
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; D0=pd.Timestamp("1976-01-01"); INV=Transformer.from_crs(3031,4326,always_xy=True); rg=np.random.default_rng(9)
def new():
    z=pd.read_parquet(R+"raw/s1/giants_new/result.parquet"); P=pd.read_parquet(R+"raw/s1/giants_new/pairs.parquet"); print("new pairs",z.why.value_counts().to_dict()); z=z[z.why=="ok"].reset_index(drop=True); z["n"]=z.n.astype(int); assert z.n.is_unique
    for c in ("seg","family","depth","dc","t0","yr"): z[c]=P[c].values[z.n]
    q=np.load(R+"raw/icemotion_nrt_all.npz"); V=q["v"].reshape(len(q["day"]),-1,2); IX={int(k):i for i,k in enumerate(q["day"])}; X,Y=[u.ravel() for u in np.meshgrid(q["x"],q["y"])]; o=[]
    for t,dt,x,y in zip(z.t0,z.dt,z.px,z.py):
        r=np.hypot(X-x,Y-y); k=(r>100)&(r<=250); u=[]
        for d in range(int(np.ceil(t+.5)),int(np.floor(t+dt+.5))+1):      # file key d covers noon d-2 to noon d, centred on noon d-1
            if d in IX: w=V[IX[d]][k].astype(float); w=w[np.isfinite(w[:,0])]; u+=[w.mean(0)] if len(w)>=3 else []
        o.append(np.mean(u,0) if u else (np.nan,np.nan))
    z[["cxr","cyr"]]=np.array(o); wz=[np.load(R+f"raw/wind/era5_{y}.npz") for y in range(2021,2026)]; wd=np.concatenate([a["day"] for a in wz]); wu,wv=[np.concatenate([a[c] for a in wz]) for c in "uv"]; la0,lo0=wz[0]["lat"],wz[0]["lon"]; assert (np.diff(wd)==1).all(); lo,la=INV.transform(z.px.values*1e3,z.py.values*1e3); i=abs(la0[:,None]-la).argmin(0); j=np.round((lo%360)/(lo0[1]-lo0[0])).astype(int)%len(lo0); r=np.radians(lo); o=[]
    for n in range(len(z)): d=np.arange(int(z.t0[n]),int(z.t0[n]+z.dt[n])+1)-wd[0]; o.append((wu[d,i[n],j[n]].mean(),wv[d,i[n],j[n]].mean()))
    u,v=np.array(o,float).T; z["wx"],z["wy"]=u*np.cos(r)+v*np.sin(r),-u*np.sin(r)+v*np.cos(r); return z
V=lambda q,p:np.r_[q[p[0]],q[p[1]]]
def des(q,c): n=len(q); return np.stack([V(q,k) for k in c]+[np.r_[np.ones(n),np.zeros(n)],np.r_[np.zeros(n),np.ones(n)]],1)
W=[("wx","wy"),("wxr","wyr")]; M=[("cxr","cyr")]
def fit(q,x,y,ins=None):
    Z=des(q,ins or [x]); X=V(q,x); X=Z@np.linalg.lstsq(Z,X,rcond=None)[0] if ins else X; return np.linalg.lstsq(np.c_[X,Z[:,-2:]],V(q,y),rcond=None)[0][0]
def go(lab,z,y,b):
    x=("cx"+b,"cy"+b); q=z[z[x[0]].notna()&z[y[0]].notna()&z.cxr.notna()&z.wx.notna()].reset_index(drop=True); ix=[np.flatnonzero(q.family.values==k) for k in q.family.unique()]
    if len(q)<30 or len(ix)<6: print(lab,"too few",len(q)); return
    D=[q.iloc[np.concatenate([ix[a] for a in rg.integers(0,len(ix),len(ix))])] for _ in range(2000)]; F=[("plain",lambda h:fit(h,x,y)),("A ice maps",lambda h:fit(h,x,y,M)),("B wind",lambda h:fit(h,x,y,W)),("A minus plain",lambda h:fit(h,x,y,M)-fit(h,x,y))]; print(f"{lab} | pairs {len(q)} families {len(ix)}"); print("   "+" | ".join(f"{n} {f(q):.2f} [{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}]" for n,f in F for v in [[f(d) for d in D]]))
old=pd.read_parquet(R+"raw/s1/giants/pace_wind.parquet"); N=new()
def drifting(z,d):
    lost=0
    for i,n in enumerate(z.n.astype(int)):
        V=np.load(R+f"raw/s1/{d}_p/patches/{n}.npy"); k=np.hypot(V[:,1],V[:,2])*.1>=float(os.environ.get("TH",".35"))
        for nm,lo,hi in (("a",5,20),("b",20,45),("c",45,90)):
            c=[z.columns.get_loc(x+nm) for x in ("cx","cy")]; q=V[k&(V[:,0]>=lo)&(V[:,0]<hi),1:]; o=np.median(q,0)*.1/z["dt"].iloc[i]*[1,-1] if len(q)>=5 else (np.nan,np.nan); lost+=(nm=="b" and len(q)<5 and np.isfinite(z.iloc[i,c[0]])); z.iloc[i,c]=o
    print(d,"pairs that lost their ice 20-45 km:",lost); return z
old,N=drifting(old.reset_index(drop=True),"giants"),drifting(N,"giants_new")
for z in (old,N): z["wxr"],z["wyr"]=-z.wy,z.wx
N.to_parquet(R+"raw/s1/giants_new/pace_drift.parquet"); old.to_parquet(R+"raw/s1/giants/pace_drift.parquet"); print("by year",N.groupby("yr").size().to_dict(),"by depth",N.groupby("dc").size().to_dict()); B=("bx","by"); A=pd.concat([old,N],ignore_index=True)
go("PRIMARY 2021-2025, ice 20-45 km",N,B,"b"); go("  new families only",N[~N.family.isin(old.family)],B,"b"); go("  ice 5-20 km",N,B,"a"); go("2015-2020, ice 20-45 km",old,B,"b"); go("all years, ice 20-45 km",A,B,"b"); go("all years, ice 5-20 km",A,B,"a")
for n,z in (("2015-2020",old),("2021-2025",N),("all years",A)): go("METHOD CHECK ice 5-20 in place of giant, "+n,z,("cxa","cya"),"b")
for d,n in enumerate(("under 1000 m","1000-3000 m","over 3000 m")): go("all years, "+n,A[A.dc==d],B,"b")
