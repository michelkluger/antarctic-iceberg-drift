"""Do giants lock to the ice in the densest cover (Lichey & Hellmer 2001)? Rule in PREREG."""
import numpy as np,pandas as pd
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
for z in (old,N): z["wxr"],z["wyr"]=-z.wy,z.wx
import netCDF4,glob
old,N=[pd.read_parquet(R+f"raw/s1/{d}/pace_drift.parquet") for d in ("giants","giants_new")]
A=pd.concat([old,N],ignore_index=True); B=("bx","by"); m=pd.read_parquet(R+"paper/v2/out/moves.parquet")[["seg","day","ice"]].dropna().sort_values("day"); A["i0"]=range(len(A)); q=A[["i0","seg","t0"]].sort_values("t0"); q["day"]=q.t0.astype(float); m["day"]=m.day.astype(float); q=pd.merge_asof(q,m,on="day",by="seg",direction="nearest",tolerance=16).set_index("i0").ice; A["ice"]=q.reindex(range(len(A))).values
dt=D0+pd.to_timedelta(A.t0,"D")
for y in (2024,2025):
    for mo in range(4,11):
        k=np.flatnonzero((dt.dt.year==y)&(dt.dt.month==mo))
        if not len(k): continue
        d=netCDF4.Dataset(glob.glob(R+f"raw/seaice_v6/sic_pss25_{y}{mo:02d}_*.nc")[0]); v=[c for c in d.variables if "conc_monthly" in c and "std" not in c and "qa" not in c][0]; a=np.ma.filled(d[v][0].astype("f4"),np.nan); a[(a<0)|(a>1)]=np.nan; X,Y=np.asarray(d["x" if "x" in d.variables else "xgrid"][:])/1e3,np.asarray(d["y" if "y" in d.variables else "ygrid"][:])/1e3; A.loc[k,"ice"]=a[np.abs(Y[:,None]-A.py.values[k]).argmin(0),np.abs(X[:,None]-A.px.values[k]).argmin(0)]
A=A[A.cxb.notna()&A.cxr.notna()&A.wx.notna()].reset_index(drop=True); print("pairs",len(A),"cover missing",A.ice.isna().sum(),"quantiles",A.ice.quantile([.05,.25,.5,.75,.95]).round(3).tolist())
C=[("86-95%",A.ice<.95),("95-98%",(A.ice>=.95)&(A.ice<.98)),("98% or more",A.ice>=.98)]
for n,k in C: go(n,A[k],B,"b")
F=A.family.unique(); G={f:g for f,g in A[A.ice.notna()].groupby("family")}; x=("cxb","cyb"); o={"A":[],"B":[]}
for _ in range(2000):
    s=pd.concat([G[f] for f in rg.choice(list(G),len(G))]); h,l=s[s.ice>=.98],s[s.ice<.95]
    if min(len(h),len(l))<10: continue
    for n,i in (("A",M),("B",W)): o[n].append(fit(h,x,B,i)-fit(l,x,B,i))
print("dense minus looser",{n:np.percentile(v,[2.5,50,97.5]).round(2).tolist() for n,v in o.items()})
sp=np.hypot; print("median speed giant / ice, km/day, dense:",round(sp(A.bx,A.by)[A.ice>=.98].median(),1),round(sp(A.cxb,A.cyb)[A.ice>=.98].median(),1),"looser:",round(sp(A.bx,A.by)[A.ice<.95].median(),1),round(sp(A.cxb,A.cyb)[A.ice<.95].median(),1))
A.to_parquet(R+"raw/s1/giants_new/lock.parquet")
