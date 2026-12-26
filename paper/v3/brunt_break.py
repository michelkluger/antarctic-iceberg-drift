"""Attempts to break the result of brunt_ice.py that ice motion on arrival decides the route. Rule in PREREG."""
import sys,glob,numpy as np,pandas as pd,netCDF4
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; D0=pd.Timestamp("1976-01-01"); rg=np.random.default_rng(11); TF=Transformer.from_crs(4326,3031,always_xy=True)
A=pd.read_parquet(R+"paper/v3/out/brunt.parquet"); K=A[((A.route!="unknown")|A.berg.isin(("a61","b15aa","b15b","b15l","c16")))&~A.gap].reset_index(drop=True); K["s"]=K.route=="shelf"; K["day"]=(K.date-D0).dt.days; x,y=TF.transform(np.full(len(K),-27.),K.lat27.values); P=np.c_[x,y]/1e3
TG=np.array(TF.transform(-40,-77))/1e3; U=TG-P; U/=np.linalg.norm(U,axis=1)[:,None]
CV={}                                                        # (year,month) -> cover field, x, y
for f in sorted(glob.glob(R+"raw/seaice/sic_*.nc")):
    d=netCDF4.Dataset(f); c=np.ma.filled(d["cdr_seaice_conc_monthly"][:].astype("f4"),np.nan); c[(c<0)|(c>1)]=np.nan
    for t,q in zip(netCDF4.num2date(d["time"][:],d["time"].units),c): CV[t.year,t.month]=(q,np.asarray(d["xgrid"][:])/1e3,np.asarray(d["ygrid"][:])/1e3)
for f in sorted(glob.glob(R+"raw/seaice_v6/sic_*.nc")):
    m=f.split("pss25_")[1][:6]; d=netCDF4.Dataset(f); v=[k for k in d.variables if "conc_monthly" in k and "std" not in k and "qa" not in k][0]; q=np.ma.filled(d[v][0].astype("f4"),np.nan); q[(q<0)|(q>1)]=np.nan; CV.setdefault((int(m[:4]),int(m[4:])),(q,np.asarray(d["x" if "x" in d.variables else "xgrid"][:])/1e3,np.asarray(d["y" if "y" in d.variables else "ygrid"][:])/1e3))
def cover(i,yr,add=0):
    m=K.date[i].month-1+add; k=(yr+m//12,m%12+1)
    if k not in CV: return np.nan
    q,gx,gy=CV[k]; r=np.hypot(gx[None]-P[i,0],gy[:,None]-P[i,1])<=150; v=q[r]; return np.nanmean(v) if np.isfinite(v).sum()>=3 else np.nan
MO=[]
for f in ("icemotion","icemotion_nrt_all"):
    z=np.load(R+f"raw/{f}.npz"); X,Y=np.meshgrid(z["x"],z["y"]); V=z["v"]; dd=z["day"]; W={}
    for i in range(len(K)):
        r=np.hypot(X-P[i,0],Y-P[i,1]); k=(r>100)&(r<=250); w=V[:,k].astype("f4"); n=np.isfinite(w[...,0]).sum(1); w=np.where(n[:,None]>=3,np.nanmean(np.where(np.isfinite(w),w,np.nan),1),np.nan); W[i]=dict(zip(dd.tolist(),w.tolist()))
    MO.append(W)
def push(i,yr,a0=0,a1=30,u=None,src=None):
    a=K.date[i]; a=pd.Timestamp(yr,a.month,min(a.day,28)); d=(a-D0).days; W=MO[src] if src is not None else MO[0] if yr<=2019 or (yr==2020 and a.month<=11) else MO[1]; v=np.array([np.dot(W[i].get(d+k,(np.nan,np.nan)),U[i] if u is None else u[i]) for k in range(a0,a1)],float); return np.nanmean(v) if np.isfinite(v).sum()>=(a1-a0)/3 else np.nan
import warnings; warnings.filterwarnings("ignore")
yr=K.date.dt.year.values; n=len(K); K["cover"]=[cover(i,yr[i]) for i in range(n)]; K["thick"]=[cover(i,yr[i],1)-K.cover[i] for i in range(n)]; K["push"]=[push(i,yr[i]) for i in range(n)]; K["lock"]=K.cover*K.push; K["south"]=-K.lat27; K["early"]=K.early
def auc(s,v): a,b=v[s],v[~s]; return ((a[:,None]>b).mean()+.5*(a[:,None]==b).mean()) if len(a) and len(b) else np.nan
def res(nm,v,wrong=None,s_=K.s.values):
    ok=np.isfinite(v); s,q,fam=s_[ok],v[ok],K.family.values[ok]; F=np.unique(fam); ix=[np.flatnonzero(fam==f) for f in F]; b=[]
    for _ in range(4000): j=np.concatenate([ix[a] for a in rg.integers(0,len(F),len(F))]); b.append(auc(s[j],q[j]))
    lo,hi=np.nanpercentile(b,[2.5,97.5]); r=auc(s,q); t=f"{nm:26s} n {len(s)} families {len(F)} shelf {s.sum()} | shelf {np.median(q[s]):.2f} slope {np.median(q[~s]):.2f} | AUC {r:.2f} [{lo:.2f}, {hi:.2f}]"
    if wrong is not None:
        w=wrong[ok]; o=[]
        for _ in range(2000): o.append(auc(s,np.array([rg.choice(u[np.isfinite(u)]) for u in w])))
        p=(np.sum(np.array(o)>=r)+1)/2001; t+=f" | wrong years AUC {np.median(o):.2f}, share reaching the real one {p:.3f} | {'SUPPORTED' if lo>.5 and p<=.025 else 'NOT SUPPORTED'}{', clear effect EXCLUDED' if hi<.75 else ''}"
    print(t)
s=K.s.values; p=K.push.values; K["season"]=(K.date-pd.DateOffset(months=6)).dt.year
def ci(v,g):
    ok=np.isfinite(v); a,q,c=s[ok],v[ok],g[ok]; F=np.unique(c); ix=[np.flatnonzero(c==f) for f in F]; b=[]
    for _ in range(4000): j=np.concatenate([ix[k] for k in rg.integers(0,len(F),len(F))]); b.append(auc(a[j],q[j]))
    return f"n {len(a)} shelf {a.sum()} groups {len(F)} AUC {auc(a,q):.2f} [{np.nanpercentile(b,2.5):.2f}, {np.nanpercentile(b,97.5):.2f}]"
fam=K.family.values; sea=K.season.values; print("check, same as before",ci(p,fam)); print("(a) by season       ",ci(p,sea))
q=p.copy(); q[fam=="b15"]=np.nan; print("(b) without B15      ",ci(q,fam))
q=p.copy(); q[((K.date>="2022-02-01")&(K.date<"2022-04-01")).values]=np.nan; print("(c) without Feb-Mar 22",ci(q,fam))
q[fam=="b15"]=np.nan; print("    without both      ",ci(q,fam))
r0=auc(s[np.isfinite(p)],p[np.isfinite(p)]); o={}
for k in range(-12,13):
    if k==0: continue
    v=np.array([push(i,yr[i]+k) if 1991<=yr[i]+k<=2025 else np.nan for i in range(n)]); ok=np.isfinite(v)
    if ok.sum()>=30: o[k]=round(float(auc(s[ok],v[ok])),2)
print("(d) all shifted together",o,"share as high",round(np.mean([v>=r0 for v in o.values()]),2))
INV=Transformer.from_crs(3031,4326,always_xy=True); lo,la=INV.transform(P[:,0]*1e3,P[:,1]*1e3); w=np.full((n,2),np.nan)
for i in range(n):
    d0=int(K.day[i]); a=[]
    for y in sorted({yr[i],(K.date[i]+pd.Timedelta(29,"D")).year}):
        try: z=np.load(R+f"raw/wind/era5_{y}.npz")
        except FileNotFoundError: continue
        k=np.flatnonzero((z["day"]>=d0)&(z["day"]<d0+30)); j=np.abs(z["lat"]-la[i]).argmin(); l=int(np.round((lo[i]%360)/(z["lon"][1]-z["lon"][0])))%len(z["lon"]); a+=list(zip(z["u"][k,j,l],z["v"][k,j,l]))
    if len(a)>=20: u,v=np.mean(a,0); r=np.radians(lo[i]); w[i]=(u*np.cos(r)+v*np.sin(r),-u*np.sin(r)+v*np.cos(r))
wp=(w*U).sum(1); print("(e) ERA5 wind to shelf",ci(wp,fam),"| corr with ice push",round(float(pd.Series(wp).corr(pd.Series(p))),2))
for t,a0,a1 in (("first 10 days",0,10),("first 60 days",0,60),("30 days BEFORE",-30,0)): print("shown:",t,ci(np.array([push(i,yr[i],a0,a1) for i in range(n)]),fam))
UW=np.c_[-np.cos(np.radians(lo)),np.sin(np.radians(lo))]; US=-P/np.linalg.norm(P,axis=1)[:,None]; UW=-np.c_[-US[:,1],US[:,0]]*np.sign((-np.c_[-US[:,1],US[:,0]]*(TG-P)).sum(1))[:,None]
print("shown: along-coast part only (west)",ci(np.array([push(i,yr[i],u=UW) for i in range(n)]),fam)); print("shown: due south part only",ci(np.array([push(i,yr[i],u=US) for i in range(n)]),fam))
b=[(push(i,yr[i],src=0),push(i,yr[i],src=1)) for i in range(n) if 2016<=yr[i]<=2019]; print("products side by side",np.round(b,2).tolist())
g=np.isfinite(p); t=np.quantile(p[g],[1/3,2/3]); print("by third of push",[(f"{a:.1f} to {c:.1f} km/day",int(s[g&(p>=a)&(p<=c)].sum()),int((g&(p>=a)&(p<=c)).sum())) for a,c in ((p[g].min(),t[0]),(t[0]+1e-9,t[1]),(t[1]+1e-9,p[g].max()))])
