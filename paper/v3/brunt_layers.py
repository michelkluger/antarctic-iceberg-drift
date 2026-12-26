"""Ice across the slope against transport along it, off the Brunt Ice Shelf. Rule in PREREG."""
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
from scipy.optimize import minimize
b=np.load(R+"raw/bathy/depth_3031_10km.npz"); h=np.abs(b["hs"].astype(float)); g=-5000+10*np.arange(h.shape[1]); GX,GY=np.meshgrid(g,-5000+10*np.arange(h.shape[0])); AC=np.zeros((n,2))
for i in range(n):
    r=np.hypot(GX-P[i,0],GY-P[i,1])<=75; c=np.linalg.lstsq(np.c_[np.ones(r.sum()),GX[r]-P[i,0],GY[r]-P[i,1]],h[r],rcond=None)[0][1:]; AC[i]=-c/np.hypot(*c)      # towards shallower water
AL=np.c_[AC[:,1],-AC[:,0]]; AL*=np.sign((AL*(TG*0+np.array([-1.,0.]))).sum(1))[:,None]                     # along the contour, westwards
K["across"]=[push(i,yr[i],u=AC) for i in range(n)]; K["along"]=[push(i,yr[i],u=AL) for i in range(n)]
t=pd.read_parquet(R+"paper/v2/out/tracks.parquet")[["berg","day","x","y"]]; E=pd.read_parquet(R+"paper/v3/out/nic_extra.parquet").rename(columns={"b":"berg"})[["berg","day","x","y"]]; t=pd.concat([t,E]).sort_values(["berg","day"]).drop_duplicates(["berg","day"]); V=np.full((n,2),np.nan)
for i in range(n):
    q=t[t.berg==K.berg[i]]; d0=K.day[i]; a=q.iloc[(q.day-d0).abs().argmin()]; c=q.iloc[(q.day-(d0-30)).abs().argmin()]
    if abs(c.day-(d0-30))<=10: V[i]=np.array([a.x-c.x,a.y-c.y])/(a.day-c.day)
sp=np.hypot(*V.T); DR=V/sp[:,None]; K["speed_before"]=sp; K["ice_before"]=[push(i,yr[i],-30,0,u=np.nan_to_num(DR)) for i in range(n)]; K["carry"]=K.speed_before-.5*K.ice_before; s=K.s.values; fam=K.family.values
YP=range(1991,2026); W_=np.array([[push(i,q,u=AC) if q!=yr[i] else np.nan for q in YP] for i in range(n)])
def ci(v,lv=95):
    ok=np.isfinite(v); a,q,c=s[ok],v[ok],fam[ok]; F=np.unique(c); ix=[np.flatnonzero(c==f) for f in F]; o=[]
    for _ in range(4000): j=np.concatenate([ix[k] for k in rg.integers(0,len(F),len(F))]); o.append(auc(a[j],q[j]))
    lo,hi=np.nanpercentile(o,[(100-lv)/2,50+lv/2]); return f"n {len(a)} shelf {a.sum()} | shelf {np.median(q[a]):.1f} other {np.median(q[~a]):.1f} | AUC {auc(a,q):.2f} [{lo:.2f}, {hi:.2f}]"
v=K.across.values; ok=np.isfinite(v); r=auc(s[ok],v[ok]); o=[auc(s[ok],np.array([rg.choice(u[np.isfinite(u)]) for u in W_[ok]])) for _ in range(2000)]
print("(1) ACROSS",ci(v),"| wrong years",round(np.median(o),2),"share",round((np.sum(np.array(o)>=r)+1)/2001,4)); print("(2) CARRY ",ci(K.carry.values)); print("ALONG     ",ci(K.along.values)); print("speed before",ci(K.speed_before.values))
def fit(X,y): return minimize(lambda b:(np.logaddexp(0,X@b)-y*(X@b)).sum()+.05*(b[1:]**2).sum(),np.zeros(X.shape[1]),method="BFGS").x
def loo(cols,m):
    Z=K.loc[m,cols].values; Z=np.c_[np.ones(len(Z)),(Z-Z.mean(0))/Z.std(0)]; y=s[m].astype(float); c=fam[m]; l=np.zeros(len(y))
    for f in np.unique(c): k=c==f; e=Z[k]@fit(Z[~k],y[~k]); l[k]=y[k]*e-np.logaddexp(0,e)
    return l
for add in ("carry","along"):
    m=(K.across.notna()&K[add].notna()).values; d=loo(["across",add],m)-loo(["across"],m); c=fam[m]; F=np.unique(c); q=[d[c==f] for f in F]; b_=[np.concatenate([q[k] for k in rg.integers(0,len(F),len(F))]).mean() for _ in range(4000)]; print(f"adding {add}: log score gain per iceberg {d.mean():.3f} [{np.percentile(b_,1.25):.3f}, {np.percentile(b_,98.75):.3f}] n {m.sum()}")
m=K.across.notna().values; base=np.log(np.where(s[m],s[m].mean(),1-s[m].mean())); print("ACROSS alone against the base rate:",round((loo(["across"],m)-base).mean(),3))
Z=K.loc[m,["across","along"]].values; X=np.c_[np.ones(len(Z)),Z]; print("fit across, along (per km/day):",fit(X,s[m].astype(float)).round(2)); print("corr across/along",round(K.across.corr(K.along),2),"across/carry",round(K.across.corr(K.carry),2),"slope towards shallow, degrees from grid south:",np.degrees(np.arctan2(AC[:,0],-AC[:,1])).round().tolist())
K.to_parquet(R+"paper/v3/out/brunt_layers.parquet"); print(K.sort_values("across")[["berg","route","across","along","carry"]].round(1).to_string())
