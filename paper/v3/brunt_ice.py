"""Does the ice on arrival off the Brunt Ice Shelf decide the route (Lichey & Hellmer 2001)? Rule in PREREG."""
import sys,glob,numpy as np,pandas as pd,netCDF4
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; D0=pd.Timestamp("1976-01-01"); rg=np.random.default_rng(11); TF=Transformer.from_crs(4326,3031,always_xy=True)
A=pd.read_parquet(R+"paper/v3/out/brunt.parquet"); LONG=("a61","b15aa","b15b","b15l","c16")                      # neither route, but followed about two years and never on the shelf
K=A[((A.route!="unknown")|A.berg.isin(LONG))&~A.gap].reset_index(drop=True); K["s"]=K.route=="shelf"; K["day"]=(K.date-D0).dt.days; x,y=TF.transform(np.full(len(K),-27.),K.lat27.values); P=np.c_[x,y]/1e3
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
        r=np.hypot(X-P[i,0],Y-P[i,1]); k=(r>100)&(r<=250); w=V[:,k].astype("f4"); n=np.isfinite(w[...,0]).sum(1); w=np.where(n[:,None]>=3,np.nanmean(np.where(np.isfinite(w),w,np.nan),1),np.nan); W[i]=dict(zip(dd.tolist(),w@U[i]))
    MO.append(W)
def push(i,yr):
    a=K.date[i]; a=pd.Timestamp(yr,a.month,min(a.day,28)); d=(a-D0).days; W=MO[0] if yr<=2019 or (yr==2020 and a.month<=11) else MO[1]; v=np.array([W[i].get(d+k,np.nan) for k in range(30)],float); return np.nanmean(v) if np.isfinite(v).sum()>=10 else np.nan
import warnings; warnings.filterwarnings("ignore")
yr=K.date.dt.year.values; n=len(K); K["cover"]=[cover(i,yr[i]) for i in range(n)]; K["thick"]=[cover(i,yr[i],1)-K.cover[i] for i in range(n)]; K["push"]=[push(i,yr[i]) for i in range(n)]; K["lock"]=K.cover*K.push; K["south"]=-K.lat27; K["early"]=K.early
YC,YP=range(1979,2025),range(1991,2026); C_=np.array([[cover(i,q) if q!=yr[i] else np.nan for q in YC] for i in range(n)]); P_=np.array([[push(i,q) if q!=yr[i] else np.nan for q in YP] for i in range(n)])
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
print("arrivals",n,"shelf",int(K.s.sum()),"missing cover",int(K.cover.isna().sum()),"push",int(K.push.isna().sum()))
res("1 COVER",K.cover.values,C_); res("2 PUSH km/day",K.push.values,P_)
res("rival: how far south",K.south.values); res("thickening next month",K.thick.values); res("cover x push",K["lock"].values)
def out(v): k=np.isfinite(v); g=np.polyfit(K.south[k],v[k],1); return v-np.polyval(g,K.south)
res("cover, latitude removed",out(K.cover.values)); res("push, latitude removed",out(K.push.values))
d=K.cover>=.9; print("cover 90% or more: shelf",int(K.s[d].sum()),"of",int(d.sum()),"| less: shelf",int(K.s[~d&K.cover.notna()].sum()),"of",int((~d&K.cover.notna()).sum()))
e=d&(K.push>0); print("dense AND pushed towards the shelf: shelf",int(K.s[e].sum()),"of",int(e.sum()),"| others with data:",int(K.s[~e&K.push.notna()].sum()),"of",int((~e&K.push.notna()).sum()))
print("largest families",K.family.value_counts().head(4).to_dict(),"shelf by family",K[K.s].family.value_counts().to_dict())
print(K.sort_values("date")[["berg","date","lat27","route","cover","thick","push"]].round(2).to_string()); K.to_parquet(R+"paper/v3/out/brunt_ice.parquet")
