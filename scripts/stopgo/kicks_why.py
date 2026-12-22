"""What drives the daily kicks: wind or ocean eddies? By region, with a wrong-year control. Descriptive; plan in PREREG.md."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from scipy.optimize import least_squares
from missmap import fxa,past_move
from bathy import grid_at
Bz=np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz"); G={k:Bz[k].astype(float) for k in Bz.files}
yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(fxa.day,"D")).dt.year.values; seg=fxa.seg.astype(str).values; day=fxa.day.values.astype(float); X=fxa[["x","y"]].values.astype(float); fa=fxa.family.astype(str).values
i=np.flatnonzero((seg[1:]==seg[:-1])&(day[1:]-day[:-1]==1)&~fxa.grounded.values[1:].astype(bool)); mv=past_move(seg[i],day[i],X[i]); i=i[mv>=15]; u=X[i+1]-X[i]; p=X[i]; f=np.unique(fa[i],return_inverse=True)[1]; h=grid_at(np,G,"hs",p)
print("daily steps",len(i),"families",f.max()+1,flush=True)
cell=np.floor(p/100).astype(int); K={}                       # 100 km cells, sums per family; mean over the 3x3 block without the own family
for a,b,ff,uu in zip(cell[:,0],cell[:,1],f,u):
    s=K.setdefault((a,b),{}).setdefault(ff,np.zeros(3)); s+= (uu[0],uu[1],1)
tot={k:sum(v.values()) for k,v in K.items()}; memo={}
def mean(a,b,ff):
    if (a,b,ff) not in memo:
        s=np.zeros(3)
        for da in (-1,0,1):
            for db in (-1,0,1):
                k=(a+da,b+db)
                if k in tot: s+=tot[k]-K[k].get(ff,0)
        memo[a,b,ff]=s[:2]/s[2] if s[2]>=60 else np.full(2,np.nan)
    return memo[a,b,ff]
m=np.array([mean(a,b,ff) for a,b,ff in zip(cell[:,0],cell[:,1],f)]); r=u-m; cap=np.hypot(*r.T)<60; ok=np.isfinite(r).all(1)&cap; print("with a local mean",ok.mean().round(2))

from wind import Wind,to_ll
RAW="C:/Users/miche/iceberg-drift/raw"; wd=Wind(RAW,"era5"); ST={}
for mo in range(12): ST[mo]=(wd.u[wd.month==mo].mean(0),wd.v[wd.month==mo].mean(0))
def wan(p,d):                              # wind minus the month's mean, km/day
    ti=(d-wd.d0).astype(int); g=(ti>=0)&(ti<len(wd.day)); w=np.full((len(p),2),np.nan); w[g]=wd._bil(wd.u,wd.v,p[g,0],p[g,1],ti[g])
    mo=wd.month[np.clip(ti,0,len(wd.day)-1)]
    for k in range(12): q=g&(mo==k); w[q]-=wd._bil(ST[k][0][None],ST[k][1][None],p[q,0],p[q,1],np.zeros(q.sum(),int))
    return w
A_=np.load(RAW+"/currents_daily/2010_2017_axes.npz"); CU=np.load(RAW+"/currents_daily/2010_2017.npy",mmap_mode="r"); cd=A_["day"]
smp=np.zeros((141,1440,2)); cnt=np.zeros((141,1440,1))
for t in range(0,len(cd),15): a=np.asarray(CU[t],float); g=(a!=-32768).all(-1,keepdims=True)   # -32768 = land; smp+=np.where(g,a,0); cnt+=g
CM=smp/np.maximum(cnt,1)
def can(p,d):                              # daily current minus its 8-year mean, nearest 0.25 deg cell, EPSG:3031 axes
    lon,lat=to_ll.transform(p[:,0]*1000,p[:,1]*1000); a=np.clip(np.round((lat+80)/.25).astype(int),0,140); b=np.round((lon+180)/.25).astype(int)%1440; t=np.round(d-cd[0]).astype(int); g=(t>=0)&(t<len(cd)); o=np.full((len(p),2),np.nan)
    v=np.array([CU[tt,aa,bb] for tt,aa,bb in zip(t[g],a[g],b[g])],float); v=np.where((v==-32768).any(1,keepdims=True),np.nan,(v-CM[a[g],b[g]])*.0864); q=np.radians(lon[g]); o[g]=np.c_[v[:,0]*np.cos(q)+v[:,1]*np.sin(q),-v[:,0]*np.sin(q)+v[:,1]*np.cos(q)]; return o
D=day[i]; far=np.hypot(*p.T)>3000; REG=[("<1000 m",h<1000),("1000-3000 m",(h>=1000)&(h<3000)),(">3000 m near pole",(h>=3000)&~far),(">3000 m far",(h>=3000)&far)]
F_={f"wind, lag {l} d":wan(p,D-l) for l in range(4)}; F_["wind, wrong year"]=wan(p,D+365); cur0=can(p,D); F_["current, same day"]=cur0; F_["current, wrong year"]=can(p,np.where(D+365<=cd[-1],D+365,D-365))
rng=np.random.default_rng(0); nf=f.max()+1; J=rng.integers(0,nf,(1000,nf)); cx=lambda v:v[:,0]+1j*v[:,1]
for nm,q in REG:
    print(f"{nm}: {(ok&q).sum()} steps, {len(np.unique(f[ok&q]))} families")
    for k,v in F_.items():
        s=ok&q&np.isfinite(v).all(1); a,b=cx(v[s]),cx(r[s]); ff=f[s]; sx=lambda y:np.bincount(ff,y.real,nf)+1j*np.bincount(ff,y.imag,nf); c,n1,n2=sx(np.conj(a)*b),sx(np.abs(a)**2+0j).real,sx(np.abs(b)**2+0j).real
        R0=c.sum()/np.sqrt(n1.sum()*n2.sum()); B_=np.abs(c[J].sum(1)/np.sqrt(n1[J].sum(1)*n2[J].sum(1))); g=c.sum()/n1.sum()
        print(f"   {k:20s} match {abs(R0):.2f} [{np.percentile(B_,2.5):.2f}, {np.percentile(B_,97.5):.2f}] | speed per unit {abs(g):.3f}, turned {np.degrees(np.angle(g)):+.0f} deg | n={s.sum()}")
