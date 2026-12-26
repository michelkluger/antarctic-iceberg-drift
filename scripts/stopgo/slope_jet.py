"""Is the East Antarctic slope current too narrow for our drift map? Leave-families-out screen on training years. Rule in PREREG.md, 2026-12-23 (slope_jet)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts"); sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/stopgo")
from bathy import grid_at
from why_stops import spells
from scipy.spatial import cKDTree
R="C:/Users/miche/iceberg-drift/out/forces/"; G={k:v.astype(float) for k,v in np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz").items()}
d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); d=d[pd.to_datetime(d.day,unit="D",origin="1976-01-01").dt.year<=2013].reset_index(drop=True); on=spells(d)[0]
X=d[["x","y"]].values.astype(float); t=d.day.values; sg=d.seg.to_numpy(object).astype(str); fr=~d.grounded.values.astype(bool)&~on; i=np.flatnonzero((sg[1:]==sg[:-1])&(t[1:]-t[:-1]==1)&fr[:-1]&fr[1:])
a=np.arange(-5000,5001,10.); gg=np.stack(np.meshgrid(a,a,indexing="ij"),-1).reshape(-1,2); hg=grid_at(np,G,"hs",gg); land=cKDTree(gg[(hg<=1)&(np.hypot(*gg.T)<3500)]); cd=lambda p: land.query(p)[0]
x,u=X[i],X[i+1]-X[i]; k=(x[:,0]>0)&(cd(x)<600)&(np.hypot(*u.T)<60); i,x,u=i[k],x[k],u[k]; fam=d.family.astype(str).values[i]; s=sg[i]; day=t[i]; h=grid_at(np,G,"hs",x)
def frame(p): g=np.stack([grid_at(np,G,"gx",p),grid_at(np,G,"gy",p)],-1); e=g/np.maximum(np.hypot(*g.T),1e-9)[:,None]; return np.stack([-e[:,1],e[:,0]],-1)
tr=cKDTree(x)
def centres(H,ok=None):
    q=np.arange(-5000,5001,H); c=np.stack(np.meshgrid(q,q),-1).reshape(-1,2); c=c[[len(v)>=20 for v in tr.query_ball_point(c,H*.7)]]; return c if ok is None else c[ok(c)]
bump=lambda c,H: np.exp(-((x[:,None,0]-c[:,0])**2+(x[:,None,1]-c[:,1])**2)/(2*(.8*H)**2))
A=np.c_[bump(centres(200),200),bump(centres(100,lambda c:cd(c)<300),100)]
def fine(sh): p=lambda c:grid_at(np,G,"hs",c+sh); return bump(centres(50,lambda c:(p(c)>=350)&(p(c)<3500)),50)
def jet(sh):
    q=np.maximum(grid_at(np,G,"hs",x+sh),1); T=frame(x+sh); L=np.arctan2(x[:,0],x[:,1]); cl=np.linspace(0,np.pi,8); w=np.exp(-(L[:,None]-cl)**2/(2*.35**2)); z=np.exp(-(np.log(q)[:,None]-np.log([300,500,900,1600,2800]))**2/(2*.35**2)); B=(w[:,:,None]*z[:,None]).reshape(len(x),-1); return B*T[:,:1],B*T[:,1:]
uf=np.unique(fam); fold=pd.Series(np.random.default_rng(0).permutation(len(uf))%8,index=uf)[fam].values; Z=np.zeros_like(A)
grp=pd.factorize(pd.Series(s)+"_"+pd.Series((day//10).astype(int).astype(str)))[0]; ng=np.bincount(grp); big=ng>=6; H=np.bincount(grp,h)/ng; g_f=pd.Series(fam).groupby(grp).first().values; mean=lambda v: np.stack([np.bincount(grp,v[:,j])/ng for j in (0,1)],-1); band=big&(H>=500)&(H<2000)
def cv(P,V=None):                                     # P: columns used by each component alike; V=(Vx, Vy): shared-coefficient columns; best ridge, held-out error per 10-day group
    n=P.shape[1]; best=None
    if V is None: GG=[P[fold==q].T@P[fold==q] for q in range(8)]; MM=[P[fold==q].T@u[fold==q] for q in range(8)]
    else: D=[np.c_[P,Z[:,:0],np.zeros((len(x),n)),V[0]],np.c_[np.zeros((len(x),n)),P,V[1]]]; GG=[sum(D[j][fold==q].T@D[j][fold==q] for j in (0,1)) for q in range(8)]; MM=[sum(D[j][fold==q].T@u[fold==q,j] for j in (0,1)) for q in range(8)]
    for lam in (.3,1,3,10):
        o=np.zeros_like(u)
        for q in range(8):
            g=sum(GG)-GG[q]; m=sum(MM)-MM[q]; dg=np.diag(g).copy(); pen=np.full(len(g),np.median(dg[:n]))
            if V is not None: pen[2*n:]=np.median(dg[2*n:])
            c=np.linalg.solve(g+np.diag(lam*pen+1e-6),m); w=fold==q; o[w]=P[w]@c if V is None else np.stack([D[j][w]@c for j in (0,1)],-1)
        e=((mean(u)-mean(o))**2).sum(1); 
        if best is None or e[band].mean()<best[0]: best=(e[band].mean(),lam,e,o)
    return best
def cmp(a,b,m): U,j=np.unique(g_f[m],return_inverse=True); q=np.random.default_rng(0).integers(0,len(U),(4000,len(U))); sa,sb=np.bincount(j,a[m]),np.bincount(j,b[m]); r=100*(sb[q].sum(1)/sa[q].sum(1)-1); return f"{100*(sb.sum()/sa.sum()-1):+.2f}% [{np.percentile(r,2.5):+.2f}, {np.percentile(r,97.5):+.2f}]"
print(f"{len(x)} free days, {len(uf)} families; in 500-2000 m: {band.sum()} ten-day means of {len(np.unique(g_f[band]))} families; bumps: present {A.shape[1]}",flush=True)
ra=cv(A); T=frame(x); al,am=(u*T).sum(1),(ra[3]*T).sum(1)
print("(1) along-slope speed, km/day (bergs / present recipe, families held out):")
for lo,hi in ((0,350),(350,500),(500,1000),(1000,2000),(2000,3000),(3000,9999)): m=(h>=lo)&(h<hi); print(f"  {lo}-{hi} m: n={m.sum()} {al[m].mean():+.2f} / {am[m].mean():+.2f}")
print(f"(2) present recipe: ridge {ra[1]}, held-out rms {ra[0]**.5:.2f} km/day; no map at all rms {((mean(u)**2).sum(1)[band].mean())**.5:.2f}",flush=True)
for lab,sh in (("",np.zeros(2)),("CONTROL depth shifted, ",np.array([150.,0])),("CONTROL depth shifted other way, ",np.array([0.,150]))):
    B=fine(sh); r=cv(np.c_[A,B]); print(f"  {lab}(b) +{B.shape[1]} bumps of 50 km: ridge {r[1]}, error {cmp(ra[2],r[2],band)}",flush=True)
    r=cv(A,jet(sh)); print(f"  {lab}(c) +40 slope-current terms: ridge {r[1]}, error {cmp(ra[2],r[2],band)}",flush=True)
