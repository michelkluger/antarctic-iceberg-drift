"""Exploratory: which berg pairs carry the shared misses of neigh_why.py?"""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.signal import fftconvolve
from pyproj import Transformer
import steady_side_load as S
from coastal import R,G,grid_at
from seaice import Ice; from wind import Wind
O=R+"stopgo/"; RW="C:/Users/miche/iceberg-drift/raw"
a=pd.concat([S.load(f"{O}detail_x_{w}_{w}_m_{n}.npz",R+"fixes.parquet").assign(w=l) for l,w,n in (("1992-99","C","sp"),("2000-09","A","spt"),("2010-13","B","sp"),("2014-17","A","sp"))],ignore_index=True)
P,r,t,f,sg=a[["x","y"]].values.astype(float),a[["rx","ry"]].values,a.day.values.astype(int),a.fam.values,a.seg.values; N=len(a); T=cKDTree(P); print(N,"starts,",len(set(f)),"families")
pm=np.full((N,2),np.nan)
for i,j in enumerate(T.query_ball_point(P,100)):
    j=np.array(j); j=j[(np.abs(t[j]-t[i])>60)&(f[j]!=f[i])]
    if len(j)>=5 and len(set(f[j]))>=2: pm[i]=r[j].mean(0)
z=np.load(RW+"/icemotion.npz"); gx,gy,gd,V=z["x"],z["y"],z["day"],z["v"]; D0=gd[0]; TL=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); X_,Y_=TL.transform(P[:,0]*1000,P[:,1]*1000); I,J=np.clip(np.round((gy[0]-Y_)/75).astype(int),0,143),np.clip(np.round((X_-gx[0])/75).astype(int),0,143)
o=np.arange(-4,5)*75.; q=np.hypot(*np.meshgrid(o,o)); K=((q>100)&(q<=250)).astype("f4")
def ice(off):
    s,n=np.zeros((N,2)),np.zeros(N)
    for d in np.unique(np.concatenate([t+off+k for k in range(1,11)])):
        if d<D0 or d>gd[-1]: continue
        ix=np.flatnonzero((t+off<d)&(t+off>=d-10)); v=V[d-D0].astype("f4"); ok=np.isfinite(v[...,0]); w=fftconvolve(ok.astype("f4"),K,"same")[I[ix],J[ix]]; h=w>2.5; u=np.stack([fftconvolve(np.where(ok,v[...,c],0),K,"same")[I[ix],J[ix]] for c in (0,1)],-1); s[ix[h]]+=u[h]/w[h][:,None]; n[ix[h]]+=1
    return np.where((n>=7)[:,None],s/np.maximum(n,1)[:,None]*10,0.),n>=7
W=Wind(RW,"era5"); wd=lambda off:np.mean([W.at(P[:,0],P[:,1],t+off+k) for k in range(10)],0)*.2; cv=np.asarray(Ice(RW).at(P[:,0],P[:,1],t.astype(float)),float); cv=np.nan_to_num(cv)
U,has=ice(0); U0,_=ice(-365); Q,Q0=wd(0),wd(-365); keep=np.isfinite(pm[:,0])&(has|(cv<.15)); print(f"ice motion or open water and a place mean: {keep.sum()} starts; ice motion {has.mean():.0%}; cover dense (>=86%) {np.mean(cv>=.86):.0%}, open {np.mean(cv<.15):.0%}")
C=cv[:,None]
def left(*M):
    o=np.full((N,2),np.nan); A=np.column_stack([np.ones(N)]+list(M))[keep]; o[keep]=r[keep]-A@np.linalg.lstsq(A,r[keep],rcond=None)[0]; return o
E={"nothing (mean only)":left(),"place":left(pm),"place + ice":left(pm,U*C),"place + wind":left(pm,Q,Q*C),"place + ice + wind":left(pm,U*C,Q,Q*C),"CONTROL place + ice + wind of the year before":left(pm,U0*C,Q0,Q0*C)}

pr=T.query_pairs(800,output_type="ndarray"); dt=np.abs(t[pr[:,0]]-t[pr[:,1]]); ok=(f[pr[:,0]]!=f[pr[:,1]])&keep[pr[:,0]]&keep[pr[:,1]]; same=pr[ok&(dt<=2)]; yr=pr[ok&(np.abs(dt-365)<=5)]; hs=grid_at(np,G,"hs",P)
u,fi=np.unique(f,return_inverse=True)
def ci(e,p):
    if len(p)<80: return f"too few ({len(p)})"
    x,y=e[p[:,0]],e[p[:,1]]; nu,da,db=(x*y).sum(1),(x*x).sum(1),(y*y).sum(1); m=[]; rg=np.random.default_rng(1); ia,ib=fi[p[:,0]],fi[p[:,1]]
    for _ in range(1000): c=np.bincount(rg.integers(0,len(u),len(u)),minlength=len(u)); w=c[ia]*c[ib]; m.append((w*nu).sum()/max(np.sqrt((w*da).sum()*(w*db).sum()),1e-9))
    q=np.percentile(m,[2.5,97.5]); return f"{nu.sum()/np.sqrt(da.sum()*db.sum()):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] ({len(p)} pairs, {len(set(ia)|set(ib))} fam)"
D=lambda p:np.hypot(*(P[p[:,0]]-P[p[:,1]]).T)

p=same[D(same)<200]; e=E["place + ice + wind"]; x,y=e[p[:,0]],e[p[:,1]]; d=pd.DataFrame(dict(k=[" & ".join(sorted((f[i],f[j]))) for i,j in p],n=(x*y).sum(1),a=(x*x).sum(1),b=(y*y).sum(1),dist=D(p),day=t[p[:,0]],w=a.w.values[p[:,0]],h=hs[p[:,0]],sx=P[p[:,0],0],sy=P[p[:,0],1])); g=d.groupby("k").agg(pairs=("n","size"),n=("n","sum"),a=("a","sum"),b=("b","sum"),dist=("dist","median"),h=("h","median"),w=("w","first"),d0=("day","min"),d1=("day","max"),x=("sx","median"),y=("sy","median")); g["match"]=g.n/np.sqrt(g.a*g.b); g["share"]=g.n/g.n.sum(); g=g.sort_values("n",ascending=False); print(len(g),"family pairs"); print(g.head(12)[["pairs","match","share","dist","h","w","d0","d1","x","y"]].round(2).to_string())
m=lambda q:q.n.sum()/np.sqrt(q.a.sum()*q.b.sum())
for k in (1,2,3,5): print(f"without the top {k} family pairs: {m(g.iloc[k:]):+.2f}")
big=g[g.pairs>=5]; print("family pairs with 5+ start pairs:",len(big),"median match",big["match"].median().round(2),"; share above 0:",(big["match"]>0).mean().round(2)); rg=np.random.default_rng(0); b=[np.median(rg.choice(big["match"].values,len(big))) for _ in range(4000)]; print("interval of that median",np.percentile(b,[2.5,97.5]).round(2))
for lo,hi in ((0,50),(50,100),(100,200)): q=d[(d.dist>=lo)&(d.dist<hi)]; gg=q.groupby("k")[["n","a","b"]].sum(); mm=gg.n/np.sqrt(gg.a*gg.b); print(f"{lo}-{hi} km: each family pair equal, mean match {mm.mean():+.2f} (n={len(gg)}), pooled {m(q):+.2f}")
