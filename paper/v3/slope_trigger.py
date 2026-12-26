"""What goes with a departure from the slope? Rule in stopgo/PREREG.md."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")

from scipy.signal import fftconvolve
f=pd.read_parquet(OUT+"tracks.parquet"); T=Tracks(f); z=np.load(RAW+"icemotion.npz"); gxi,gyi,DD,VV=z["x"],z["y"],z["day"],z["v"]; D0,D1=int(DD[0]),int(DD[-1]); assert (np.diff(DD)==1).all()
i=np.flatnonzero((f.day.values%10==0)&(f.past30.values>=15)&(f.day.values>=D0)&(f.day.values<=D1-31)); p=T.P[i]; dd=dp(p); i=i[(dd>=500)&(dd<2000)]; sg,t,p=T.id[i],f.day.values[i],T.P[i]; e=T.at(sg,t+30,1); b=T.at(sg,t-30,1); k=np.isfinite(e).all(1); i,sg,t,p,e,b=i[k],sg[k],t[k],p[k],e[k],b[k]; n=len(i); fam=T.fam[sg]; dep=(pos(e)-pos(p))>=50
gy_,gx_=np.gradient(h,10.); at=lambda A,q:mc(A,[(q[...,1]+5000)/10,(q[...,0]+5000)/10],order=1,mode="nearest")
def fr(q): v=np.stack([at(gx_,q),at(gy_,q)],-1); s=np.hypot(v[:,0],v[:,1]); u=v/np.maximum(s,1e-9)[:,None]; return u,np.c_[-u[:,1],u[:,0]],s                     # offshore, along (coast on the left), steepness
o0,l0,st=fr(p); q=p.copy(); d0=dp(p)
for _ in range(10): o,l,s=fr(q); q=q+10*l+np.clip((d0-dp(q))/np.maximum(s,1),-10,10)[:,None]*o             # follow the contour 100 km ahead
_,l1,_=fr(q); bend=np.degrees(np.arctan2(l0[:,0]*l1[:,1]-l0[:,1]*l1[:,0],(l0*l1).sum(1)))
tl=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); r_=np.arange(-4,5)*75.; rr=np.hypot(*np.meshgrid(r_,r_)); Kn=((rr>100)&(rr<=250)).astype("f4"); X,Y=tl.transform(p[:,0]*1000,p[:,1]*1000); I_,J_=np.clip(np.round((gyi[0]-Y)/75).astype(int),0,143),np.clip(np.round((X-gxi[0])/75).astype(int),0,143)
OF=[0,365,-365,730,-730,1095,-1095]; Sm={a:np.zeros((n,2)) for a in OF}; Nm={a:np.zeros(n) for a in OF}
for d in range(D0,D1+1):
    H_=[(a,w) for a in OF for w in [np.flatnonzero((t+a<d)&(d<=t+a+30))] if len(w)]
    if not H_: continue
    v=VV[d-D0].astype("f4"); fin=np.isfinite(v[...,0]); w_=fftconvolve(fin.astype("f4"),Kn,"same"); c=[fftconvolve(np.where(fin,v[...,m],0),Kn,"same") for m in (0,1)]
    for a,w in H_: g=w_[I_[w],J_[w]]>2.5; w=w[g]; Sm[a][w]+=np.c_[c[0][I_[w],J_[w]],c[1][I_[w],J_[w]]]/w_[I_[w],J_[w]][:,None]; Nm[a][w]+=1
IC={a:np.where((Nm[a]>=20)[:,None],Sm[a]/np.maximum(Nm[a],1)[:,None],np.nan) for a in OF}; off={a:(IC[a]*o0).sum(1) for a in OF}; alo={a:(IC[a]*l0).sum(1) for a in OF}
dt=dates(t); F={"ice offshore":off[0],"ice along":alo[0],"bend towards coast":bend,"steepness":st,"speed along before":((p-b)*l0).sum(1)/30,"length":f.length.values[i],"ice cover":IceCover().at(p,t),"winter":np.isin(dt.month,range(4,11)).astype(float)}
from scipy.stats import rankdata
def auc(y,v): k=np.isfinite(v); y,v=y[k],v[k]; a=y.sum(); return (rankdata(v)[y].sum()-a*(a+1)/2)/(a*(len(y)-a)) if 0<a<len(y) else np.nan
U=np.unique(fam); g=[np.flatnonzero(fam==u) for u in U]; W=[np.concatenate([g[k] for k in rg.integers(0,len(U),len(U))]) for _ in range(2000)]; early=dt.year.values<=2005
print(f"\nstarts {n} families {len(U)} | departures {dep.sum()} from {len(set(fam[dep]))} families")
for nm,v in F.items():
    q=[auc(dep[w],v[w]) for w in W]; print(f"{nm:20s} AUC {auc(dep,v):.2f} [{np.nanpercentile(q,.3):.2f}, {np.nanpercentile(q,99.7):.2f}] | to 2005 {auc(dep[early],v[early]):.2f}, after {auc(dep[~early],v[~early]):.2f} | median left {np.nanmedian(v[dep]):.1f} stayed {np.nanmedian(v[~dep]):.1f} | n {np.isfinite(v).sum()}")
for nm,S_ in (("ice offshore",off),("ice along",alo)):
    fn=lambda w:auc(dep[w],S_[0][w])-np.nanmean([auc(dep[w],S_[a][w]) for a in OF[1:]]); q=[fn(w) for w in W]; print(f"{nm}: wrong years {np.nanmean([auc(dep,S_[a]) for a in OF[1:]]):.2f}, real minus wrong {fn(np.arange(n)):+.2f} [{np.nanpercentile(q,.3):+.2f}, {np.nanpercentile(q,99.7):+.2f}]")
v=off[0]; Q=np.nanpercentile(v,[0,20,40,60,80,100]); print("share leaving by ice offshore, fifths:",[(round(Q[k],1),round(Q[k+1],1),round(dep[(v>=Q[k])&(v<=Q[k+1])].mean(),3)) for k in range(5)])
Q=np.nanpercentile(bend,[0,20,40,60,80,100]); print("share leaving by bend, fifths:",[(round(Q[k]),round(Q[k+1]),round(dep[(bend>=Q[k])&(bend<=Q[k+1])].mean(),3)) for k in range(5)])
pd.DataFrame(dict(berg=f.berg.values[i],fam=fam,day=t,lon=f.lon.values[i],lat=f.lat.values[i],x=p[:,0],y=p[:,1],dep=dep,**{k.replace(" ","_"):v for k,v in F.items()})).to_parquet(R+"paper/v3/out/slope_trigger.parquet")
