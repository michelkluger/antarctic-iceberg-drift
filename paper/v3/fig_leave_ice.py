"""Share of icebergs leaving the slope within 30 days against the ice motion offshore in those days, and the ice of other years. Data: slope_trigger*.py."""
import re,sys,os,numpy as np,pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2"); from common import *
from scipy.ndimage import distance_transform_edt as edt, map_coordinates as mc
rg=np.random.default_rng(7); h=np.abs(G["hs"]); land=~np.isfinite(h); h=np.nan_to_num(h); off=h>1000; S=np.where(off,edt(off),-edt(~off))*10.
def pos(p): return mc(S,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")
dp=lambda p:mc(h,[(p[...,1]+5000)/10,(p[...,0]+5000)/10],order=1,mode="nearest")

from scipy.signal import fftconvolve
from scipy.stats import rankdata
from scipy.optimize import minimize
import warnings; warnings.filterwarnings("ignore")
gy_,gx_=np.gradient(h,10.); at=lambda A,q:mc(A,[(q[...,1]+5000)/10,(q[...,0]+5000)/10],order=1,mode="nearest")
OF=[0,365,-365,730,-730,1095,-1095]; WN={"during 0-30 d (ceiling)":(0,30)}
tl=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True)
def daily(p,t,which):                                    # ring-mean ice motion offshore, one value per start, year offset and window
    z=np.load(RAW+("icemotion.npz" if which=="old" else "icemotion_nrt_all.npz")); gx,gy,DD,VV=z["x"],z["y"],z["day"],z["v"]; SX,SY=np.diff(gx[:2])[0],np.diff(gy[:2])[0]; r=np.arange(-4,5)*abs(SX); rr=np.hypot(*np.meshgrid(r,r)); Kn=((rr>100)&(rr<=250)).astype("f4")
    X,Y=tl.transform(p[:,0]*1000,p[:,1]*1000) if which=="old" else (p[:,0],p[:,1]); I=np.clip(np.round((Y-gy[0])/SY).astype(int),0,len(gy)-1); J=np.clip(np.round((X-gx[0])/SX).astype(int),0,len(gx)-1)
    u=np.stack([at(gx_,p),at(gy_,p)],-1); u/=np.maximum(np.hypot(*u.T),1e-9)[:,None]; n=len(p); S={(a,w):np.zeros(n) for a in OF for w in WN}; N={k:np.zeros(n) for k in S}
    for m,d in enumerate(DD.astype(int)):
        H=[(a,w,q) for a in OF for w,(b,e) in WN.items() for q in [np.flatnonzero((t+a+b<d)&(d<=t+a+e))] if len(q)]
        if not H: continue
        v=VV[m].astype("f4"); fin=np.isfinite(v[...,0]); w_=fftconvolve(fin.astype("f4"),Kn,"same"); c=[fftconvolve(np.where(fin,v[...,k],0),Kn,"same") for k in (0,1)]
        for a,w,q in H: q=q[w_[I[q],J[q]]>2.5]; S[a,w][q]+=(c[0][I[q],J[q]]*u[q,0]+c[1][I[q],J[q]]*u[q,1])/w_[I[q],J[q]]; N[a,w][q]+=1
    return {k:np.where(N[k]>=.65*(WN[k[1]][1]-WN[k[1]][0]),S[k]/np.maximum(N[k],1),np.nan) for k in S}
def auc(y,v): k=np.isfinite(v); y,v=y[k],v[k]; a=y.sum(); return (rankdata(v)[y].sum()-a*(a+1)/2)/(a*(len(y)-a)) if 0<a<len(y) else np.nan
def groups(fa): U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]; return [np.concatenate([g[k] for k in rg.integers(0,len(U),len(U))]) for _ in range(2000)]
C_=R+"paper/v3/out/leave_ice_strict.parquet"   # from slope_strict.py
d=pd.read_parquet(C_); d=d[np.isfinite(d.real)].reset_index(drop=True); y=d.dep.values.astype(float); W=groups(d.fam.values); E=[-99,-1,0,1,2,3,4,99]; X=[-1.5,-.5,.5,1.5,2.5,3.5,4.6]
def sh(v,q): return np.array([y[q][(v[q]>=a)&(v[q]<b)].mean() for a,b in zip(E[:-1],E[1:])])
al=np.arange(len(d)); v=d.real.values; r=sh(v,al); ci=np.nanpercentile([sh(v,q) for q in W],[2.5,97.5],axis=0); wr=np.mean([sh(d[f"w{a}"].values,al) for a in OF[1:]],0); n=[int(((v>=a)&(v<b)).sum()) for a,b in zip(E[:-1],E[1:])]; print("n",n,"real",r.round(3),"other years",wr.round(3),"ci",ci.round(3).tolist())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.family":"Arial","font.size":9}); INK="#1f2328"
fig,a=plt.subplots(figsize=(4.7,3.3)); a.fill_between(X,100*ci[0],100*ci[1],color="#1f77b4",alpha=.16,lw=0); a.plot(X,100*wr,color="#8b959e",lw=1.6,marker="o",ms=4.5,mec="white"); a.plot(X,100*r,color="#1f77b4",lw=2,marker="o",ms=6.5,mec="white",mew=1)
a.set(ylim=(0,None),xticks=X,xticklabels=["over 1","0–1","0–1","1–2","2–3","3–4","over 4"],xlabel="Speed of the ice (km per day)",ylabel="Icebergs leaving the slope\nwithin 30 days (%)"); top=100*np.nanmax(ci); a.set_ylim(0,top*1.38); a.plot([0,0],[0,top*1.02],color="#8b959e",lw=.9,ls=(0,(1,2)),zorder=0)
for x0_,x1_,tx,ha in ((-.12,-1.35,"towards the coast","right"),(.12,1.35,"out to sea","left")): a.annotate("",xy=(x1_,top*.9),xytext=(x0_,top*.9),arrowprops=dict(arrowstyle="-|>,head_width=.28,head_length=.5",lw=2.2,color=INK,shrinkA=0,shrinkB=0)); a.text(x0_,top*.94,tx,ha=ha,va="bottom",fontsize=8.5,color=INK); a.spines[["top","right"]].set_visible(False); a.tick_params(length=3,color="#8b959e")
from matplotlib.lines import Line2D
a.legend(handles=[Line2D([],[],color="#1f77b4",marker="o",lw=2,ms=6,mec="white",label="ice of the same 30 days"),Line2D([],[],color="#8b959e",marker="o",lw=1.6,ms=4.5,mec="white",label="ice of other years, same dates")],loc="upper left",frameon=False,fontsize=8.5); fig.tight_layout()
for e in ("png","pdf"): fig.savefig(R+f"paper/v3/out/leave_ice.{e}",dpi=300)
