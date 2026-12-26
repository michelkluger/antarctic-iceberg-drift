"""Does ice motion before the start forecast a departure from the slope? Rule in stopgo/PREREG.md."""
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
OF=[0,365,-365,730,-730,1095,-1095]; WN={"before 10 d":(-12,-2),"before 30 d":(-32,-2),"during 0-30 d (ceiling)":(0,30)}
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
print("(a) signal")
for which,fl in (("old","slope_trigger.parquet"),("new","slope_trigger_new.parquet")):
    d=pd.read_parquet(R+"paper/v3/out/"+fl); SS=daily(d[["x","y"]].values.astype(float),d.day.values.astype(int),which); y=d.dep.values.astype(bool); W=groups(d.fam.values)
    for w in WN:
        F=lambda q:(auc(y[q],SS[0,w][q]),auc(y[q],SS[0,w][q])-np.nanmean([auc(y[q],SS[a,w][q]) for a in OF[1:]])); r=F(np.arange(len(d))); b=np.array([F(q) for q in W]); c=np.nanpercentile(b,[1.25,98.75],axis=0); print(f"  {which} {w:24s} n {np.isfinite(SS[0,w]).sum()} | AUC {r[0]:.2f} [{c[0,0]:.2f}, {c[1,0]:.2f}] | real minus wrong {r[1]:+.2f} [{c[0,1]:+.2f}, {c[1,1]:+.2f}] | corr with during {pd.Series(SS[0,w]).corr(pd.Series(SS[0,'during 0-30 d (ceiling)'])):.2f}")
print("(b) added to the model"); Q=[]
for lab,p,wh in (("1992-1999",R+"out/forces/stopgo/detail_x_C_C_m_v14.npz","old"),("2011-2013",R+"out/forces/stopgo/detail_x_B_B_m_v14.npz","old"),("2014-2017",R+"out/forces/stopgo/detail_x_A_A_m_v14.npz","old"),("2020-2026",R+"out/forces/blind_test/detail_x_G_G_m_final_d30.npz","new")):
    z=np.load(p,allow_pickle=True); x0=z["x0"].astype(float); xe=z["xe"].astype(float); d0=dp(x0); J=np.flatnonzero((z["gpast"].astype(int)==0)&(d0>=500)&(d0<2000)&np.isfinite(xe).all(1)); s0=pos(x0[J]); t=z["day0"][J].astype(int); SS=daily(x0[J],t,wh); q=pd.DataFrame(dict(win=lab,fam=[re.match(r"[a-z]+\d+",str(s).lower())[0] for s in z["seg"][J]],y=(pos(xe[J])-s0>=50),sim=np.clip((pos(z["cl"][J].astype(float))-s0[:,None]>=50).mean(1),1/600,1-1/600)))
    for w in WN: q[w]=SS[0,w]-np.nanmean([SS[a,w] for a in OF[1:]],0)
    Q.append(q)
Q=pd.concat(Q,ignore_index=True); Q["lo"]=np.log(Q.sim/(1-Q.sim)); print("  model's own share: AUC",{w:round(auc(g.y.values,g.sim.values),2) for w,g in Q.groupby("win")})
def fit(X,y): return minimize(lambda b:(np.logaddexp(0,X@b)-y*(X@b)).sum()+.01*(b[1:]**2).sum(),np.zeros(X.shape[1]),method="BFGS").x
for w in WN:
    D=Q[np.isfinite(Q[w])].reset_index(drop=True); y=D.y.values.astype(float); A=np.c_[np.ones(len(D)),D.lo]; B=np.c_[A,D[w]]; g=np.zeros(len(D)); pa=np.zeros(len(D)); pb=pa.copy(); cf=[]
    for k in D.win.unique(): te=(D.win==k).values; ba,bb=fit(A[~te],y[~te]),fit(B[~te],y[~te]); cf.append(round(bb[2],2)); ea,eb=A[te]@ba,B[te]@bb; pa[te],pb[te]=ea,eb; g[te]=(y[te]*eb-np.logaddexp(0,eb))-(y[te]*ea-np.logaddexp(0,ea))
    b=[g[q].mean() for q in groups(D.fam.values)]; c=np.percentile(b,[1.25,98.75]); base=(np.logaddexp(0,pa)-y*pa).mean()
    print(f"  {w:24s} n {len(D)} left {int(y.sum())} | gain {g.mean():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}] on a loss of {base:.3f} | by window",{k:round(g[(D.win==k).values].mean(),4) for k in D.win.unique()},f"| AUC {auc(D.y.values,pa):.2f} -> {auc(D.y.values,pb):.2f} | coefficient per km/day {cf}")
