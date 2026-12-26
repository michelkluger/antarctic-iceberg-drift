"""slope_ice_before.py, slope_shape.py and fig_leave_ice.py with a strict definition of the slope. Rule in stopgo/PREREG.md."""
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
ST=lambda p:(dp(p)>=500)&(dp(p)<2000)&(np.abs(pos(p))<=50)
LV=lambda p0,p1:(pos(p1)-p0>=50)&(dp(p1)>2000)
Tk=pd.read_parquet(OUT+"tracks.parquet").drop_duplicates(["berg","day"]).set_index(["berg","day"])[["x","y"]]; KEEP=[]
print("(a) signal")
for which,fl in (("old","slope_trigger.parquet"),("new","slope_trigger_new.parquet")):
    d=pd.read_parquet(R+"paper/v3/out/"+fl); n0=len(d); d=d[ST(d[["x","y"]].values.astype(float))].reset_index(drop=True); e=np.full((len(d),2),np.nan)
    for o_ in (0,-1,1): q_=Tk.reindex(pd.MultiIndex.from_arrays([d.berg,d.day+30+o_])).values.astype(float); m_=np.isnan(e[:,0]); e[m_]=q_[m_]
    ok_=np.isfinite(e[:,0]); old_=d.dep.copy(); d["dep"]=np.where(ok_,LV(pos(d[["x","y"]].values.astype(float)),np.nan_to_num(e)),False); print(which,"starts",n0,"->",len(d),"families",d.fam.nunique(),"no end",int((~ok_).sum()),"departures",int(old_.sum()),"->",int(d.dep.sum()),"from",d.fam[d.dep].nunique(),"families")
    SS=daily(d[["x","y"]].values.astype(float),d.day.values.astype(int),which); y=d.dep.values.astype(bool); d["real"]=SS[0,"during 0-30 d (ceiling)"]; [d.__setitem__(f"w{a}",SS[a,"during 0-30 d (ceiling)"]) for a in OF[1:]]; KEEP.append(d); W=groups(d.fam.values)
    for w in WN:
        F=lambda q:(auc(y[q],SS[0,w][q]),auc(y[q],SS[0,w][q])-np.nanmean([auc(y[q],SS[a,w][q]) for a in OF[1:]])); r=F(np.arange(len(d))); b=np.array([F(q) for q in W]); c=np.nanpercentile(b,[1.25,98.75],axis=0); print(f"  {which} {w:24s} n {np.isfinite(SS[0,w]).sum()} | AUC {r[0]:.2f} [{c[0,0]:.2f}, {c[1,0]:.2f}] | real minus wrong {r[1]:+.2f} [{c[0,1]:+.2f}, {c[1,1]:+.2f}] | corr with during {pd.Series(SS[0,w]).corr(pd.Series(SS[0,'during 0-30 d (ceiling)'])):.2f}")
print("(b) added to the model"); Q=[]
for lab,p,wh in (("1992-1999",R+"out/forces/stopgo/detail_x_C_C_m_v14.npz","old"),("2011-2013",R+"out/forces/stopgo/detail_x_B_B_m_v14.npz","old"),("2014-2017",R+"out/forces/stopgo/detail_x_A_A_m_v14.npz","old"),("2020-2026",R+"out/forces/blind_test/detail_x_G_G_m_final_d30.npz","new")):
    z=np.load(p,allow_pickle=True); x0=z["x0"].astype(float); xe=z["xe"].astype(float); d0=dp(x0); J=np.flatnonzero((z["gpast"].astype(int)==0)&ST(x0)&np.isfinite(xe).all(1)); s0=pos(x0[J]); t=z["day0"][J].astype(int); SS=daily(x0[J],t,wh); q=pd.DataFrame(dict(win=lab,fam=[re.match(r"[a-z]+\d+",str(s).lower())[0] for s in z["seg"][J]],y=LV(s0,xe[J]),sim=np.clip(LV(s0[:,None],z["cl"][J].astype(float)).mean(1),1/600,1-1/600)))
    for w in WN: q[w]=SS[0,w]-np.nanmean([SS[a,w] for a in OF[1:]],0)
    Q.append(q)
Q=pd.concat(Q,ignore_index=True); Q["lo"]=np.log(Q.sim/(1-Q.sim)); print("  model's own share: AUC",{w:round(auc(g.y.values,g.sim.values),2) for w,g in Q.groupby("win")})
def fit(X,y): return minimize(lambda b:(np.logaddexp(0,X@b)-y*(X@b)).sum()+.01*(b[1:]**2).sum(),np.zeros(X.shape[1]),method="BFGS").x
for w in WN:
    D=Q[np.isfinite(Q[w])].reset_index(drop=True); y=D.y.values.astype(float); A=np.c_[np.ones(len(D)),D.lo]; B=np.c_[A,D[w]]; g=np.zeros(len(D)); pa=np.zeros(len(D)); pb=pa.copy(); cf=[]
    for k in D.win.unique(): te=(D.win==k).values; ba,bb=fit(A[~te],y[~te]),fit(B[~te],y[~te]); cf.append(round(bb[2],2)); ea,eb=A[te]@ba,B[te]@bb; pa[te],pb[te]=ea,eb; g[te]=(y[te]*eb-np.logaddexp(0,eb))-(y[te]*ea-np.logaddexp(0,ea))
    b=[g[q].mean() for q in groups(D.fam.values)]; c=np.percentile(b,[1.25,98.75]); base=(np.logaddexp(0,pa)-y*pa).mean()
    print(f"  {w:24s} n {len(D)} left {int(y.sum())} | gain {g.mean():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}] on a loss of {base:.3f} | by window",{k:round(g[(D.win==k).values].mean(),4) for k in D.win.unique()},f"| AUC {auc(D.y.values,pa):.2f} -> {auc(D.y.values,pb):.2f} | coefficient per km/day {cf}")

A_=pd.concat(KEEP,ignore_index=True).drop_duplicates(["berg","day"]).reset_index(drop=True); A_.to_parquet(R+"paper/v3/out/leave_ice_strict.parquet"); k=np.isfinite(A_.real); y=A_.dep.values; v=A_.real.values; print("(c) all years",int(k.sum()),"families",A_.fam[k].nunique(),"departures",int(y[k].sum()),"AUC",round(auc(y,v),2),"wrong",round(np.mean([auc(y,A_[f"w{a}"].values) for a in OF[1:]]),2))
for E_ in ([-99,1.2,2.4,99],[-99,-1,0,1,2,3,4,99],[-99,0,2,4,99]): print("  ",[(a,b,int(y[(v>=a)&(v<b)].sum()),int(((v>=a)&(v<b)).sum()),round(100*y[(v>=a)&(v<b)].mean(),1)) for a,b in zip(E_[:-1],E_[1:])])
print("(d) within 20 km across the slope after 90 days")
for lab,p in (("2020-2026",R+"out/forces/blind_test/detail_x_G_G_m_paths_d90"),("2014-2017",R+"out/forces/stopgo/detail_x_A_A_m_v14_d90"),("2011-2013",R+"out/forces/stopgo/detail_x_B_B_m_v14_d90"),("1992-1999",R+"out/forces/stopgo/detail_x_C_C_m_v14_d90")):
    Z={l:np.load(p+("" if l==90 else f"_h{l}")+".npz",allow_pickle=True) for l in (30,60,90)}; D_={l:{k_:n for n,k_ in enumerate(zip(Z[l]["seg"].astype(str),Z[l]["day0"].astype(int)))} for l in Z}; K=[k_ for k_ in D_[90] if k_ in D_[30] and k_ in D_[60]]; ix={l:np.array([D_[l][k_] for k_ in K]) for l in Z}
    x0=Z[90]["x0"][ix[90]].astype(float); E=[x0]+[Z[l]["xe"][ix[l]].astype(float) for l in (30,60,90)]; mv=Z[90]["gpast"][ix[90]].astype(int)==0; J=np.flatnonzero(mv&ST(x0)&np.isfinite(np.hstack(E)).all(1)); s0=pos(x0[J]); fa=np.array([re.match(r"[a-z]+\d+",K[n][0].lower())[0] for n in J]); C=[Z[l]["cl"][ix[l]][J].astype(float) for l in (30,60,90)]; C=[np.repeat(x0[J][:,None],C[0].shape[1],1)]+C
    go=np.min([np.hypot(*(E[m+1][J]-E[m][J]).T) for m in range(3)],0)>=15; gs=np.min([np.hypot(*np.moveaxis(C[m+1]-C[m],-1,0)) for m in range(3)],0)>=15; r=pos(E[3][J])-s0; s=pos(C[3])-s0[:,None]; W=groups(fa)
    for nm,a_,b_ in (("all",np.ones(len(J),bool),np.ones(s.shape,bool)),("free throughout",go,gs)):
        for t_,fn in (("within 20 km",lambda v:abs(v)<=20),("over 50 km offshore",lambda v:v>50)):
            F=lambda w:(fn(r[w])[a_[w]].mean(),(fn(s[w])&b_[w]).sum()/b_[w].sum()); q=F(np.arange(len(J))); B_=[(lambda u:u[0]-u[1])(F(w)) for w in W]; print(f"  {lab} {nm:16s} {t_:20s} n {int(a_.sum())} real {q[0]:.2f} simulated {q[1]:.2f} | {q[0]-q[1]:+.2f} [{np.nanpercentile(B_,2.5):+.2f}, {np.nanpercentile(B_,97.5):+.2f}]")
