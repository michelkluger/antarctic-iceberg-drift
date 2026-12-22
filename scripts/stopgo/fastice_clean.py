
"""Screen from saved forecasts: (1) is SFI's miss shared with nearby bergs / past miss, (2) blends, (3) adversary: classifier real-vs-simulated, used to reweight the cloud."""
import sys, numpy as np, pandas as pd, os
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from bathy import grid_at
R="C:/Users/miche/iceberg-drift/"; O=R+"out/forces/"
Bz=np.load(R+"raw/bathy/depth_3031_10km.npz"); GRID={k:Bz[k].astype(float) for k in Bz.files}; print("grid",list(GRID))
fx=pd.read_parquet(O+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True)
FAM=fx.groupby("seg").family.first()
L=lambda w,r: dict(np.load(f"{O}detail_x_{w}_{r}.npz",allow_pickle=True))
fam=lambda z: FAM.reindex(z["seg"]).fillna("?").to_numpy(object)
def ci(ea,eb,f,n=1000):
    rng=np.random.default_rng(0); u=np.unique(f); ix={k:np.flatnonzero(f==k) for k in u}; b=[]
    for _ in range(n):
        j=np.concatenate([ix[k] for k in rng.choice(u,len(u))]); b.append(np.median(eb[j])-np.median(ea[j]))
    return f"{np.median(ea):.1f}->{np.median(eb):.1f} ({np.percentile(b,2.5):+.1f}..{np.percentile(b,97.5):+.1f})"
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score
def ctx(z,dd):
    b=fx[["seg","day","x","y"]].copy(); b["day"]+=dd; q=pd.DataFrame({"seg":z["seg"].astype(str),"day":z["day0"].astype("int64"),"i":range(len(z["seg"]))}).sort_values("day"); b["day"]=b["day"].astype("int64"); b["seg"]=b.seg.astype(str)
    m=pd.merge_asof(q,b.sort_values("day"),on="day",by="seg",direction="backward",tolerance=3).sort_values("i"); return z["x0"]-m[["x","y"]].values
def prep(z):
    m=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"].astype(float),"D")).month.values; d30,d10=ctx(z,30),ctx(z,10)
    return np.c_[z["x0"],np.cos(2*np.pi*m/12),np.sin(2*np.pi*m/12),grid_at(np,GRID,"hs",z["x0"]),d30,d10,np.hypot(*d30.T),np.hypot(*d10.T)]
def F(C,x0,E):       # C (N,c) context, E (N,2) endpoint
    u=E-x0; sp=np.hypot(*u.T); r=np.maximum(C[:,10],1e-6); a=(u*C[:,7:9]).sum(1)/r; b=(u[:,0]*C[:,8]-u[:,1]*C[:,7])/r
    return np.c_[C,u,sp,a,b,grid_at(np,GRID,"h",E),grid_at(np,GRID,"hs",E)]
NM=["x","y","cos","sin","depth0","d30x","d30y","d10x","d10y","s30","s10","ux","uy","dist","along","across","depthEnd","depthEndS"]
def train(z,C,sel,K=20,seed=0):
    rng=np.random.default_rng(seed); i=np.flatnonzero(sel); j=np.repeat(i,K); p=rng.integers(0,300,len(j))
    X=np.r_[F(C[i],z["x0"][i],z["xe"][i]),F(C[j],z["x0"][j],z["cl"][j,p].astype(float))]; y=np.r_[np.ones(len(i)),np.zeros(len(j))]; W=np.r_[np.ones(len(i)),np.full(len(j),1/K)]
    return H(max_iter=120,learning_rate=0.05,max_leaf_nodes=8,min_samples_leaf=200,l2_regularization=10,random_state=0).fit(X,y,sample_weight=W)
def gm(c,w,it=40):
    m=(c*w[...,None]).sum(1)
    for _ in range(it):
        q=w/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
def es(c,w,y):
    a=(np.hypot(*(c-y[:,None]).transpose(2,0,1))*w).sum(1); b=np.array([w[n]@np.hypot(c[n,:,None,0]-c[n,None,:,0],c[n,:,None,1]-c[n,None,:,1])@w[n] for n in range(len(c))]); return a-.5*b
def cim(d,f,n=2000):                      # mean paired difference, family-block CI
    rng=np.random.default_rng(0); u,iv=np.unique(f.astype(str),return_inverse=True); s=np.bincount(iv,d); c=np.bincount(iv); J=rng.integers(0,len(u),(n,len(u))); b=s[J].sum(1)/c[J].sum(1)
    return f"{d.mean():+.2f} ({np.percentile(b,2.5):+.2f}..{np.percentile(b,97.5):+.2f})"
def esu(c,y): return es(c,np.full(c.shape[:2],1/c.shape[1]),y)
def boot(num,den,f,n=1000):
    rng=np.random.default_rng(0); u,i=np.unique(f.astype(str),return_inverse=True); a,b=np.bincount(i,num),np.bincount(i,den); J=rng.integers(0,len(u),(n,len(u))); r=a[J].sum(1)/np.maximum(b[J].sum(1),1e-9); return f"{num.sum()/max(den.sum(),1e-9):.2f} [{np.percentile(r,2.5):.2f},{np.percentile(r,97.5):.2f}]"
d=fx.copy(); FM=FAM
def shift(dd):
    b=d[["seg","day","x","y"]].copy(); b["day"]-=dd; m=d[["seg","day"]].reset_index().sort_values("day"); r=pd.merge_asof(m,b.sort_values("day"),on="day",by="seg",direction="nearest",tolerance=2).set_index("index").sort_index(); return r[["x","y"]].values
X=d[["x","y"]].values; P={k:shift(k) for k in (-30,30,60,90)}; D=lambda a,b:np.hypot(*(a-b).T)
past=D(X,P[-30]); n1=D(P[30],X); n2=D(P[60],P[30]); ok=np.isfinite(past)&np.isfinite(n1)&np.isfinite(n2)&(d.day.values%10==0)
yrs=(pd.Timestamp("1976-01-01")+pd.to_timedelta(d.day,"D")).dt; mon=yrs.month.values; year=yrs.year.values; hh=grid_at(np,GRID,"hs",X); h30=np.full(len(d),np.nan); q=np.isfinite(P[30][:,0]); h30[q]=grid_at(np,GRID,"hs",P[30][q]); fa=d.family.to_numpy(object).astype(str)
rel=ok&(past<15)&(n1>25); mov=ok&(past>25)&(n1>25)
st=ok&(past<15)&(year>=2000); LN=d.length_nm.values*1.852; ang=np.degrees(np.arctan2(d.x.values,d.y.values))
nm=np.zeros(len(d))   # days stuck so far
sg=d.seg.to_numpy(object); dy=d.day.values; ps=past<15
since=np.full(len(d),np.nan); cur=None
for i in range(len(d)):
    if i==0 or sg[i]!=sg[i-1]: cur=None
    if ps[i]: cur=dy[i] if cur is None else cur; since[i]=dy[i]-cur
    elif np.isfinite(past[i]): cur=None

FK="\n_sg=d.seg.astype(str).values; _e={s:g.index.values for s,g in d.groupby(_sg)}; fake=np.zeros(len(d),bool)\nfor _i in np.flatnonzero(ok&(past<15)&(n1>25)):                                   # recorded move made mostly in one step: counted as not a release (rule and its error rates: PREREG.md)\n    _j=_e[_sg[_i]]; _j=_j[(dy[_j]>=dy[_i])&(dy[_j]<=dy[_i]+33)]; _p=X[_j]; fake[_i]=np.hypot(*np.diff(_p,axis=0).T).max()>=.5*np.hypot(*(_p-_p[0]).T).max()\nprint(\"one-step moves among recorded leavers:\",f\"stuck <90 d {fake[ok&(past<15)&(since<90)&(n1>25)].mean():.0%}, >=90 d {fake[ok&(past<15)&(since>=90)&(n1>25)].mean():.0%}\",\"by period\",{f\"{a}-{b}\":f\"{fake[ok&(past<15)&(since>=90)&(n1>25)&(year>=a)&(year<=b)].mean():.0%}\" for a,b in ((1992,1999),(2000,2008),(2009,2013),(2014,2026))})\n"; exec(FK)
fg=np.load(R+"raw/fastice_nic.npz"); n,STEP,LIM=int(fg["n"]),float(fg["step"]),float(fg["lim"]); cd=fg["day"]; o_=np.argsort(cd); cd=cd[o_]; un=lambda k: np.unpackbits(fg_f[o_[k]],count=n*n).reshape(n,n).astype("f4"); fg_f=fg["fast"]; fg_i=fg["ice"]
area=np.array([un(k).sum()*STEP**2/1e3 for k in range(len(cd))]); cy=(pd.Timestamp("1976-01-01")+pd.to_timedelta(cd,"D")).year.values; print("fast ice 1000 km2 per chart year, median (min)",{int(y):f"{np.median(area[cy==y]):.0f} ({area[cy==y].min():.0f})" for y in np.unique(cy)})
good=area>50; print("charts dropped for no coastal-ice code:",int((~good).sum())); gk=np.flatnonzero(good); gd=cd[gk]
sea=np.mean([np.unpackbits(fg_i[o_[k]],count=n*n).reshape(n,n) for k in gk[::4]],0)>.15
from scipy.signal import fftconvolve
r_=np.hypot(*np.mgrid[-10:11,-10:11])*STEP; ring=((r_>=15)&(r_<=50)).astype("f4"); den=fftconvolve(sea.astype("f4"),ring,"same")
def ij(xy): return np.clip(((LIM-xy[:,1])/STEP).astype(int),0,n-1),np.clip(((xy[:,0]+LIM)/STEP).astype(int),0,n-1)
S0=np.flatnonzero(ok&(past<15)&(year>=2003)); XY=X[S0]; DY=dy[S0]; ri,ci_=ij(XY); wet=den[ri,ci_]; print("stuck starts 2003+",len(S0),"with sea around",int((wet>30).sum()))
allf={}                                                                         # share of fast ice in the ring for every start x chart it needs
def share(day):                                                                 # latest usable chart at or before the day, at most 35 d old
    k=np.searchsorted(gd,day,side="right")-1; good_=(k>=0)&(day-gd[np.maximum(k,0)]<=35); s=np.full(len(day),np.nan)
    for c in np.unique(k[good_]):
        if c not in allf: allf[c]=fftconvolve(un(gk[c])*sea,ring,"same")[ri,ci_]
        q=good_&(k==c); s[q]=allf[c][q]/np.maximum(wet[q],1)
    s[wet<=30]=np.nan; return s
now=share(DY); ago=share(DY-30); gone=(n1[S0]>25)&~fake[S0]; M_=mon[S0]; Y_=year[S0]; A_=np.digitize(since[S0],[90,365]); F_=fa[S0]
oth=np.stack([share(DY+365*q) for q in (-3,-2,-1,1,2,3)]); plc=np.nanmean(oth,0)
strat=lambda *a: np.unique(np.stack(a,1),axis=0,return_inverse=True)[1].ravel()
def rr(e,u,s,f,B=2000):                                                         # Mantel-Haenszel ratio of leaving chance, e vs u, within strata; family bootstrap
    k=e|u; e,y,s,f=e[k],gone_[k],s[k],f[k]; uf,fi=np.unique(f,return_inverse=True); ns=s.max()+1
    T=np.zeros((4,len(uf),ns)); [np.add.at(T[q],(fi[m],s[m]),1) for q,m in enumerate((e&y,e,~e&y,~e))]
    def est(w): a,n1_,c,n0=[np.tensordot(w,t,1) for t in T]; N=np.maximum(n1_+n0,1); return (a*n0/N).sum(-1)/np.maximum((c*n1_/N).sum(-1),1e-9)
    J=np.random.default_rng(0).multinomial(len(uf),np.ones(len(uf))/len(uf),B).astype(float); b=est(J)
    return f"{est(np.ones(len(uf))):.2f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}]  leave {e[y].sum()}/{e.sum()} vs {(~e&y).sum()}/{(~e).sum()}, families {len(uf)}"
gone_=gone; H=now>=.5; NH=now<.5; st0=strat(M_,A_)
print("self-check: ratio of a random split",rr(np.random.default_rng(1).random(len(H))<.5,np.ones(len(H),bool),st0,F_)[:18])
print("usable",int(np.isfinite(now).sum()),"held now by month",{int(m):f"{np.nanmean(H[(M_==m)&np.isfinite(now)]):.0%}" for m in range(1,13)})
print("a. held vs not held, same month and stuck age:",rr(H,NH,st0,F_))
for lab,k in (("2003-2012",Y_<=2012),("2013-2023",Y_>=2013),("Oct-Mar",np.isin(M_,[10,11,12,1,2,3])),("Apr-Sep",~np.isin(M_,[10,11,12,1,2,3])),("stuck <90 d",A_==0),("90-365 d",A_==1),(">365 d",A_==2)): print("   ",lab,rr(H&k,NH&k,st0,F_))
print("a. dose:",{f"{lo}-{hi}":f"{gone[(now>=lo)&(now<hi)].mean():.3f} (n {((now>=lo)&(now<hi)).sum()})" for lo,hi in ((0,.05),(.05,.25),(.25,.5),(.5,.75),(.75,.95),(.95,1.01))})
b1=(ago>=.5)&NH; b0=(ago>=.5)&H; print("b. broke up in the last 30 d vs still held:",rr(b1,b0,st0,F_)); print("   newly frozen in vs still open:",rr((ago<.5)&H,(ago<.5)&NH,st0,F_))
print("placebo a (other years' ice, same place and date):",rr(plc>=.5,plc<.5,st0,F_)); pb=np.digitize(np.nan_to_num(plc),[.05,.35,.65,.95])
print("a within places that usually have the same ice:",rr(H,NH,strat(M_,A_,pb),F_)); print("b within the same:",rr(b1,b0,strat(M_,A_,pb),F_))
su=np.isin(M_,[10,11,12,1,2,3])
for lab,k in (("all",np.isfinite(now)),("held",H),("not held",NH),("never ice nearby",now<.05)): print("c. Oct-Mar / Apr-Sep,",lab,rr(su&k,~su&k,A_,F_))
0 and np.savez(R+"out/forces/stopgo/fastice_starts.npz",i=S0,now=now,ago=ago,plc=plc)
