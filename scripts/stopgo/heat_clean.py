"""heat.py on cleaner releases.
Screen from saved forecasts: (1) is SFI's miss shared with nearby bergs / past miss, (2) blends, (3) adversary: classifier real-vs-simulated, used to reweight the cloud."""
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

import glob
FK="\n_sg=d.seg.astype(str).values; _e={s:g.index.values for s,g in d.groupby(_sg)}; fake=np.zeros(len(d),bool)\nfor _i in np.flatnonzero(ok&(past<15)&(n1>25)):                                   # recorded move made mostly in one step: counted as not a release (rule and its error rates: PREREG.md)\n    _j=_e[_sg[_i]]; _j=_j[(dy[_j]>=dy[_i])&(dy[_j]<=dy[_i]+33)]; _p=X[_j]; fake[_i]=np.hypot(*np.diff(_p,axis=0).T).max()>=.5*np.hypot(*(_p-_p[0]).T).max()\nprint(\"one-step moves among recorded leavers:\",f\"stuck <90 d {fake[ok&(past<15)&(since<90)&(n1>25)].mean():.0%}, >=90 d {fake[ok&(past<15)&(since>=90)&(n1>25)].mean():.0%}\",\"by period\",{f\"{a}-{b}\":f\"{fake[ok&(past<15)&(since>=90)&(n1>25)&(year>=a)&(year<=b)].mean():.0%}\" for a,b in ((1992,1999),(2000,2008),(2009,2013),(2014,2026))})\n"
"""Why do long-stuck bergs leave in summer? 1: is it real (still away 60 d later; US National Ice Center positions agree). 2: shape by month."""
from pyproj import Transformer; T_=Transformer.from_crs(4326,3031,always_xy=True); rows=[]
for f in glob.glob(R+"raw/usnic_archive/*.csv"):
    try: q=pd.read_csv(f,encoding="latin1"); q.columns=[c.strip() for c in q.columns]; rows.append(q[["Iceberg","Latitude","Longitude","Last Update"]])
    except Exception as e: pass
U=pd.concat(rows); U["t"]=pd.to_datetime(U["Last Update"],format="mixed",errors="coerce"); U=U.dropna(subset=["t","Latitude","Longitude"]); U["n"]=U.Iceberg.astype(str).str.strip().str.upper(); U["day"]=(U.t-pd.Timestamp("1976-01-01")).dt.days; U["Latitude"]=pd.to_numeric(U.Latitude,errors="coerce"); U["Longitude"]=pd.to_numeric(U.Longitude,errors="coerce"); U=U.dropna(subset=["Latitude","Longitude"]).drop_duplicates(["n","day"]); ux,uy=T_.transform(U.Longitude.values,U.Latitude.values); U["ux"],U["uy"]=np.array(ux)/1000,np.array(uy)/1000

L_=ok&(past<15)&(since>=90); exec(FK); go=L_&(n1>25)&~fake; su=np.isin(mon,[10,11,12,1,2,3]); d60=D(P[60],X)
print("long-stuck starts",L_.sum(),"leave",go.sum(),"bergs",len(set(d.name.values[go])))
for lab,s in (("Oct-Mar",su),("Apr-Sep",~su)):
    k=go&s; print(f"1. {lab}: leaves {k.sum()}, still >15 km away at 60 d {(d60[k]>15).mean():.0%} {boot((d60[k]>15)*1.,np.ones(k.sum()),fa[k])}")
G_={n_:g_.sort_values("day") for n_,g_ in U.groupby("n")}; nmU=d.name.astype(str).str.upper().values
def nicmove(i):
    g_=G_.get(nmU[i]); 
    if g_ is None: return np.nan
    t=g_.day.values; a=np.flatnonzero((t<=dy[i]+2)&(t>=dy[i]-15)); b=np.flatnonzero((t>=dy[i]+20)&(t<=dy[i]+60))
    if not len(a) or not len(b): return np.nan
    p=g_[["ux","uy"]].values; return np.hypot(*(p[b[-1]]-p[a[-1]]))
N_=np.full(len(d),np.nan); ii=np.flatnonzero(L_); N_[ii]=[nicmove(i) for i in ii]; h=np.isfinite(N_)
for lab,s in (("Oct-Mar",su),("Apr-Sep",~su)):
    k=go&s&h; q=L_&~(n1>25)&s&h; print(f"   {lab}: ice centre also moved >15 km: leavers {(N_[k]>15).mean():.0%} of {k.sum()} (fam {len(set(fa[k]))}); stayers {(N_[q]>15).mean():.0%} of {q.sum()}")
k=L_&h; print("   season ratio by BYU",f"{(n1[k&su]>25).mean()/(n1[k&~su]>25).mean():.2f}","and by the ice centre alone",f"{(N_[k&su]>25).mean()/(N_[k&~su]>25).mean():.2f}",f"({(N_[k&su]>25).sum()}/{(k&su).sum()} vs {(N_[k&~su]>25).sum()}/{(k&~su).sum()})")
print("2. chance to leave in the next 30 d, by start month"); 
for m_ in (7,8,9,10,11,12,1,2,3,4,5,6): k=L_&(mon==m_); print("  ",m_,boot((n1[k]>25)*1.,np.ones(k.sum()),fa[k]),"n",k.sum(),"leave",(n1[k]>25).sum())
for lab,k0 in (("to 2008",year<=2008),("2009+",year>=2009)): print("  ",lab,{int(q[0]):f"{(n1[L_&k0&np.isin(mon,q)]>25).mean():.3f}" for q in ((7,8,9),(10,11,12),(1,2,3),(4,5,6))},"keys = first month of quarter")

print("== follow-up: who is right?"); rows=[]
bx=X; ends=P[30]
for i in np.flatnonzero(go):
    g_=G_.get(nmU[i])
    if g_ is None: continue
    t=g_.day.values; p=g_[["ux","uy"]].values; a=np.flatnonzero((t<=dy[i]+2)&(t>=dy[i]-20)); b=np.flatnonzero((t>=dy[i]+28)&(t<=dy[i]+75))
    if not len(a) or not len(b): continue
    a0=p[a[-1]]; A,B=X[i],ends[i]; db=np.hypot(*(p[b]-B).T); j=b[np.argmin(db)]; bB,bA=db.min(),np.hypot(*(p[b]-A).T).min(); aA,aB=np.hypot(*(a0-A)),np.hypot(*(a0-B)); frozen=(np.abs(p[b]-a0).max()<.01)
    kind="confirmed" if aA<25 and np.hypot(*(p[j]-a0))>15 and bB<25 else "BYU was wrong before" if aB<25 and aA>25 else "ice centre repeats old position" if frozen else "ice centre says still there" if bA<15 else "moved, but positions differ" if np.hypot(*(p[j]-a0))>15 else "unclear"
    rows.append((kind,su[i],dy[i],d.name.values[i],mon[i],year[i],round(n1[i]),round(aA),round(aB),round(bA),round(bB),d60[i],fa[i]))
Z=pd.DataFrame(rows,columns="kind summer day name mon year km aA aB bA bB d60 f".split()); print(pd.crosstab(Z.kind,Z.summer.map({True:"Oct-Mar",False:"Apr-Sep"}))); print(Z.sort_values("kind").drop(columns=["summer","f"]).to_string(max_rows=130))
ts=d.day.values; ev=[]                                                            # distinct release events: one per berg per 60 d
last={}
for i in np.flatnonzero(go):
    if dy[i]-last.get(d.name.values[i],-999)>60: ev.append(i)
    last[d.name.values[i]]=dy[i]
ev=np.array(ev); print("distinct releases",len(ev),"Oct-Mar",su[ev].sum(),"by month",pd.Series(mon[ev]).value_counts().sort_index().to_dict())
step=np.r_[np.nan,np.hypot(*np.diff(X,axis=0).T)]; mx=[]
sgx=d.seg.astype(str).values
for i in ev: j=np.arange(i,min(i+45,len(d))); j=j[(sgx[j]==sgx[i])&(dy[j]<=dy[i]+30)]; q=np.nan_to_num(step[j[1:]]); mx.append((q.max()/max(n1[i],1),q.max()))
mx=np.array(mx); print("share of releases where one single day makes >70% of the move: Oct-Mar",f"{(mx[su[ev],0]>.7).mean():.0%}","Apr-Sep",f"{(mx[~su[ev],0]>.7).mean():.0%}")
print("back within 10 km of the old place by day 90: Oct-Mar",f"{np.nanmean((D(P[90],X)[ev]<10)[su[ev]]):.0%}","Apr-Sep",f"{np.nanmean((D(P[90],X)[ev]<10)[~su[ev]]):.0%}")

print("== batches (post-hoc: seen in the list above)"); seg0=sgx; same=np.r_[False,seg0[1:]==seg0[:-1]]; pastp=np.r_[np.nan,past[:-1]]
J=np.flatnonzero(same&(step>15)&(pastp<15)); jd=dy[J]; print("one-day steps >15 km by bergs that had been still:",len(J))
sec=np.degrees(np.arctan2(X[:,0],X[:,1])); cnt=np.array([len(set(fa[J[abs(jd-t)<=2]])) for t in jd]); spread=np.array([len(set(np.floor(sec[J[abs(jd-t)<=2]]/60))) for t in jd]); B_=(cnt>=5)&(spread>=3)
# chance level: move every berg's steps by its own random whole number of years, keeping its season
rng=np.random.default_rng(0); uf,fi=np.unique(fa[J],return_inverse=True); ch=[]
for _ in range(200):
    t2=jd+365*rng.integers(-6,7,len(uf))[fi]; o=np.argsort(t2); ch.append(np.mean([len(set(fi[abs(t2-t)<=2]))>=5 for t in t2[::5]]))
print(f"in batches (>=5 families within 2 days, >=3 of 6 sectors): {B_.sum()} = {B_.mean():.0%}; >=5 families by chance {np.mean(ch):.1%} (max {np.max(ch):.1%}), real {np.mean(cnt>=5):.1%}")
bd=pd.Series(jd[B_]); grp=(bd.sort_values().diff()>5).cumsum(); 
for _,g_ in bd.sort_values().groupby(grp): q=J[np.isin(jd,g_.unique())]; print("  ",pd.Timestamp("1976-01-01")+pd.Timedelta(days=int(g_.min())),"to +",int(g_.max()-g_.min()),"d, families",len(set(fa[q])),"median step km",round(float(np.median(step[q]))))
bad=set(zip(seg0[J[B_]],jd[B_])); by_=pd.DataFrame(dict(s=seg0[J[B_]],t=jd[B_])).groupby("s").t.apply(np.array).to_dict()
hit=np.array([bool(seg0[i] in by_ and ((by_[seg0[i]]>dy[i])&(by_[seg0[i]]<=dy[i]+30)).any()) for i in range(len(d))])
print("long-stuck leavers hit by a batch: Oct-Mar",f"{hit[go&su].mean():.0%}","Apr-Sep",f"{hit[go&~su].mean():.0%}")
def ratio(k,lab):
    a,b=k&su,k&~su; f=fa[k]; u,i=np.unique(f,return_inverse=True); T=np.stack([np.bincount(i,w,len(u)) for w in ((go&su)[k]*1.,su[k]*1.,(go&~su)[k]*1.,(~su)[k]*1.)]); R_=np.random.default_rng(0).integers(0,len(u),(2000,len(u))); s=T[:,R_].sum(2); r=(s[0]/s[1])/np.maximum(s[2]/s[3],1e-9); t=T.sum(1); print(f"  {lab}: Oct-Mar/Apr-Sep {t[0]/t[1]/(t[2]/t[3]):.2f} [{np.percentile(r,2.5):.2f},{np.percentile(r,97.5):.2f}] leave {int(t[0])}/{int(t[1])} vs {int(t[2])}/{int(t[3])}")
ratio(L_,"all"); ratio(L_&~hit,"without batches"); ratio(L_&~hit&(year<=2008),"  to 2008"); ratio(L_&~hit&(year>=2009),"  2009+")
kk=L_&~hit; print("   by month, without batches",{m_:f"{(n1[kk&(mon==m_)]>25).mean():.3f}" for m_ in (7,8,9,10,11,12,1,2,3,4,5,6)})
q=ok&(past<15)&(since<90); print("short-stuck bergs, hit share",f"{hit[q&(n1>25)].mean():.0%}"); mvv=ok&(past>25); print("moving bergs, share of 30-day windows with a batch step",f"{hit[mvv].mean():.1%}")
0 and np.savez(R+"out/forces/stopgo/batches.npz",seg=seg0[J[B_]].astype(str),day=jd[B_])

print("== HEAT (exploratory: check 1 missed its rule)"); from pyproj import Transformer; import warnings; warnings.simplefilter("ignore")
z=np.load(R+"raw/temp_monthly.npz"); tm,la,lo=z["month"],z["lat"],z["lon"]; ny=len(tm)//12; assert (np.diff(tm)==1).all() and tm[0]%12==0
i=np.flatnonzero(L_&~hit&(year>=1993)); LO,LA=Transformer.from_crs(3031,4326,always_xy=True).transform(X[i,0]*1000,X[i,1]*1000); a=np.clip(np.round((LA-la[0])/(la[1]-la[0])).astype(int),0,len(la)-1); b=np.round((LO-lo[0])/(lo[1]-lo[0])).astype(int)%len(lo); mi=year[i]*12+mon[i]-1-tm[0]
def pct(T,off):                                                                 # share of other years cooler than this one: same place, same calendar month, mean of the 3 months before the start
    out=np.full(len(i),np.nan); C={}
    for q in range(len(i)):
        k=(a[q],b[q])
        if k not in C: g_=T[:,max(0,a[q]-2):a[q]+3][:,:,np.arange(b[q]-3,b[q]+4)%len(lo)]; s=np.nanmean(g_.reshape(len(tm),-1),1); C[k]=np.convolve(np.r_[[np.nan]*3,s],np.ones(3)/3,"valid")[:len(tm)]
        s=C[k]; m=mi[q]+off
        if not(3<=m<len(tm)) or not np.isfinite(s[m]): continue
        o=s[np.arange(m%12,len(tm),12)]; o=o[np.isfinite(o)]; out[q]=np.mean(o<s[m]) if o.std()>1e-3 else np.nan
    return out
lv=go[i]; ag=np.digitize(since[i],[365]); f=fa[i]; ms=mon[i]
def rr(e,u,k,Bn=4000,al=1.25):
    sel=(e|u)&k; st=np.unique(np.c_[ms[sel],ag[sel]],axis=0,return_inverse=True)[1].ravel(); uf,fi=np.unique(f[sel],return_inverse=True); T=np.zeros((4,len(uf),st.max()+1)); y=lv[sel]; E=e[sel]
    for q,mm in enumerate((E&y,E,~E&y,~E)): np.add.at(T[q],(fi[mm],st[mm]),1)
    def est(w): A_,n1_,c,n0=[np.tensordot(w,t,1) for t in T]; N=np.maximum(n1_+n0,1); return (A_*n0/N).sum(-1)/np.maximum((c*n1_/N).sum(-1),1e-9)
    q=est(np.random.default_rng(0).multinomial(len(uf),np.ones(len(uf))/len(uf),Bn).astype(float)); return f"{est(np.ones(len(uf))):.2f} [{np.percentile(q,al):.2f},{np.percentile(q,100-al):.2f}] leave {int((E&y).sum())}/{int(E.sum())} vs {int((~E&y).sum())}/{int((~E).sum())}, families {len(uf)}"
tr=np.ones(len(i),bool); S_=np.isin(ms,[10,11,12,1,2,3])
for n_ in ("t100","t200"):
    p=pct(z[n_],0); pl=pct(z[n_],24); print(n_,"usable",int(np.isfinite(p).sum()),"of",len(i))
    for lab,k in (("all",tr),("to 2008",year[i]<=2008),("2009+",year[i]>=2009),("Oct-Mar only",S_)): print("   warm vs cold third,",lab,rr(p>=2/3,p<1/3,k))
    print("   placebo, heat 2 years later",rr(pl>=2/3,pl<1/3,tr))
cl=np.array([np.nanmean(np.stack([z["t100"][m::12][:,a,b].mean(0) for _ in (0,)]),1)[0] if False else np.nanmean(z["t100"][m::12][:,a,b]) for m in range(12)]); print("mean surface-100 m temperature at stuck bergs by month",{m+1:round(float(v),2) for m,v in enumerate(cl)})
