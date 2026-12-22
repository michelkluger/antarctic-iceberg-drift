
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

R0_=np.random.default_rng; hl=grid_at(np,GRID,"h",X); nme=d.name.astype(str).values; print("depth sign check: share of fixes with h>0",(hl>0).mean().round(3),"median",np.median(hl).round(0))
strat=lambda *a: np.unique(np.stack(a,1),axis=0,return_inverse=True)[1].ravel()
def rr(e,u,y,s,f,B=2000):
    k=e|u; e,y,s,f=e[k],y[k],s[k],f[k]; uf,fi=np.unique(f,return_inverse=True); _,s=np.unique(s,return_inverse=True); ns=s.max()+1; T=np.zeros((4,len(uf),ns)); [np.add.at(T[q],(fi[m],s[m]),1) for q,m in enumerate((e&y,e,~e&y,~e))]
    def est(w): a,n1_,c,n0=[np.tensordot(w,t,1) for t in T]; N=np.maximum(n1_+n0,1); return (a*n0/N).sum(-1)/np.maximum((c*n1_/N).sum(-1),1e-9)
    b=est(R0_(0).multinomial(len(uf),np.ones(len(uf))/len(uf),B).astype(float)); return f"{est(np.ones(len(uf))):.2f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}] stop {(e&y).sum()}/{e.sum()} vs {(~e&y).sum()}/{(~e).sum()} fam {len(uf)}"
print("== IDEA 2 keel from the berg's own past")
okp=np.isfinite(past); stuck_=okp&(past<15); free_=okp&(past>25); S0=np.flatnonzero(okp&np.isfinite(n1)&(dy%10==0)&(past>25)&(hl>0)&(hl<1000)); deep=np.zeros(len(S0),bool); shal=np.zeros(len(S0),bool); near_stuck=np.zeros(len(S0),bool); hist=np.zeros(len(S0),bool)
by={k:v for k,v in pd.Series(range(len(d))).groupby(nme).groups.items()}
for q,i in enumerate(S0):
    h=np.asarray(by[nme[i]]); h=h[(dy[h]<dy[i]-180)&(hl[h]>0)]
    if not len(h): continue
    h=h[D(X[h],X[i][None])>100]
    if not len(h): continue
    hist[q]=True; sd=hl[h][stuck_[h]]; fr=hl[h][free_[h]]; deep[q]=len(sd)>0 and sd.max()>=hl[i]; shal[q]=len(fr)>0 and np.sort(fr)[min(2,len(fr)-1)]<=hl[i]-50 and not deep[q]
y=n1[S0]<15; ce=np.floor(X[S0]/200).astype(int); wi=np.isin(mon[S0],range(4,11)).astype(int); s_=strat(ce[:,0],ce[:,1],wi); f_=fa[S0]; Yr=year[S0]
print("starts",len(S0),"with history",hist.sum(),"deep",deep.sum(),"shallow",shal.sum(),"stop chance: deep",y[deep].mean().round(3),"shallow",y[shal].mean().round(3),"no history",y[~hist].mean().round(3))
for lab,k in (("all",y|True),("to 2008",Yr<=2008),("2009+",Yr>=2009)): print(" deep vs shallow,",lab,rr(deep&k,shal&k,y,s_,f_))
db=np.digitize(hl[S0],[200,300,400,500,700]); print(" also same depth band:",rr(deep,shal,y,strat(ce[:,0],ce[:,1],wi,db),f_)); let=np.array([a[0] for a in f_])
for a in "ABCD": print(f"  home sector {a} vs others, same cell:",rr(let==a,let!=a,y,s_,f_))
np.savez(R+"out/forces/stopgo/keel_starts.npz",i=S0,deep=deep,shal=shal)
print("== IDEA 4 biggest misses"); W0=R+"out/forces/stopgo/"
xy=X; idx={k:np.asarray(v) for k,v in pd.Series(range(len(d))).groupby(d.seg.astype(str).values).groups.items()}; first=pd.DataFrame(dict(n=nme,day=dy,x=X[:,0],y=X[:,1],f=fa)).sort_values("day").groupby("n").first()
for w in "ABC":
    z=dict(np.load(f"{W0}detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); e=np.hypot(*(z["xe"][k]-gm(c,np.full(c.shape[:2],1/c.shape[1]))).T); sg_,d0=z["seg"][k].astype(str),z["day0"][k].astype(int); fl=np.zeros((len(e),4),bool)
    for q in range(len(e)):
        i=idx[sg_[q]]; i=i[(dy[i]>=d0[q])&(dy[i]<=d0[q]+30)]; p,t=X[i],dy[i]; gp=np.diff(t); st_=np.hypot(*np.diff(p,axis=0).T); fl[q,0]=(st_/np.maximum(gp,1)>40).any(); fl[q,2]=(gp>5).any()
        for l in range(2,6):
            if len(p)>l: a=D(p[:-l],p[l:]); mid=np.max([D(p[:-l],p[m:len(p)-l+m]) for m in range(1,l)],0); fl[q,1]|=((mid>25)&(a<mid/3)&(t[l:]-t[:-l]<=6)).any()
        nf=first[(first.f==FAM[sg_[q]])&(first.day>d0[q])&(first.day<=d0[q]+30)]; me=sg_[q].split("/")[0]
        if len(nf) and len(p): fl[q,3]=any((n_!=me) and np.hypot(p[:,0]-r.x,p[:,1]-r.y).min()<100 for n_,r in nf.iterrows())
    s=fl.any(1); top=e>=np.quantile(e,.9); print(f"{w} n {len(e)}: suspicious worst 10% {s[top].mean():.0%} vs rest {s[~top].mean():.0%}; share of the worst cases' loss {e[top&s].sum()/e[top].sum():.0%}; mean miss {e.mean():.1f} -> without them {e[~s].mean():.1f}; by kind worst/rest",[f"{fl[top,j].mean():.0%}/{fl[~top,j].mean():.0%}" for j in range(4)],"(step, out-and-back, gap, breakup)")
print("== IDEA 6 tides"); ev=[]
for k,i in idx.items():
    p,t=X[i],dy[i]; j=30
    while j<len(i)-30:
        if past[i[j]]<15 and np.isfinite(n1[i[j]]) and n1[i[j]]>25:
            m=np.median(p[max(0,j-30):j+1],0); q=np.flatnonzero(np.hypot(*(p[j:j+31]-m).T)<=5)
            if len(q): ev.append((t[j]+q[-1]-(t[j]-t[j]),fa[i[0]],year[i[j]])); j+=60; continue
        j+=1
E=pd.DataFrame(ev,columns=["day","f","y"]); print("releases",len(E),"families",E.f.nunique())
nm0=(pd.Timestamp("2000-01-06")-pd.Timestamp("1976-01-01")).days+.76; dc0=(pd.Timestamp("2006-09-14")-pd.Timestamp("1976-01-01")).days   # new moon; a monthly maximum of the moon's tilt (approximate)
def ray(t,f,T,t0):
    z=np.exp(2j*np.pi*(t-t0)/T); r=abs(z.mean()); u,i=np.unique(f,return_inverse=True); zf=np.bincount(i,z.real)+1j*np.bincount(i,z.imag); s=R0_(0).choice([0,1],(4000,len(u))); ph=np.exp(2j*np.pi*R0_(1).random((4000,len(u)))); return f"R {r:.3f} p {np.mean(abs((zf*ph).sum(1))/len(t)>=r):.3f} peak {np.angle(z.mean())/(2*np.pi)*T%T:.1f} d of {T:.1f}"
for lab,k in (("all",E.y>0),("to 2008",E.y<=2008),("2009+",E.y>2008)): print(" ",lab,len(E[k]),"spring-neap:",ray(E.day.values[k],E.f.values[k],14.7653,nm0),"| moon tilt:",ray(E.day.values[k],E.f.values[k],13.6608,dc0))
