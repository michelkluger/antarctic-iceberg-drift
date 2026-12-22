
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

W0="C:/Users/miche/iceberg-drift/out/forces/stopgo/"
def load(w,h):
    z=dict(np.load(f"{W0}detail_x_{w}_{w}_m_hykg{'' if h==30 else '_d90'}.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); x0,y=z["x0"][k],z["xe"][k]
    g=gm(c,np.full(c.shape[:2],1/c.shape[1])); sg=z["seg"][k].astype(str); d=z["day0"][k].astype(float)
    sp=np.array([np.hypot(q[:,None,0]-q[None,:,0],q[:,None,1]-q[None,:,1]).mean() for q in c]); p=np.median(np.hypot(*(c-x0[:,None]).transpose(2,0,1)),1); s=np.hypot(*(y-x0).T)
    pace=np.clip(np.log(np.maximum(s,2)/np.maximum(p,2)),-2.5,2.5)
    return dict(c=c,x0=x0,y=y,g=g,seg=sg,berg=fx.groupby("seg").name.first().reindex(sg).to_numpy(object).astype(str),fam=fam(z)[k].astype(str),d=d,sp=sp,pace=pace,s=s,r=y-g)
def en(c,sp,y): return np.hypot(*(c-y[:,None]).transpose(2,0,1)).mean(1)-.5*sp
Q={(w,h):load(w,h) for w in "ABC" for h in (30,90)}; base={k:en(q["c"],q["sp"],q["y"]) for k,q in Q.items()}
print("== what the leftover error is made of (moving bergs)")
for (w,h),q in Q.items():
    u=q["g"]-q["x0"]; n=np.maximum(np.hypot(*u.T),1e-6)[:,None]; u=u/n; al=(q["r"]*u).sum(1); ac=q["r"][:,0]*-u[:,1]+q["r"][:,1]*u[:,0]; m=np.hypot(*q["r"].T); st=q["s"]<15; o=np.argsort(-m)[:len(m)//10]
    print(f"  {w} {h} d: mean miss {m.mean():.0f} | along {np.abs(al).mean():.0f}, across {np.abs(ac).mean():.0f} | bias along {al.mean():+.0f} | stopped (<15 km) {st.mean():.0%} of forecasts, {m[st].sum()/m.sum():.0%} of miss | worst 10% hold {m[o].sum()/m.sum():.0%} of miss, from {len(set(q['berg'][o]))} bergs")
def sig(w,h,src,R):
    q,p=Q[w,h],Q[w,30]; M=np.zeros((len(q["d"]),2)); P=np.zeros(len(q["d"])); N=np.zeros(len(q["d"])); pc=p["pace"]-(Q["A",30]["pace"].mean())
    for i in range(len(M)):
        gap=q["d"][i]-p["d"]-30; k=(gap>=0)&(gap<=120); own=p["berg"]==q["berg"][i]; near=np.hypot(*(p["y"]-q["x0"][i]).T)<R
        k&= own if src=="own" else (near&~own if src=="others" else near|own)
        if k.any():
            b=p["berg"][k]; u=np.unique(b); f=len(u)/(len(u)+1); M[i]=np.mean([p["r"][k][b==a].mean(0) for a in u],0)*f; P[i]=np.mean([pc[k][b==a].mean() for a in u])*f; N[i]=len(u)
    assert np.all(M[N==0]==0); return M,P,N
def app(q,form,a,M,P):
    if form=="shift": return en(q["c"]+a*M[:,None],q["sp"],q["y"])
    f=np.exp(a*P); return en(q["x0"][:,None]+f[:,None,None]*(q["c"]-q["x0"][:,None]),q["sp"]*f,q["y"])
A_=(0,.05,.1,.2,.3,.45,.6,.8)
for src in ("own","others","all"):
    S={(w,h,R):sig(w,h,src,R) for w in "ABC" for h in (30,90) for R in (200,400)}
    for form in ("shift","scale"):
        for h in (30,90):
            t=min((app(Q["A",h],form,a,*S["A",h,R][:2]).mean(),a,R) for a in A_ for R in (200,400)); o=[]
            for w in "ABC":
                q=Q[w,h]; M,P,N=S[w,h,t[2]]; e=app(q,form,t[1],M,P)-base[w,h]; r=np.corrcoef(M.ravel()[np.repeat(N>0,2)],q["r"].ravel()[np.repeat(N>0,2)])[0,1]
                o.append(f"{w} {100*e.mean()/base[w,h].mean():+.1f}% {cim(e,q['fam'])} has signal {(N>0).mean():.0%} corr {r:+.2f}")
            print(f"{src:6s} {form} {h} d a={t[1]} R={t[2]}: "+" | ".join(o),flush=True)
