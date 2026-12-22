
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

W0="C:/Users/miche/iceberg-drift/out/forces/stopgo/"; GR=[0,.05,.1,.15,.2,.3,.4,.5,.6]
def N(w,t,h): return dict(np.load(f"{W0}detail_x_{w}_{w}_m_{t}{'' if h==30 else f'_d{h}'}.npz",allow_pickle=True))
def prev(z,h,age=60):                     # index of the latest earlier forecast of the same track that ended before this start, -1 if none
    s=z["seg"].astype(str); d=z["day0"].astype(float); out=np.full(len(s),-1)
    for q in np.unique(s):
        i=np.flatnonzero(s==q); D=d[i][:,None]-d[i][None]; ok=(D>=h)&(D<=h+age); D=np.where(ok,D,np.inf); j=D.argmin(1); out[i]=np.where(ok.any(1),i[j],-1)
    assert all(d[out[i]]+h<=d[i] for i in np.flatnonzero(out>=0)); return out
def corr(a,b,f):
    a,b=a-a.mean(0),b-b.mean(0); q,i=np.unique(f,return_inverse=True); S=[np.bincount(i,v) for v in ((a*b).reshape(len(a),-1).sum(1),(a*a).reshape(len(a),-1).sum(1),(b*b).reshape(len(a),-1).sum(1))]; rng=np.random.default_rng(0); J=rng.integers(0,len(q),(2000,len(q))); c=S[0][J].sum(1)/np.sqrt(S[1][J].sum(1)*S[2][J].sum(1)); return f"{S[0].sum()/np.sqrt(S[1].sum()*S[2].sum()):+.2f} [{np.percentile(c,2.5):+.2f},{np.percentile(c,97.5):+.2f}]"
for h in (30,90):
    Z={}
    for w in "ABC":
        z=N(w,"b1",h); c=z["cl"].astype(float); p=gm(c,np.full(c.shape[:2],1/300)); r=z["xe"]-p; j=prev(z,h); k=(~z["gpast"].astype(bool))&(j>=0); k[k]&=~z["gpast"].astype(bool)[j[k]]; Z[w]=(z,c,p,r,j,k,fam(z).astype(str))
    en=lambda w,a:esu((Z[w][1]+a*np.where(Z[w][5],1,0)[:,None,None]*Z[w][3][Z[w][4]][:,None])[Z[w][5]],Z[w][0]["xe"][Z[w][5]])
    g={a:en("A",a).mean() for a in GR}; a=min(g,key=g.get); print(f"## {h} d  A energy by a",{q:round(v,2) for q,v in g.items()},"pick",a)
    for w in "BCA":
        z,c,p,r,j,k,f=Z[w]; print(f"  {w} n={k.sum()} of {(~z['gpast'].astype(bool)).sum()} moving, families {len(set(f[k]))}: energy {en(w,0).mean():.2f} change {cim(en(w,a)-en(w,0),f[k])}")
    R,Q,U,F_=[],[],[],[]
    for w in "ABC":
        z,c,p,r,j,k,f=Z[w]; u=p-z["x0"]; u=u/np.maximum(np.hypot(*u.T),1e-9)[:,None]; al=lambda i:np.c_[(r[i]*u[i]).sum(1),r[i,0]*u[i,1]-r[i,1]*u[i,0]]; s=np.median(np.hypot(*r[k].T)); R.append(al(np.flatnonzero(k))/s); Q.append(al(j[k])/s); F_.append(f[k])
    R,Q,F_=map(np.concatenate,(R,Q,F_)); print("   miss now vs miss before, all windows: along forecast",corr(R[:,:1],Q[:,:1],F_),"across",corr(R[:,1:],Q[:,1:],F_))
print("\n== where does the blended current map lose at 90 d?")
for w in "ABC":
    P,Q,C=N(w,"b1",90),N(w,"hy",90),N(w,"c1",90); g=np.load(W0+f"GM_{w}.npz")["U"]; GG={"x":g[...,0],"y":g[...,1]}; k=~P["gpast"].astype(bool); f=fam(P).astype(str)[k]; y=P["xe"][k]; cl=P["cl"][k].astype(float); d=esu(Q["cl"][k].astype(float),y)-esu(cl,y); cv=lambda X:np.hypot(grid_at(np,GG,"x",X),grid_at(np,GG,"y",X))>0
    s=cv(P["x0"][k]); pc=cv(cl.reshape(-1,2)).reshape(len(y),-1).mean(1); near=s|(pc>.05); print(w,"start inside",cim(d[s],f[s]),"| outside, paths reach it",cim(d[~s&near],f[~s&near]),"| never near it",cim(d[~near],f[~near]),f"n={s.sum()}/{(~s&near).sum()}/{(~near).sum()}")
    a,b=[np.load(W0+f"exp_{w}_{w}_m_{t}.npz",allow_pickle=True)["c"] for t in ("b1","hy")]; print("   refitted terms changed by (relative rms)",round(float(np.sqrt(((a-b)**2).sum()/(a**2).sum())),3))
