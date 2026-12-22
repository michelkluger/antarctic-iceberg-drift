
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

print("== 1. stuck bergs: leave too often, or go too far? real vs simulated")
def boot(num,den,f,n=1000):
    rng=np.random.default_rng(0); u,i=np.unique(f.astype(str),return_inverse=True); a,b=np.bincount(i,num),np.bincount(i,den); J=rng.integers(0,len(u),(n,len(u))); r=a[J].sum(1)/np.maximum(b[J].sum(1),1e-9); return f"{num.sum()/max(den.sum(),1e-9):.2f} [{np.percentile(r,2.5):.2f},{np.percentile(r,97.5):.2f}]"
for h in ("_d7","","_d90"):
  for w in "ABC":
    z=L(w,f"{w}_mtc10_v4{h}_past"); g=z["gpast"].astype(bool); f=fam(z)[g]; dr=np.hypot(*(z["xe"]-z["x0"])[g].T); ds=np.hypot(*(z["cl"][g].astype(float)-z["x0"][g][:,None]).transpose(2,0,1))
    out=[]
    for T in (15,25,50):
        out.append(f">{T} km: real {boot((dr>T)*1.,np.ones(len(dr)),f)} sim {np.mean(ds>T):.2f}")
    print(w,h or "_d30"," | ".join(out),f"| if >15 km, median distance real {np.median(dr[dr>15]):.0f} (n={int((dr>15).sum())}) sim {np.median(ds[ds>15]):.0f}")
print("\n== 2. after release: does it ground again? (all fixes, one start per 10 d)")
d=fx.copy(); FM=FAM
def shift(dd):
    b=d[["seg","day","x","y"]].copy(); b["day"]-=dd; m=d[["seg","day"]].reset_index().sort_values("day"); r=pd.merge_asof(m,b.sort_values("day"),on="day",by="seg",direction="nearest",tolerance=2).set_index("index").sort_index(); return r[["x","y"]].values
X=d[["x","y"]].values; P={k:shift(k) for k in (-30,30,60,90)}; D=lambda a,b:np.hypot(*(a-b).T)
past=D(X,P[-30]); n1=D(P[30],X); n2=D(P[60],P[30]); ok=np.isfinite(past)&np.isfinite(n1)&np.isfinite(n2)&(d.day.values%10==0)
yrs=(pd.Timestamp("1976-01-01")+pd.to_timedelta(d.day,"D")).dt; mon=yrs.month.values; year=yrs.year.values; hh=grid_at(np,GRID,"hs",X); h30=np.full(len(d),np.nan); q=np.isfinite(P[30][:,0]); h30[q]=grid_at(np,GRID,"hs",P[30][q]); fa=d.family.to_numpy(object).astype(str)
rel=ok&(past<15)&(n1>25); mov=ok&(past>25)&(n1>25)
for lo,hi in ((-9999,200),(200,350),(350,500),(500,1000),(1000,9999)):
    a,b=rel&(h30>=lo)&(h30<hi),mov&(h30>=lo)&(h30<hi)
    print(f"depth after 30 d {lo}-{hi} m: stops again (<15 km next 30 d): just released {boot((n2[a]<15)*1.,np.ones(a.sum()),fa[a])} n={a.sum()} | long-moving {boot((n2[b]<15)*1.,np.ones(b.sum()),fa[b])} n={b.sum()} | next-30 d distance {np.median(n2[a]) if a.any() else np.nan:.0f} vs {np.median(n2[b]) if b.any() else np.nan:.0f}")
print("\n== 3. release chance per 30 d (>25 km) of stuck bergs, 2000+")
st=ok&(past<15)&(year>=2000); LN=d.length_nm.values*1.852; ang=np.degrees(np.arctan2(d.x.values,d.y.values))
nm=np.zeros(len(d))   # days stuck so far
sg=d.seg.to_numpy(object); dy=d.day.values; ps=past<15
since=np.full(len(d),np.nan); cur=None
for i in range(len(d)):
    if i==0 or sg[i]!=sg[i-1]: cur=None
    if ps[i]: cur=dy[i] if cur is None else cur; since[i]=dy[i]-cur
    elif np.isfinite(past[i]): cur=None
def tab(lab,v,bins):
    for lo,hi in zip(bins[:-1],bins[1:]):
        k=st&(v>=lo)&(v<hi)
        if k.sum()>50: print(f"  {lab} {lo}-{hi}: {boot((n1[k]>25)*1.,np.ones(k.sum()),fa[k])} n={k.sum()} families={len(set(fa[k]))}")
tab("depth m",hh,[-9999,200,350,500,1000,9999]); tab("days already stuck",since,[0,30,90,180,365,9999]); tab("month",mon,[1,4,7,10,13]); tab("length km",LN,[0,20,35,60,999])
k0=st&(since>=180); print("  long-stuck (180+ d) by season:"); st=k0; tab("month",mon,[1,4,7,10,13]); st=ok&(past<15)&(year>=2000)&(since<90); print("  recently stuck (<90 d) by season:"); tab("month",mon,[1,4,7,10,13])
print("\n== 4. trees as detector: slope of real on SFI-predicted displacement and trees' gain, 30 d moving bergs (needs same sign in A,B,C)")
Z={}
for w in "ABC":
    z=L(w,f"{w}_mtc10_v4_past_gm"); k=~z["gpast"].astype(bool); C=prep(z)[k]; T=L(w,"mc_treesplushist_past"); x0=z["x0"][k]; s=(z["mu"]-z["x0"])[k]; r=(z["xe"]-z["x0"])[k]; t=(T["mu"]-T["x0"])[k]
    mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"][k].astype(float),"D")).month.values; Z[w]=dict(s=s,r=r,t=t,f=fam(z)[k],depth=C[:,4],month=mo,speed=C[:,10],lon=np.degrees(np.arctan2(x0[:,0],x0[:,1])),lat=np.hypot(*x0.T))
def row(lab,key,lo,hi):
    o=[]
    for w in "ABC":
        z=Z[w]; k=(z[key]>=lo)&(z[key]<hi)
        if k.sum()<40: o.append(f"{w} n={k.sum()}"); continue
        s,r,t,f=z["s"][k],z["r"][k],z["t"][k],z["f"][k]; e=np.hypot(*(r-t).T)-np.hypot(*(r-s).T)
        turn=np.degrees(np.arctan2((s[:,0]*r[:,1]-s[:,1]*r[:,0]).sum(),(s*r).sum()))
        o.append(f"{w} n={k.sum()} slope {boot((s*r).sum(1),(s*s).sum(1),f)} turn {turn:+.0f} trees-SFI {cim(e,f)}")
    print(f"{lab} {lo}-{hi}: "+" | ".join(o))
row("all","depth",-9999,9999)
for a,b in ((-9999,350),(350,500),(500,1000),(1000,3000),(3000,9999)): row("depth","depth",a,b)
for a,b in ((1,4),(4,7),(7,10),(10,13)): row("months","month",a,b)
for a,b in ((0,30),(30,75),(75,150),(150,9999)): row("past 30 d km","speed",a,b)
for a,b in ((-180,-120),(-120,-60),(-60,0),(0,60),(60,120),(120,180)): row("lon","lon",a,b)
