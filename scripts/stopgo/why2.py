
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
def tab(lab,v,bins):
    for lo,hi in zip(bins[:-1],bins[1:]):
        k=st&(v>=lo)&(v<hi)
        if k.sum()>50: print(f"  {lab} {lo}-{hi}: {boot((n1[k]>25)*1.,np.ones(k.sum()),fa[k])} n={k.sum()} families={len(set(fa[k]))}")

from seaice import Ice
ic=Ice(R+"raw"); I=np.asarray(ic.at(d.x.values,d.y.values,d.day.values),float); print("ice finite",np.isfinite(I).mean())
print("== released vs long-moving in the SAME 200 km cell and depth band, after-release position")
cell=np.array([f"{a}_{b}_{c}" for a,b,c in zip(np.floor(np.nan_to_num(P[30][:,0],nan=9e4)/200).astype(int),np.floor(np.nan_to_num(P[30][:,1],nan=9e4)/200).astype(int),np.digitize(np.nan_to_num(h30),[350,500,1000]))],object)
for lab,era in (("all years",year>0),("ASCAT 2009+",year>=2009)):
    a,b=rel&era,mov&era; cs=[c for c in set(cell[a])&set(cell[b]) if a[cell==c].sum()>=3 and b[cell==c].sum()>=3]
    num=dn=0; ra=[];rb=[];wt=[];da=[];db=[]
    for c in cs:
        i,j=a&(cell==c),b&(cell==c); wt.append(i.sum()); ra.append((n2[i]<15).mean()); rb.append((n2[j]<15).mean()); da.append(np.median(n2[i])); db.append(np.median(n2[j]))
    wt=np.array(wt,float); u=np.array(ra)-np.array(rb); rng=np.random.default_rng(0); bs=[]
    for _ in range(2000):
        q=rng.integers(0,len(wt),len(wt)); bs.append((u[q]*wt[q]).sum()/wt[q].sum())
    print(lab,"cells",len(cs),"released fixes",int(wt.sum()),f"stop again: {np.average(ra,weights=wt):.2f} vs {np.average(rb,weights=wt):.2f}, diff CI [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}] (cells resampled); typical next-30 d km {np.average(da,weights=wt):.0f} vs {np.average(db,weights=wt):.0f}")
print("== release chance per 30 d by season x sea ice, 2000+, stuck bergs")
summer=np.isin(mon,[10,11,12,1,2,3])
for a0,a1 in ((0,90),(90,9999)):
  for s,sl in ((True,"Oct-Mar"),(False,"Apr-Sep")):
    for lo,hi in ((0,.5),(.5,.85),(.85,1.01)):
        k=ok&(past<15)&(year>=2000)&(since>=a0)&(since<a1)&(summer==s)&(I>=lo)&(I<hi)
        if k.sum()>30: print(f"stuck {a0}-{a1} d {sl} ice {lo}-{hi}: {boot((n1[k]>25)*1.,np.ones(k.sum()),fa[k])} n={k.sum()} fam={len(set(fa[k]))}")
