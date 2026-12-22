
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

"""Diagnosis after idea 4: tracks that freeze (exactly 0 km/day) and then leap. How much of the forecast miss is a stale position? Checked against US National Ice Center positions."""
import glob,re
W0=R+"out/forces/stopgo/"; d=fx; X=d[["x","y"]].values; dy=d.day.values; s_=d.seg.astype(str).values
step=np.r_[np.nan,np.hypot(*np.diff(X,axis=0).T)]; gap=np.r_[np.nan,np.diff(dy)]; new=np.r_[True,s_[1:]!=s_[:-1]]; step[new]=np.nan; zero=(step<.05)
run=np.zeros(len(d),int)
for i in range(1,len(d)): run[i]=0 if new[i] or not zero[i] else run[i-1]+int(gap[i])
p30=np.full(len(d),np.nan); idx={k:np.asarray(v) for k,v in pd.Series(range(len(d))).groupby(s_).groups.items()}
leap=np.zeros(len(d),bool); leap[1:]=(run[:-1]>=2)&(step[1:]>25)
yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(d.day,"D")).dt.year.values
for se in d.sensor.unique():
    k=(d.sensor.values==se)&~d.grounded.values; print(f"{se}: not grounded fixes {k.sum()}, exactly-zero days {zero[k].mean():.0%}, frozen>=3 d then leap>25 km: {leap[k].sum()} ({1000*leap[k].mean():.1f} per 1000 days)")
k=leap; vc=pd.Series(d.name.values[k]).value_counts(); print("bergs with leaps",len(vc),"top",vc.head(12).to_dict(),"by year",pd.Series(yr[k]).value_counts().sort_index().to_dict())
from pyproj import Transformer; T_=Transformer.from_crs(4326,3031,always_xy=True); rows=[]
for f in glob.glob(R+"raw/usnic_archive/*.csv"):
    try: q=pd.read_csv(f,encoding="latin1"); q.columns=[c.strip() for c in q.columns]; rows.append(q[["Iceberg","Latitude","Longitude","Last Update"]])
    except Exception as e: pass
U=pd.concat(rows); U["t"]=pd.to_datetime(U["Last Update"],format="mixed",errors="coerce"); U=U.dropna(subset=["t","Latitude","Longitude"]); U["n"]=U.Iceberg.astype(str).str.strip().str.upper(); U["day"]=(U.t-pd.Timestamp("1976-01-01")).dt.days; U["Latitude"]=pd.to_numeric(U.Latitude,errors="coerce"); U["Longitude"]=pd.to_numeric(U.Longitude,errors="coerce"); U=U.dropna(subset=["Latitude","Longitude"]).drop_duplicates(["n","day"]); ux,uy=T_.transform(U.Longitude.values,U.Latitude.values); U["ux"],U["uy"]=np.array(ux)/1000,np.array(uy)/1000
print("ice-centre positions",len(U),U.t.min().date(),U.t.max().date())
b=pd.DataFrame(dict(n=d.name.astype(str).str.upper().values,day=dy,x=X[:,0],y=X[:,1],run=run,g=d.grounded.values,i=np.arange(len(d)))); m=U.merge(b,on=["n","day"]); m=m[~m.g]; m["gap"]=np.hypot(m.ux-m.x,m.uy-m.y); print("same-day pairs, moving bergs",len(m)); 
for lo,hi in ((0,0),(1,2),(3,5),(6,10),(11,99)): q=m[(m.run>=lo)&(m.run<=hi)]; print(f"  frozen {lo}-{hi} d: n {len(q)} median distance to ice centre {q.gap.median():.0f} km, 90% {q.gap.quantile(.9):.0f}, over 50 km {np.mean(q.gap>50):.0%}")
un=U.set_index(["n","day"])[["ux","uy"]]; lookup={k:v for k,v in zip(un.index,un.values)}
for w in "ABC":
  for h in (30,90):
    z=dict(np.load(f"{W0}detail_x_{w}_{w}_m_hykg{'' if h==30 else '_d90'}.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); g=gm(c,np.full(c.shape[:2],1/c.shape[1])); y=z["xe"][k]; e=np.hypot(*(y-g).T); E=esu(c,y); sg,d0=z["seg"][k].astype(str),z["day0"][k].astype(int); f=fam(z)[k].astype(str)
    def at(t):
        o=np.zeros(len(sg),int)
        for q in range(len(sg)): i=idx[sg[q]]; j=i[np.searchsorted(dy[i],t[q],side="right")-1]; o[q]=j
        return o
    a,b_=at(d0),at(d0+h); ra,rb=run[a],run[b_]; st=(ra>=3)|(rb>=3)
    print(f"{w} {h} d: stale start {np.mean(ra>=3):.0%}, stale end {np.mean(rb>=3):.0%} | median miss fresh {np.median(e[~st]):.0f} stale {np.median(e[st]):.0f} | energy fresh {E[~st].mean():.1f} stale {E[st].mean():.1f} all {E.mean():.1f} | share of loss {E[st].sum()/E.sum():.0%} from {st.mean():.0%}, top berg {pd.Series(f[st]).value_counts().head(3).to_dict()}")
    r=[(q,o,lookup[(sg[q].split('/')[0].upper(),d0[q]+h+o)]) for q in range(len(sg)) for o in [min((o for o in range(-2,3) if (sg[q].split('/')[0].upper(),d0[q]+h+o) in lookup),key=abs,default=9)] if o!=9]
    if len(r)>40: qi=np.array([q[0] for q in r]); yu=np.array([q[2] for q in r]); e2=np.hypot(*(yu-g[qi]).T); print(f"     scored on the ice centre's own end position (n {len(qi)}): median miss {np.median(e2):.0f} vs {np.median(e[qi]):.0f} on BYU; energy {esu(c[qi],yu).mean():.1f} vs {E[qi].mean():.1f}; stale-end only: {esu(c[qi],yu)[rb[qi]>=3].mean():.1f} vs {E[qi][rb[qi]>=3].mean():.1f} (n {(rb[qi]>=3).sum()})")
