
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

from seaice import Ice
from sklearn.ensemble import HistGradientBoostingRegressor as HR
ic=Ice(R+"raw"); Q={}
def loadall(h):
    o=[]
    for w in "ABC":
        z=L(w,f"{w}_mtc10_v4{h}_past"); T=dict(np.load(f"C:/Users/miche/iceberg-drift/out/forces/detail_x_B_mc_treesplushistcloud_past{h}.npz",allow_pickle=True)) if w=="B" else L(w,f"mc_treesplushist_past{h}")
        k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); x0=z["x0"][k]; y=z["xe"][k]; t=T["cl"][k].astype(float); s=gm(c,np.full(c.shape[:2],1/300))
        dt=pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"][k].astype(float),"D"); C=prep(z)[k]
        o.append(pd.DataFrame(dict(w=w,seg=z["seg"][k].astype(str),fam=fam(z)[k].astype(str),day=z["day0"][k].astype(float),mon=dt.month.values,yr=dt.year.values,x=x0[:,0],y=x0[:,1],lon=np.degrees(np.arctan2(x0[:,0],x0[:,1])),depth=C[:,4],p30x=C[:,5],p30y=C[:,6],p10x=C[:,7],p10y=C[:,8],s30=C[:,9],s10=C[:,10],ice=np.asarray(ic.at(x0[:,0],x0[:,1],z["day0"][k]-30),float),
            sx=s[:,0]-x0[:,0],sy=s[:,1]-x0[:,1],rx=y[:,0]-s[:,0],ry=y[:,1]-s[:,1],tx=T["mu"][k][:,0]-s[:,0],ty=T["mu"][k][:,1]-s[:,1],eS=esu(c,y),eT=esu(t,y),eP=esu(np.concatenate([c[:,::2],t[:,::2]],1),y))))
    d=pd.concat(o,ignore_index=True); d["sea"]=(d.mon%12)//3; d["zone"]=np.digitize(d.depth,[350,1000,3000]); d["sec"]=((d.lon+180)//30).astype(int)%12; return d
def rb(num,den,f,n=1000):
    rng=np.random.default_rng(0); u,i=np.unique(f,return_inverse=True); a,b=np.bincount(i,num),np.bincount(i,den); J=rng.integers(0,len(u),(n,len(u))); r=a[J].sum(1)/np.maximum(b[J].sum(1),1e-9); return num.sum()/den.sum(),*np.percentile(r,[2.5,97.5])
SN=["DJF","MAM","JJA","SON"]; ZN=["<350 m","350-1000","1000-3000",">3000"]
for h in ("","_d90"):
    d=loadall(h); Q[h]=d; cap={"":150,"_d90":400}[h]; n=np.hypot(d.rx,d.ry); q=np.minimum(1,cap/np.maximum(n,1e-9)); d["qx"],d["qy"]=d.rx*q,d.ry*q
    print("\n########",h or "_d30","n",len(d))
    r=d[["qx","qy"]].values; v=(r**2).sum(1).mean(); f=d.fam.to_numpy(object).astype(str); D=np.hypot(d.x.values[:,None]-d.x.values[None],d.y.values[:,None]-d.y.values[None]); near=(D<250)&(f[:,None]!=f[None]); ty=np.abs(d.day.values[:,None]-d.day.values[None]); doy=d.day.values%365.25; ds=np.abs(doy[:,None]-doy[None]); ds=np.minimum(ds,365.25-ds); G=r@r.T
    u,i=np.unique(f,return_inverse=True); M=np.zeros((len(d),len(u))); M[np.arange(len(d)),i]=1
    print("A. repeatable part of SFI's miss: correlation between DIFFERENT bergs within 250 km")
    for lab,k in (("other year, any season (steady place error)",ty>365),("other year, same season +-45 d",(ty>365)&(ds<45)),("other year, opposite season",(ty>365)&(ds>137)),("same time +-10 d (weather/ocean of the day)",ty<=10),("60-120 d apart (slow ocean state)",(ty>=60)&(ty<=120)),("~1 year apart",(ty>=300)&(ty<=430))):
        k=k&near; a=M.T@((G*k)@M); b=M.T@(k.astype(float)@M); rng=np.random.default_rng(0); bs=[]
        for _ in range(500):
            m=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)).astype(float); bs.append(m@a@m/max(m@b@m,1)/v)
        print(f"   {lab}: {a.sum()/b.sum()/v:+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] pairs {int(b.sum()/2)}")
    print("B. trust in trees when they disagree with SFI (0 = noise, 0.5 = average them, 1 = trees right), and share of total SFI score loss")
    num=(d.qx*d.tx+d.qy*d.ty).values; den=(d.tx**2+d.ty**2).values; tot=d.eS.sum()
    def line(lab,k):
        k=np.asarray(k)
        if k.sum()<80: return
        a=rb(num[k],den[k],f[k]); g=[]
        for w in "ABC":
            j=k&(d.w==w).values; g.append(f"{w}:{num[j].sum()/den[j].sum():+.2f}/{100*(d.eP[j].sum()/d.eS[j].sum()-1):+.0f}%(n{j.sum()})" if j.sum()>=25 else f"{w}:-")
        b=np.array([ (d.rx[k]*d.sx[k]+d.ry[k]*d.sy[k]).sum()/(d.sx[k]**2+d.sy[k]**2).sum() ])[0]
        print(f"   {lab:24s} n={k.sum():4d} trust {a[0]:+.2f} [{a[1]:+.2f},{a[2]:+.2f}] SFI score {d.eS[k].mean():.0f}, {100*d.eS[k].sum()/tot:.0f}% of loss, trees {100*(d.eT[k].sum()/d.eS[k].sum()-1):+.0f}%, pool {100*(d.eP[k].sum()/d.eS[k].sum()-1):+.0f}% | {' '.join(g)} | SFI too slow by {100*b:+.0f}%")
    line("all",np.ones(len(d),bool))
    for s in range(4): line(SN[s],d.sea==s)
    for z in range(4): line(ZN[z],d.zone==z)
    for s in range(12): line(f"lon {-180+30*s}..{-150+30*s}",d.sec==s)
    for a,b in ((0,.15),(.15,.85),(.85,1.01)): line(f"ice {a}-{b}",(d.ice>=a)&(d.ice<b))
    for a,b in ((0,5),(5,20),(20,50),(50,999)): line(f"last 10 d {a}-{b} km",(d.s10>=a)&(d.s10<b))
    for z in range(4):
        for s in range(4): line(f"{ZN[z]} {SN[s]}",(d.zone==z)&(d.sea==s))
    print("C. can the miss be learned? model of SFI's miss trained on two periods, tested on the third (change in score = mean miss, km)")
    d["cs"],d["sn"]=np.cos(2*np.pi*d.mon/12),np.sin(2*np.pi*d.mon/12)
    grp={"place":["x","y"],"season":["cs","sn"],"depth":["depth"],"ice":["ice"],"history":["p30x","p30y","p10x","p10y","s30","s10"],"SFI forecast":["sx","sy"],"trees' disagreement":["tx","ty"]}
    sets={"place":["place"],"place+season":["place","season"],"history":["history"],"history+SFI":["history","SFI forecast"],"ice+depth+season":["ice","depth","season"],"all but trees":[g for g in grp if g!="trees' disagreement"],"trees only":["trees' disagreement"],"all":list(grp)}
    for sn,gs in sets.items():
        X=d[[c for g in gs for c in grp[g]]].values; P=np.zeros((len(d),2))
        for w in "ABC":
            te=(d.w==w).values
            for j,cn in enumerate(("qx","qy")): P[te,j]=HR(loss="absolute_error",max_iter=80,learning_rate=.05,max_leaf_nodes=8,min_samples_leaf=60,l2_regularization=10,random_state=0).fit(X[~te],d[cn].values[~te]).predict(X[te])
        e=np.hypot(d.rx-P[:,0],d.ry-P[:,1]).values-np.hypot(d.rx,d.ry).values; print(f"   {sn:18s} {cim(e,f)} | "+" ".join(f"{w} {e[(d.w==w).values].mean():+.1f}" for w in "ABC"))
