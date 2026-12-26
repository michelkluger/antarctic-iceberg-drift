"""How many of the stops we count are loops of drifting bergs? v14 with sticking off, stops cut out as in recorded tracks. Rule in PREREG.md, 2026-12-23. usage: false_stops.py [long]"""
import os, sys, numpy as np, pandas as pd
from why_stops import spells,R
from coastal import FAM,grid_at
HERE=os.path.dirname(os.path.abspath(__file__)); G={k:v.astype(float) for k,v in np.load(os.path.join(HERE,"..","..","raw","bathy","depth_3031_10km.npz")).items()}
E=[15,30,60,120]; T=120; CAL={"A":(.395,.460),"B":(.399,.395),"C":(.380,.395)}; rng=np.random.default_rng(0)
def cells(d,fam):                                                                 # d: seg, day, x, y, grounded, use -> per family: free days and new stops by depth group x past move
    sg=d.seg.to_numpy(); t=d.day.values; X=d[["x","y"]].values; on,_=spells(d); nx=(sg[1:]==sg[:-1])&(np.diff(t)==1)
    b=d[["seg","day","x","y"]].copy(); b["day"]+=30; q=d[["seg","day"]].merge(b,on=["seg","day"],how="left"); pm=np.hypot(q.x.values-X[:,0],q.y.values-X[:,1])
    k=nx&~on[:-1]&np.isfinite(pm[:-1])&d.use.values[:-1]; c=(grid_at(np,G,"hs",X)[:-1]>=600)*5+np.digitize(np.nan_to_num(pm[:-1]),E); ent=on[1:]
    f=fam[:-1]; U,i=np.unique(f[k],return_inverse=True); D=np.zeros((len(U),10)); N=np.zeros((len(U),10)); np.add.at(D,(i,c[k]),1); np.add.at(N,(i,c[k]),ent[k]*1.); return dict(zip(U,D)),dict(zip(U,N)),on[d.use.values].mean()
AG=(10,20,30,45,60)
def lasting(d,lo,hi):                                                              # per depth group: free days, stops begun, and how many still go on after AG days; only days with 60 more days of track
    sg=d.seg.to_numpy(); t=d.day.values; on,beg=spells(d); n=len(d); last=pd.Series(t).groupby(sg).transform("max").values; g=(grid_at(np,G,"hs",d[["x","y"]].values)>=600)*1; k=np.r_[False,(sg[1:]==sg[:-1])&(np.diff(t)==1)&~on[:-1]]&d.use.values&(last-t>=60)&(t>=lo)&(t<hi)
    en=pd.Series(t[on]).groupby([sg[on],beg[on]]).max(); s=np.flatnonzero(k&on&(beg==t)); du=en.reindex(pd.MultiIndex.from_arrays([sg[s],beg[s]])).values-t[s]+1
    return [(int((k&(g==q)).sum()),int((g[s]==q).sum()),[int((du[g[s]==q]>=a).sum()) for a in AG]) for q in (0,1)]
fx=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); y=pd.to_datetime(fx.day,unit="D",origin="1976-01-01").dt.year
fx=fx[(y>=1999)&(y<=2010)].reset_index(drop=True); y=pd.to_datetime(fx.day,unit="D",origin="1976-01-01").dt.year; fx["use"]=(y>=2000)&(y<=2009)
rD,rN,_=cells(fx,fx.family.to_numpy(object).astype(str))
# self-check: one straight 10 km/day track has no stop
q=pd.DataFrame(dict(seg=0,day=np.arange(200),x=np.arange(200)*10.,y=0.,grounded=False,use=True)); assert cells(q,np.array(["a"]*200))[1]["a"].sum()==0
for w in "ABC":
    p=f"{R}stopgo/detail_x_{w}_{w}_m_loops"; z=dict(np.load(p+".npz",allow_pickle=True)); n=len(z["seg"]); K=z["cl"].shape[1]; P=np.full((T+1,n,K,2),np.nan); P[0]=z["x0"][:,None]; P[T]=z["cl"]; ix={(s,int(d)):i for i,(s,d) in enumerate(zip(z["seg"],z["day0"]))}
    for h in range(1,T):
        q=np.load(f"{p}_h{h}.npz",allow_pickle=True); P[h][[ix[(s,int(d))] for s,d in zip(q["seg"],q["day0"])]]=q["cl"]
    miss=np.isnan(P[...,0]).mean()
    for i in range(n):                                                            # days without a recorded position were not saved: straight line between saved days
        g=np.isfinite(P[:,i,0,0]); m=np.flatnonzero(~g); a=np.flatnonzero(g)
        if len(m): j=np.searchsorted(a,m); lo,hi=a[j-1],a[j]; u=((m-lo)/(hi-lo))[:,None,None]; P[m,i]=P[lo,i]*(1-u)+P[hi,i]*u
    mv=~z["gpast"].astype(bool)&(np.abs(P[...,0]).max((0,2))<9000); P=P[:,mv].transpose(1,2,0,3).reshape(-1,T+1,2); fam=np.array([str(FAM.get(s,s)) for s in z["seg"][mv]]).repeat(K); L=len(P)
    far=np.full((L,T+1),np.nan); far[:,:T-29]=np.hypot(*(P[:,30:]-P[:,:-30]).transpose(2,0,1)); d=pd.DataFrame(dict(seg=np.arange(L).repeat(T+1),day=np.tile(np.arange(T+1),L),x=P[...,0].ravel(),y=P[...,1].ravel())); d["grounded"]=(far<15).ravel(); d["use"]=(d.day>=30)&(d.day<90)
    if "long" in sys.argv:
        if w=="A": rl=lasting(fx,0,10**9)
        for l,a,b in zip(("under 600 m","over 600 m"),rl,lasting(d,30,61)):
            f=lambda q:[round(1000*v/q[0],2) for v in [q[1]]+q[2]]; x,y_=f(a),f(b); print(f"{w} {l}: begun / still going after {AG} days, per 1000 free days: recorded {x} (n={a[1]}, {a[2]}) | loops {y_} (n={b[1]}) | difference {[round(u-v,2) for u,v in zip(x,y_)]}",flush=True)
        continue
    sD,sN,on=cells(d,fam.repeat(T+1)); U=sorted(set(rD)|set(sD)); A=[np.array([q.get(u,np.zeros(10)) for u in U]) for q in (rD,rN,sD,sN)]
    def mult(J): a,b,c,e=[v[J].sum(-2) for v in A]; r=e/np.maximum(c,1); r=np.where(c>=200,r,np.nan); f=np.nan_to_num(r*a); return np.stack([1-f[...,s].sum(-1)/np.maximum(b[...,s].sum(-1),1) for s in (slice(0,5),slice(5,10))],-1)
    one=mult(np.arange(len(U))); bt=mult(rng.integers(0,len(U),(3000,len(U)))); a,b,c,e=[v.sum(0) for v in A]
    print(f"{w}: {mv.sum()} starts, {len(sD)} families simulated, {len(rD)} recorded; {miss:.0%} of days filled by straight line; never-stopping paths look stopped on {on:.0%} of days")
    for g,l in ((0,"under 600 m"),(1,"over 600 m")):
        s=slice(5*g,5*g+5); print(f"   {l}: per 1000 free days by past move 0-15, 15-30, 30-60, 60-120, 120+ km: recorded {(1000*b[s]/np.maximum(a[s],1)).round(1).tolist()} (n={b[s].astype(int).tolist()}) | false {(1000*e[s]/np.maximum(c[s],1)).round(1).tolist()} (n={e[s].astype(int).tolist()}, days {c[s].astype(int).tolist()})")
        print(f"      predicted multiplier {one[g]:.2f} [{np.percentile(bt[:,g],2.5):.2f}, {np.percentile(bt[:,g],97.5):.2f}] | v14 calibrated {CAL[w][g]:.2f}",flush=True)
