"""Find position errors in the measured iceberg tracks and check them against a second source.
Rules: scripts/stopgo/PREREG.md, 2026-12-27. Usage: track_errors.py RAW_PICKLE (all BYU sensors with flag and day)"""
import sys
import numpy as np, pandas as pd
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; TR=Transformer.from_crs(4326,3031,always_xy=True); rng=np.random.default_rng(0)
S0,J0,Q0,NF,KMAX=15.,30.,5.,3,14

def xy(d): x,y=TR.transform(d.lon.values,d.lat.values); return np.c_[x,y]/1000

def scan(X,t,vmax):
    """X (n,2) km, t days. List of (kind, first, last) fix indices; SPEED/LEAP/MOVE: the step is last -> last+1."""
    n=len(X); out=[]; st=np.hypot(*np.diff(X,axis=0).T) if n>1 else np.zeros(0); dt=np.diff(t); v=st/dt; used=np.zeros(n,bool)
    big=np.flatnonzero((st>=S0)&(v>=S0/2))
    for a in big:                                             # a -> a+1 enters, b -> b+1 leaves
        if used[a+1]: continue
        for b in big[big>a]:
            days=t[b]-t[a+1]+1; hard=v[a]>vmax and v[b]>vmax
            if days>KMAX and not hard: 
                if not v[a]>vmax: break
                continue
            if np.hypot(*(X[b+1]-X[a]))<=min(st[a],st[b])/3: out.append(("SPIKE",a+1,b)); used[a+1:b+1]=True; break
    same=np.r_[False,(st==0)&(dt==1)]
    for i in range(n-1):
        if used[i] or used[i+1]: continue
        if v[i]>vmax: out.append(("SPEED",i,i)); continue
        if st[i]<S0: continue
        j=i
        while same[j]: j-=1
        if i-j+1>=NF: out.append(("LEAP",j,i)); continue
        lo,hi=max(i-3,0),min(i+4,n-1)
        if st[i]>=J0 and dt[i]<=2 and i-lo==3 and hi-i-1==3 and (v[lo:i]<=Q0).all() and (v[i+1:hi]<=Q0).all(): out.append(("MOVE",i,i))
    return out

def test():
    t=np.arange(30); X=np.c_[t*2.,t*0.]; assert scan(X,t,100)==[]
    Y=X.copy(); Y[10:12,1]=40; assert scan(Y,t,100)==[("SPIKE",10,11)]
    Y=X.copy(); Y[5:10]=Y[5]; Y[10:,0]+=20; assert scan(Y,t,100)==[("LEAP",5,9)]
    Y=X.copy(); Y[15:,1]=300; assert scan(Y,t,100)==[("SPEED",14,14)]
    Y=X.copy(); Y[15:,1]=40; assert scan(Y,t,100)==[("MOVE",14,14)]
test()

def ci(k,fam):
    k=np.asarray(k,float); f=pd.factorize(pd.Series(fam))[0]; m=f.max()+1 if len(f) else 0
    if m<2: return "few"
    a=np.bincount(f,k,m); b=np.bincount(f,minlength=m); w=rng.integers(0,m,(4000,m)); q=np.quantile(a[w].sum(1)/b[w].sum(1),[.025,.975]); return f"[{q[0]:.0%}, {q[1]:.0%}]"

if __name__=="__main__":
    g=pd.read_parquet(R+"raw/drifters/gdp_daily_s50.parquet").sort_values(["id","time"]); p=xy(g); dd=g.groupby("id").time.diff().dt.total_seconds().values/86400
    s=np.r_[np.nan,np.hypot(*np.diff(p,axis=0).T)]; s=s[dd==1]; VMAX=float(np.quantile(s,.9999)); print(f"drifters: {len(s)} daily steps, 99% {np.quantile(s,.99):.0f}, 99.9% {np.quantile(s,.999):.0f}, limit (99.99%) {VMAX:.0f} km/day")
    d=pd.read_parquet(R+"out/forces/fixes.parquet",columns=["name","seg","sensor","day","date","x","y","family","grounded"]).sort_values(["seg","day"]).reset_index(drop=True); d["U"]=d.name.str.upper(); d["err"]=""
    k=d.merge(d,on="day",suffixes=("","2")); k=k[(k.seg<k.seg2)&(np.hypot(k.x-k.x2,k.y-k.y2)<.05)]; pr=k.groupby(["seg","seg2"]).size(); pr=pr[pr>=20]; print("COPY pairs",pr.to_dict())
    copy={b for a,b in pr.index}; d.loc[d.seg.isin(copy),"err"]="COPY"
    ev=[]
    for seg,q in d[~d.seg.isin(copy)].groupby("seg",sort=False):
        X,t,i0=q[["x","y"]].values,q.day.values,q.index[0]
        for kind,a,b in scan(X,t,VMAX):
            e=dict(kind=kind,seg=seg,U=q.U.iloc[0],family=q.family.iloc[0],a=a+i0,b=b+i0,date=q.date.iloc[a],days=int(t[b]-t[a]+1),step=np.hypot(*(X[b+1]-X[b])),v=np.hypot(*(X[b+1]-X[b]))/(t[b+1]-t[b])); ev.append(e)
            if kind in("SPIKE","LEAP"): d.loc[a+i0:b+i0,"err"]=kind
            else: d.loc[b+i0+1,"err"]=kind                      # only the landing day; which side is wrong is not known
    E=pd.DataFrame(ev); X=d[["x","y"]].values; D=d.day.values
    z=np.load(R+"raw/bathy/depth_3031_10km.npz")["h"]; from scipy.ndimage import binary_erosion
    L=binary_erosion(z<=0,np.ones((3,3))); land=L[((X[:,1]+5000)/10).round().astype(int).clip(0,1000),((X[:,0]+5000)/10).round().astype(int).clip(0,1000)]
    d["land"]=land; print("LAND",int(land.sum()),"in tracks",d.seg[land].nunique(),d[land].seg.value_counts().head(6).to_dict())
    n=len(d); print("\nevents and flagged positions"); print(E.groupby("kind").agg(events=("seg","size"),tracks=("seg","nunique"),families=("family","nunique"),median_step=("step","median"),max_step=("step","max")).round(0).to_string())
    print(d.err.replace("","ok").value_counts().to_dict(),"| moving only",d[~d.grounded].err.replace("","ok").value_counts().to_dict())
    a=pd.read_pickle(sys.argv[1]); a=a[(a.flag==1)&a.sensor.isin(["nic","oscat"])].copy(); a["U"]=a.name.str.upper(); a=a[a.lat<0]; q=xy(a); a["x"],a["y"]=q.T
    dist=lambda p,q: float(np.hypot(*(np.asarray(p)-np.asarray(q))))
    seg=d.seg.values; st=np.r_[np.hypot(*np.diff(X,axis=0).T),0]; sam=np.r_[seg[1:]==seg[:-1],False]
    ok=(d.err=="").values; c=np.flatnonzero(ok[1:-1]&sam[:-2]&sam[1:-1]&(st[:-2]>=S0)&(st[1:-1]>=S0))+1; ctl=E.iloc[:0].copy()
    ctl=pd.DataFrame(dict(kind="steady",seg=seg[c],U=d.U.values[c],family=d.family.values[c],a=c,b=c))
    for src in ("oscat","nic"):
        o={(u,t):(x,y) for u,t,x,y in a[a.sensor==src][["U","day","x","y"]].itertuples(index=False)}
        by={u:q.sort_values("day") for u,q in a[a.sensor==src].groupby("U")}
        print(f"\nsecond source {src}: confirmed share [95%], cases, families")
        def line(xs,name):
            if len(xs): v=[x[0] for x in xs]; fs=[x[1] for x in xs]; print(f"  {name:28s} {np.mean(v):.0%} {ci(v,fs)} n={len(v)} fam={len(set(fs))}")
            else: print(f"  {name:28s} no case")
        def spike(Z):
            r=[]
            for e in Z.itertuples():
                i,j=e.a-1,e.b+1; v=[]
                for m in range(e.a,e.b+1):
                    w=o.get((e.U,D[m]))
                    if w is None: continue
                    f=(D[m]-D[i])/(D[j]-D[i]); v.append(dist(w,X[i]+f*(X[j]-X[i]))<dist(w,X[m]))
                if v: r.append((np.mean(v)>.5,e.family))
            return r
        line(spike(E[E.kind=="SPIKE"]),"SPIKE"); line(spike(ctl),"  control: steady drift")
        T=E[E.kind=="LEAP"]
        for nm,col in (("LEAP, last frozen day","b"),("  placebo: first frozen day","a")):
            r=[]
            for e in T.itertuples():
                w=o.get((e.U,D[getattr(e,col)]))
                if w is not None: r.append((dist(w,X[e.b+1])<dist(w,X[e.b]),e.family))
            line(r,nm)
        for kd in ("SPEED","MOVE"):
            r=[]
            for e in E[E.kind==kd].itertuples():
                h=by.get(e.U)
                if h is None: continue
                w0,w1=o.get((e.U,D[e.b])),o.get((e.U,D[e.b+1]))
                if w0 is None or w1 is None: continue
                r.append((dist(w0,w1)<e.step/2,e.family))
            line(r,kd)
    mv=np.flatnonzero(ok&~d.grounded.values); print("\nrecall of planted spikes (km: 1, 3, 7 days)")
    for A in (15,30,60):
        rr=[]
        for L_ in (1,3,7):
            hit=tot=0
            while tot<300:
                i=int(rng.choice(mv)); lo,hi=i-15,i+L_+15
                if lo<0 or hi>=n or seg[lo]!=seg[hi] or not ok[lo:hi].all() or D[hi]-D[lo]!=hi-lo: continue
                Y=X[lo:hi].copy(); th=rng.uniform(0,2*np.pi); Y[15:15+L_]+=A*np.array([np.cos(th),np.sin(th)]); tot+=1
                hit+=any(kk=="SPIKE" and aa<=15+L_-1 and bb>=15 for kk,aa,bb in scan(Y,np.arange(len(Y)),VMAX))
            rr.append(f"{hit/tot:.0%}")
        print(f"  {A} km:",*rr)
    d[(d.err!="")|d.land][["seg","date","day","x","y","err","land"]].to_csv(R+"out/forces/track_errors.csv",index=False); E.drop(columns=["U"]).to_csv(R+"out/forces/track_error_events.csv",index=False)
    print("\nworst tracks",d[d.err.isin(["SPIKE","LEAP","SPEED","MOVE"])].seg.value_counts().head(10).to_dict()); y=d.date.str[:4].astype(int)//5*5; print("share of moving positions flagged by 5 years",(d.err!="")[~d.grounded].groupby(y[~d.grounded]).mean().round(3).to_dict())
    print(E[E.kind=="SPEED"].nlargest(8,"step")[["seg","date","step","v"]].round(0).to_string())
