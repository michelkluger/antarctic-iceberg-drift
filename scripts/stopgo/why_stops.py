"""Why do simulated bergs stop too often? Entries and exits of real stops counted the model's way and per stop. Rule in PREREG.md, 2026-12-23. Training years of window A."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts"); sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/stopgo")
from bathy import grid_at
R="C:/Users/miche/iceberg-drift/out/forces/"
def spells(d):                                        # d sorted by seg, day: in a stop?, day it began, id; a stop lasts until two fixes in a row (or the last one) lie 15 km or more from where it began
    X=d[["x","y"]].values; t=d.day.values; s=d.seg.to_numpy(object); g=d.grounded.values.astype(bool); n=len(d); on=np.zeros(n,bool); beg=np.full(n,np.nan); i=0
    e=np.r_[np.flatnonzero(s[1:]!=s[:-1])+1,n]; last=e[np.searchsorted(e,np.arange(n),"right")]
    while i<n:
        if not g[i]: i+=1; continue
        j=i+1; L=last[i]
        while j<L and not (np.hypot(*(X[j]-X[i]))>=15 and (j+1>=L or np.hypot(*(X[j+1]-X[i]))>=15)): j+=1
        on[i:j]=True; beg[i:j]=t[i]; i=j
    return on,beg
if __name__=="__main__":
    G={k:v.astype(float) for k,v in np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz").items()}
    # self-check: a berg that stops for 40 days and leaves makes one stop
    q=pd.DataFrame(dict(seg="a",day=np.arange(100),x=np.r_[np.arange(30)*5.,np.full(40,150.),150+np.arange(1,31)*5.],y=0.)); q["grounded"]=[abs(q.x[min(i+30,99)]-q.x[i])<15 if i+30<100 else False for i in range(100)]
    o,b=spells(q); assert (np.diff(o.astype(int))==1).sum()==1 and 38<=o.sum()<=48, o.sum()
    d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); d=d[pd.to_datetime(d.day,unit="D",origin="1976-01-01").dt.year<=2013].reset_index(drop=True)
    on,beg=spells(d); g=d.grounded.values.astype(bool); sg=d.seg.to_numpy(object); t=d.day.values; nx=(sg[1:]==sg[:-1])&(np.diff(t)==1); h=grid_at(np,G,"hs",d[["x","y"]].values)[:-1]; ok=nx
    old=ok&~g[:-1]&g[1:]; fo=ok&~g[:-1]; new=ok&on[1:]&(~on[:-1]|(beg[1:]!=beg[:-1])); fn=ok&(~on[:-1]|(on[1:]&(beg[1:]!=beg[:-1])))
    print("(1) entries per 1000 free days, the model's way / per stop; and entries that fall inside a stop already counted")
    for a,b in ((0,200),(200,350),(350,500),(500,1000),(1000,9999)):
        k=(h>=a)&(h<b); print(f"  {a}-{b} m: {1000*old[k].sum()/fo[k].sum():.1f} (n={old[k].sum()}) / {1000*new[k].sum()/fn[k].sum():.1f} (n={new[k].sum()}) | repeated {np.mean(on[:-1][k&old]&(beg[:-1][k&old]!=t[1:][k&old])):.0%}")
    ex=ok&g[:-1]&~g[1:]; print(f"    the model's label also ENDS: {1000*ex.sum()/(ok&g[:-1]).sum():.1f} per 1000 stuck days")
    end=pd.DataFrame(dict(s=sg,b=beg,t=t,on=on))[on].groupby(["s","b"],sort=False).t.agg(["min","max"]); lt=pd.Series(t).groupby(sg).max(); st=(end["max"]-end["min"]).values+1; cens=end["max"].values>=lt.reindex(end.index.get_level_values(0)).values
    def km(T): S=1.; return np.prod([1-((st==u)&~cens).sum()/max((st>=u).sum(),1) for u in range(1,T+1)])
    print("(2) real stops:",len(st),"| still going after 30, 60, 90, 180 days:",[f"{km(T):.0%}" for T in (30,60,90,180)])
    from stops_check import D
    import memory_coast as M
    for a,b in ((14,30),(30,60),(60,90)):
        r=[];m=[]
        for w in "ABCF":
            z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v8hz{'' if b==90 else f'_h{b}'}.npz",allow_pickle=True)); P=np.hypot(*M.past(z["seg"],z["day0"],z["x0"]).T); k=(P>60)&(grid_at(np,G,"hs",z["x0"])<500); r.append(grid_at(np,G,"hs",z["xe"][k])<500); c=z["cl"][k].astype(float); m.append((grid_at(np,G,"hs",c.reshape(-1,2)).reshape(c.shape[:2])<500).mean(1))
        r,m=np.concatenate(r),np.concatenate(m); print(f"(3) day {b}: in water under 500 m real {r.mean():.0%} model {m.mean():.0%} (n={len(r)})")
