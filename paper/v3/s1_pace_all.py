"""Small icebergs against the pack ice, all Sentinel-1 box-seasons. Rule in PREREG (Sentinel-1 expansion)."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from s1_common import *
def one(S):
    L=pd.read_parquet(R+f"raw/s1/{S}/links_final.parquet").sort_values(["id","t0"]); dt=(L.t1-L.t0).dt.total_seconds()/86400
    L["bx"],L["by"],L["cx"],L["cy"]=(L.px1-L.px0)*PX/dt,-(L.py1-L.py0)*PX/dt,L.ix*PX/dt,-L.iy*PX/dt; L["dt"]=dt; L["d"]=(L.t0-L.t0.min()).dt.total_seconds()/86400
    g=L.groupby("id"); net=np.hypot(g.px1.last()-g.px0.first(),g.py1.last()-g.py0.first())*PX
    ids=list(g.groups); par={i:i for i in ids}
    def root(i):
        while par[i]!=i: i=par[i]
        return i
    P={i:h[["d","px0","py0"]].values for i,h in g}
    for a in range(len(ids)):
        for b in range(a):
            p,q=P[ids[a]],P[ids[b]]; near=(abs(p[:,None,0]-q[None,:,0])<=2)&(np.hypot(p[:,None,1]-q[None,:,1],p[:,None,2]-q[None,:,2])*PX<=10)
            if near.any(): par[root(ids[a])]=root(ids[b])
    L["grp"]=L.id.map(root); L["net"]=L.id.map(net)
    
    for c in ("grp","id"): L[c]=S+"_"+L[c].astype(str)
    L["S"]=S; return L
def slope(q):
    b=np.r_[q.bx,q.by]; c=np.r_[q.cx,q.cy]; X=np.c_[c,np.r_[np.ones(len(q)),np.zeros(len(q))],np.r_[np.zeros(len(q)),np.ones(len(q))]]; return np.linalg.lstsq(X,b,rcond=None)[0][0]
rg=np.random.default_rng(1)
def show(n,q):
    G=[h for _,h in q.groupby("grp")]; s=[slope(pd.concat([G[i] for i in rg.integers(0,len(G),len(G))])) for _ in range(2000)] if len(G)>2 else [np.nan]; r=np.corrcoef(np.r_[q.bx,q.by],np.r_[q.cx,q.cy])[0,1]
    print(f"{n:34s} slope {slope(q):.2f} [{np.nanpercentile(s,2.5):.2f}, {np.nanpercentile(s,97.5):.2f}] r {r:.2f} links {len(q)} tracks {q.id.nunique()} groups {len(G)} | median km/day iceberg {np.median(np.hypot(q.bx,q.by)):.2f} ice {np.median(np.hypot(q.cx,q.cy)):.2f}")

A={S:one(S) for S in ("sw2018","sw2019","sw2020","sw2021","sw2025","sw2026","lc2020","lc2021")}
def pool(*s): q=pd.concat([A[i] for i in s]); return q[(q.ni>=3)&(q.net>1)]
P=pool("sw2019","sw2020","sw2025"); show("PRIMARY passing seasons",P)
for s in A:
    q=pool(s); 
    if len(q)>5: show("  "+s,q)
W5=pool("sw2018","sw2019","sw2020","sw2021","sw2025"); show("all south-west seasons",W5); show("  5+ patches agreeing",W5[(W5.ni>=5)&(W5.isp<=5)]); show("  under 3 km2",W5[W5.area<3]); show("  3 km2 and more",W5[W5.area>=3]); show("  ice faster than 2 km/day",W5[np.hypot(W5.cx,W5.cy)>2]); show("  gap 1.5 days or more",W5[W5.dt>=1.5])
q=pd.concat([A[i] for i in ("sw2018","sw2019","sw2020","sw2021","sw2025","sw2026")]); show("  with still icebergs too",q[q.ni>=3]); print("links without 3 ice patches",round(float((q[q.net>1].ni<3).mean()),2))
for n,Z in (("primary",P),("all south-west",W5)):
    c=[]
    for _ in range(300):
        k=Z.copy(); key=k.S+k.im0.astype(str); src=k.assign(key=key).groupby("key")[["cx","cy"]].median(); t=src.index.values; k[["cx","cy"]]=src.loc[key.map(dict(zip(t,rg.permutation(t))))].values; c.append(slope(k))
    print("control, ice of another date,",n,np.round(np.percentile(c,[2.5,50,97.5]),2))
h=W5.assign(rel=np.hypot(W5.bx-W5.cx,W5.by-W5.cy)); print("median difference iceberg minus ice km/day",h.rel.median().round(2)); g=W5.groupby("grp"); print(pd.DataFrame(dict(links=g.size(),area=g.area.median().round(1),slope=g.apply(slope).round(2),ice=g.apply(lambda q:np.median(np.hypot(q.cx,q.cy))).round(1))).to_string())
