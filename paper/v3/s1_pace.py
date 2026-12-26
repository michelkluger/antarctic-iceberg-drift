"""Pilot: do small icebergs keep pace with the pack ice in the same radar images? Rule in PREREG (third try)."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from s1_common import *
import json
K=pd.read_json(sys.argv[1]); V=json.load(open(IMG+"verdicts3.json")); K["said"]=["no" if i in V["no"] else "unsure" if i in V["unsure"] else "same" for i in range(len(K))]; print(pd.crosstab(K.said,K.true)); ok=((K.said=="same")&(K.true==1)).sum()/(K.true==1).sum(); print("TEST 3 right:",round(ok,3))
if ok<.9: print("FAIL: stop"); sys.exit()
L=pd.read_parquet(IMG+"links_final.parquet").sort_values(["id","t0"]); dt=(L.t1-L.t0).dt.total_seconds()/86400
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
def slope(q):
    b=np.r_[q.bx,q.by]; c=np.r_[q.cx,q.cy]; X=np.c_[c,np.r_[np.ones(len(q)),np.zeros(len(q))],np.r_[np.zeros(len(q)),np.ones(len(q))]]; return np.linalg.lstsq(X,b,rcond=None)[0][0]
rg=np.random.default_rng(1)
def show(n,q):
    G=[h for _,h in q.groupby("grp")]; s=[slope(pd.concat([G[i] for i in rg.integers(0,len(G),len(G))])) for _ in range(2000)] if len(G)>2 else [np.nan]; r=np.corrcoef(np.r_[q.bx,q.by],np.r_[q.cx,q.cy])[0,1]
    print(f"{n:34s} slope {slope(q):.2f} [{np.nanpercentile(s,2.5):.2f}, {np.nanpercentile(s,97.5):.2f}] r {r:.2f} links {len(q)} tracks {q.id.nunique()} groups {len(G)} | median km/day iceberg {np.median(np.hypot(q.bx,q.by)):.2f} ice {np.median(np.hypot(q.cx,q.cy)):.2f}")
W=L[(L.ni>=3)]; print("links",len(L),"with 3+ ice patches",len(W)); M=W[W.net>1]
show("PRIMARY moving",M); show("all kept",W); show("5+ patches, agree within 5 px",M[(M.ni>=5)&(M.isp<=5)]); show("under 3 km2",M[M.area<3]); show("3 km2 and more",M[M.area>=3])
for (n,h) in M.groupby("grp"): print("  group",n,"tracks",h.id.nunique(),"links",len(h),"slope",round(slope(h),2) if len(h)>3 else None,"ice km/day",round(float(np.median(np.hypot(h.cx,h.cy))),2),"px",int(h.px0.median()),int(h.py0.median()),str(h.t0.min())[:10])
c=[]
for _ in range(300):
    Q=M.copy(); t=np.array(sorted(M.im0.unique())); sh=dict(zip(t,rg.permutation(t))); src=M.groupby("im0")[["cx","cy"]].median(); Q[["cx","cy"]]=src.loc[Q.im0.map(sh)].values; c.append(slope(Q))
print("control, ice of another date: slope",np.round(np.percentile(c,[2.5,50,97.5]),2))
