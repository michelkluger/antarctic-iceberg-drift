"""Runs of 3+ clear Landsat 8/9 (and Sentinel-2) photos of one giant in pack ice, gaps up to 4 days."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
import s1_giants as g,numpy as np,pandas as pd,cv2
from concurrent.futures import ThreadPoolExecutor
m=pd.read_parquet(g.R+"paper/v2/out/moves.parquet"); m=m[m.day>=13600]; m=m[m.ice>=.6]; t=pd.read_parquet(g.R+"paper/v2/out/tracks.parquet",columns=["seg","day","x","y"]); t=t[t.day>=13600]; FX={s:(q.day.values,q.x.values,q.y.values) for s,q in t.groupby(t.seg.astype(str))}
m["t"]=g.D0+pd.to_timedelta(m.day,"D"); m=m[m.t.dt.month.isin([9,10,11,12,1,2,3])]; J=[(str(s),h) for (s,p),h in m.groupby(["seg",m.t.dt.to_period("M")])]; print("giant-months",len(J),"giants",m.seg.nunique(),flush=True)
def one(j):
    s,h=j; fx=FX.get(s); o=[]
    if fx is None: return o
    a,b=h.day.min()-5,h.day.max()+14; k=(fx[0]>=a)&(fx[0]<=b)
    if k.sum()<3: return o
    D,X,Y=fx[0][k],fx[1][k],fx[2][k]; x0,x1,y0,y1=X.min()-5,X.max()+5,Y.min()-5,Y.max()+5; ring=[list(g.T.transform(u*1e3,v*1e3,direction="INVERSE")) for u,v in ((x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0))]
    b_={"collections":["landsat-c2-l2","sentinel-2-l2a"],"intersects":{"type":"Polygon","coordinates":[ring]},"datetime":f"{g.D0+pd.Timedelta(days=int(a)):%Y-%m-%d}T00:00:00Z/{g.D0+pd.Timedelta(days=int(b)):%Y-%m-%d}T23:59:59Z","query":{"eo:cloud_cover":{"lt":30}},"limit":250}
    try:
        I=[]
        for _ in range(4):
            d=g.post(b_); I+=d["features"]; nx=[l for l in d.get("links",[]) if l["rel"]=="next"]
            if not nx or not d["features"]: break
            b_=nx[0].get("body")
    except Exception as e: return o
    for q in I:
        T=(pd.Timestamp(q["properties"]["datetime"][:19])-g.D0).total_seconds()/86400; i=np.abs(D+.5-T).argmin()
        if abs(D[i]+.5-T)>2: continue
        c=q["geometry"]; r=np.array(max(c["coordinates"] if c["type"]=="Polygon" else [r for p in c["coordinates"] for r in p],key=len)); u,v=g.T.transform(r[:,0],r[:,1]); d=cv2.pointPolygonTest((np.c_[u,v]/1e3).astype(np.float32).reshape(-1,1,2),(float(X[i]),float(Y[i])),True)
        if d>12: o.append((s,T,q["collection"][:8],q["id"],q["properties"].get("eo:cloud_cover"),X[i],Y[i],float(h.ice.mean()),float(h.length.median()),d))
    return o
with ThreadPoolExecutor(8) as ex: A=[q for o in ex.map(one,J) for q in o]
A=pd.DataFrame(A,columns="seg t coll id cloud x y ice length edge".split()).drop_duplicates(["seg","id"]).sort_values(["seg","t"]).reset_index(drop=True); A.to_parquet(g.OUT+"photos.parquet"); print("clear photos",len(A),A.coll.value_counts().to_dict(),"giants",A.seg.nunique())
R=[]
for s,h in A.groupby("seg"):
    h=h[np.r_[True,np.diff(h.t)>.02]]; br=np.r_[0,np.cumsum(np.diff(h.t.values)>4)]
    for k in np.unique(br):
        c=h[br==k]
        if len(c)>=3 and c.t.max()-c.t.min()>1.5: R.append((s,(g.D0+pd.Timedelta(days=c.t.min())).strftime("%Y-%m-%d"),len(c),int((c.coll=="landsat-").sum()),round(c.t.max()-c.t.min(),1),round(c.cloud.median()),round(c.ice.mean(),2),round(c.length.iloc[0]),round(np.hypot(c.x.iloc[-1]-c.x.iloc[0],c.y.iloc[-1]-c.y.iloc[0]),1)))
R=pd.DataFrame(R,columns="seg start photos landsat days cloud ice length moved_km".split()).sort_values("photos",ascending=False); print("runs",len(R)); print(R.head(45).to_string()); print("PRDONE")
