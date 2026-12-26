"""Slope of giants on nearby ice (radar) and on the distant ring product, same pairs. Rule in PREREG."""
import numpy as np,pandas as pd
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; O=R+"raw/s1/giants/"; K=pd.read_json("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/giants_key.json"); bad={0,3,5,7,9,10,14,41,42,44,28,8,32}; dec=set(K.index[K.true==0]); print("decoys caught",len(dec&bad),"of",len(dec),"| real pairs judged right",sum(i not in bad for i in K.index if i not in dec),"of",len(K)-len(dec))
z=pd.read_parquet(O+"result.parquet"); P=pd.read_parquet(O+"pairs.parquet"); z=z[z.why=="ok"].reset_index(drop=True); z["n"]=z.n.astype(int); assert z.n.is_unique
for c in ("seg","family","depth","dc","length","day","t0","yr"): z[c]=P[c].values[z.n]
print("ok pairs",len(z),"families",z.family.nunique(),"giants",z.seg.nunique()); shelf=[P.seg[int(K.n[i])] for i in (8,32)]; print("shelf slab segments",shelf)
I=np.load(R+"raw/icemotion_ring.npy",mmap_mode="r"); G=np.load(R+"raw/icemotion.npz"); gx,gy=G["x"],G["y"]; T=Transformer.from_crs("EPSG:3031","+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); X,Y=T.transform(z.px.values*1e3,z.py.values*1e3); o=[]; off=(pd.Timestamp("1991-01-01")-pd.Timestamp("1976-01-01")).days
for d,dt,x,y in zip(z.t0-off,z.dt,X,Y):
    k=np.arange(int(d),int(d+dt)+1); k=k[k<len(I)]; o.append(np.nanmean(I[k,int(round((gy[0]-y)/75)),int(round((x-gx[0])/75))].astype(float),0) if len(k) else [np.nan]*2)
z[["cxr","cyr"]]=np.array(o)
rg=np.random.default_rng(5); ctl=[]
for s,h in z.groupby("seg"):
    i=h.index.values; j=np.roll(i,1) if len(i)>1 else i; ctl+=[(a,b) for a,b in zip(i,j) if a!=b]
ctl=dict(ctl); z["cxk"]=[z.cxb.get(ctl[i],np.nan) if i in ctl else np.nan for i in z.index]; z["cyk"]=[z.cyb.get(ctl[i],np.nan) if i in ctl else np.nan for i in z.index]
z[["cxk","cyk"]]=z[["cxk","cyk"]].astype(float)
def S(q,c):
    n=len(q); e=np.ones(n); u=np.zeros(n); return np.linalg.lstsq(np.c_[np.r_[q["cx"+c],q["cy"+c]],np.r_[e,u],np.r_[u,e]],np.r_[q.bx,q.by],rcond=None)[0][0]
def bs(q,f,B=2000):
    ix=[np.flatnonzero(q.family.values==k) for k in q.family.unique()]; v=[f(q.iloc[np.concatenate([ix[a] for a in rg.integers(0,len(ix),len(ix))])]) for _ in range(B)]; return np.nanpercentile(v,[2.5,97.5])
def show(lab,q,c):
    q=q[q["cx"+c].notna()]
    if len(q)<20 or q.family.nunique()<5: print(f"{lab:48s} too few ({len(q)})"); return
    l,h=bs(q,lambda w:S(w,c)); A=np.r_[q.bx,q.by]; B=np.r_[q["cx"+c],q["cy"+c]]; print(f"{lab:48s} {S(q,c):.2f} [{l:.2f}, {h:.2f}] r {np.corrcoef(A,B)[0,1]:.2f} pairs {len(q)} families {q.family.nunique()} | median km/day berg {np.median(np.hypot(q.bx,q.by)):.1f} ice {np.median(np.hypot(q['cx'+c],q['cy'+c])):.1f}")
show("PRIMARY ice 20-45 km",z,"b"); show("ice 5-20 km",z,"a"); show("ice 45-90 km",z,"c"); show("ring 100-250 km",z,"r"); show("CONTROL ice of another pair",z,"k")
s=z[z.cxb.notna()&z.cxr.notna()]; print("SAME PAIRS",len(s)); show("  near",s,"b"); show("  ring",s,"r"); print("  near minus ring",round(S(s,"b")-S(s,"r"),2),bs(s,lambda w:S(w,"b")-S(w,"r")).round(2))
for d,n in enumerate(("under 1000 m","1000-3000 m","over 3000 m")): show(n+", near",s[s.dc==d],"b"); show(n+", ring",s[s.dc==d],"r")
for c,n in (("b","near"),("r","ring")): f=lambda w:S(w[w.dc==2],c)-S(w[w.dc==0],c); print("over 3000 minus under 1000,",n,round(f(s),2),bs(s,f).round(2))
m=z[np.hypot(z.bx,z.by)>.5]; show("giant moves > 0.5 km/day, near",m,"b"); show("without shelf slab, near",z[~z.seg.isin(shelf)],"b"); show("length under 25 km, near",z[z.ln<25],"b"); show("length 25 km or more, near",z[z.ln>=25],"b"); show("10+ patches, ice spread < 1, near",z[(z.nb>=10)&(z.spb<1)],"b")
d=z[z.cxb.notna()]; print("median |giant - near ice| km/day",np.median(np.hypot(d.bx-d.cxb,d.by-d.cyb)).round(2),"| still giants (<0.3) with moving ice (>1):",int(((np.hypot(d.bx,d.by)<.3)&(np.hypot(d.cxb,d.cyb)>1)).sum()),"of",len(d))
z.to_parquet(O+"pace.parquet")
