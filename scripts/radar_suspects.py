"""Blind radar check of the SPIKE and LEAP suspects of track_errors.py. Rule: scripts/stopgo/PREREG.md, 2026-12-27.
Writes contact sheets and key.json to raw/radar_chips3/; the key stays unread until the labels are saved."""
import json, io, os, time, urllib.request, urllib.parse, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
from PIL import Image, ImageDraw
R="C:/Users/miche/iceberg-drift/"; OUT=R+"raw/radar_chips3/"; os.makedirs(OUT,exist_ok=True); PC="https://planetarycomputer.microsoft.com/api/"
W,N,RING=60,400,10; rng=np.random.default_rng(20261227); INV=Transformer.from_crs(3031,4326,always_xy=True); D0=pd.Timestamp("1976-01-01"); day=lambda t:(t-D0).days; S1=day(pd.Timestamp("2014-10-15"))
d=pd.read_parquet(R+"out/forces/fixes.parquet",columns=["name","seg","sensor","day","date","x","y","family","grounded"]).sort_values(["seg","day"]).reset_index(drop=True)
f=pd.read_csv(R+"out/forces/track_errors.csv"); d=d.merge(f[["seg","day","err"]],on=["seg","day"],how="left"); bad=d.err.notna().values
E=pd.read_csv(R+"out/forces/track_error_events.csv"); X=d[["x","y"]].values; T=d.day.values; seg=d.seg.values; n=len(d); asc=(d.sensor=="ascat").values&(T>=S1)
for e in E.sample(200,random_state=0).itertuples(): assert seg[e.a]==e.seg==seg[e.b+1] and d.date[e.a]==e.date     # event indices match this table
def cand(kind,a,opts): return dict(kind=kind,seg=seg[a],name=d.name[a],fam=str(d.family[a]),a=int(a),opts=opts)
def line(i,j,m): return X[i]+(T[m]-T[i])/(T[j]-T[i])*(X[j]-X[i])
G={"SPIKE":[],"LEAP":[],"steady":[],"frozen":[]}; seps=[]
for e in E[E.kind.isin(["SPIKE","LEAP"])].itertuples():
    if not asc[e.a]: continue
    o=[]
    for m in range(e.a,e.b+1):
        i=e.a-1 if e.kind=="SPIKE" else e.a
        if e.kind=="LEAP" and (T[m]-T[i])/(T[e.b+1]-T[i])<.5: continue
        p=line(i,e.b+1,m); s=np.hypot(*(p-X[m]))
        if 15<=s<=70: o.append((int(m),p.tolist())); seps.append(s)
    if o: G[e.kind].append(cand(e.kind,e.a,o))
def decoy(m): s,th=rng.choice(seps),rng.uniform(0,2*np.pi); return (X[m]+s*np.array([np.cos(th),np.sin(th)])).tolist()
st=np.r_[np.hypot(*np.diff(X,axis=0).T),0]; dt=np.r_[np.diff(T),0]; near=np.convolve(bad,np.ones(11),"same")>0; mv=~d.grounded.values
for m in rng.permutation(np.flatnonzero(asc&mv&~near))[:4000]:
    if m>5 and m<n-5 and seg[m-5]==seg[m+5] and st[m-1]>0: G["steady"].append(cand("steady",m,[(int(m),decoy(m))]))
i=0
while i<n-1:
    j=i
    while j<n-1 and seg[j+1]==seg[i] and st[j]==0 and dt[j]==1: j+=1
    if j-i>=2 and j<n-1 and seg[j+1]==seg[i] and asc[i] and not bad[i:j+2].any() and 2<=st[j]<15: G["frozen"].append(cand("frozen",i,[(int(m),decoy(m)) for m in range(i+(j-i+1)//2,j+1)]))
    i=j+1
print("candidates",{k:len(v) for k,v in G.items()})
def get(url,data=None,to=90):
    for k in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(url,data,{"Content-Type":"application/json"} if data else {}),timeout=to).read()
        except Exception as e: err=e; time.sleep(2*2**k)
    print("fail",str(err)[:80],flush=True); return None
def stac(p,a,b):
    lo,la=INV.transform(p[0]*1000,p[1]*1000); q=dict(collections=["sentinel-1-grd"],intersects=dict(type="Point",coordinates=[lo,la]),datetime=f"{(D0+pd.Timedelta(days=int(a))).date()}T00:00:00Z/{(D0+pd.Timedelta(days=int(b))).date()}T23:59:59Z",limit=100)
    r=get(PC+"stac/v1/search",json.dumps(q).encode()); F=json.loads(r)["features"] if r else []
    return [(day(pd.Timestamp(z["properties"]["datetime"]).tz_localize(None)),z["id"],[b_ for b_ in z["assets"] if b_ in("hh","vv")][0]) for z in F if {"hh","vv"}&set(z["assets"])]
def chip(p,q):
    c=f"{OUT}{q[1]}_{p[0]:.0f}_{p[1]:.0f}.npy"
    if os.path.exists(c): return np.load(c)
    x,y=p[0]*1000,p[1]*1000; b=f"{x-W*1000:.0f},{y-W*1000:.0f},{x+W*1000:.0f},{y+W*1000:.0f}"; u=urllib.parse.urlencode(dict(collection="sentinel-1-grd",item=q[1],assets=q[2],coord_crs="EPSG:3031",dst_crs="EPSG:3031"))
    r=get(PC+f"data/v1/item/bbox/{b}/{N}x{N}.npy?{u}",to=180)
    if r is None: return None
    a=np.load(io.BytesIO(r)); v=a[0].astype(np.float32); v[(a[-1]==0)|(v==0)]=np.nan; np.save(c,v); return v
def full(p,qs):
    for q in qs[:3]:
        v=chip(p,q)
        if v is not None and np.isfinite(v).mean()>.8: return v
def do(c):
    o=dict(c["opts"]); ms=sorted(o); a=c["a"]; last=a if c["kind"] in("LEAP","frozen") else a-1
    im=stac(X[ms[len(ms)//2]],T[ms[0]],T[ms[-1]]); hit=[(m,[q for q in im if q[0]==T[m]]) for m in ms[::-1]]; hit=[h for h in hit if h[1]]
    if not hit: return None
    pos={int(T[k]):X[k] for k in range(max(a-14,0),last+1) if seg[k]==seg[a] and T[a]-12<=T[k] and not (bad[k] and k!=a)}
    if not pos: return None
    ref=[q for q in stac(X[last],min(pos),max(pos)) if q[0] in pos]; ref.sort(key=lambda q:-q[0])
    for m,qs in hit[:2]:
        mid=(X[m]+np.array(o[m]))/2; v=full(mid,qs)
        if v is None: continue
        for q in ref[:3]:
            r=full(pos[q[0]],[q])
            if r is not None: return dict(c,m=int(m),date=d.date[m],img=v,ref=r,refday=int(T[m]-q[0]),mid=mid,alt=o[m])
    return None
P=[]
for k,want in dict(SPIKE=30,LEAP=30,steady=15,frozen=15).items():
    L,cnt=[],{}
    for i in rng.permutation(len(G[k])):
        c=G[k][i]
        if cnt.get(c["name"],0)<6: cnt[c["name"]]=cnt.get(c["name"],0)+1; L.append(c)
    got,use,tried=[],{},0
    with ThreadPoolExecutor(4) as ex:
        while len(got)<want and tried<min(len(L),240):
            for r in ex.map(do,L[tried:tried+12]):
                if r and use.get(r["name"],0)<2 and len(got)<want: got.append(r); use[r["name"]]=use.get(r["name"],0)+1
            tried+=12
    print(k,"tried",min(tried,len(L)),"usable",len(got),"families",len({g["fam"] for g in got}),flush=True); P+=got
def pic(v,marks):
    g=np.log(np.maximum(v,1)); lo,hi=np.nanpercentile(g,[2,99.5]); u=np.where(np.isfinite(g),np.clip((g-lo)/(hi-lo),0,1)*255,0).astype(np.uint8); im=Image.fromarray(u).convert("RGB"); q=ImageDraw.Draw(im); s=N/(2*W)
    for x,y,t in marks: a,b=N/2+x*s,N/2-y*s; q.ellipse([a-RING*s,b-RING*s,a+RING*s,b+RING*s],outline=(255,170,0),width=2); q.text((a+RING*s*.75,b-RING*s*1.05),t,fill=(255,255,0),font_size=20)
    return im
key=[]
o=rng.permutation(len(P)); per=6
for s in range(0,len(o),per):
    S=Image.new("RGB",(4*N+30,3*(N+22)),(40,40,40)); q=ImageDraw.Draw(S)
    for k,i in enumerate(o[s:s+per]):
        c=P[i]; one=bool(rng.random()<.5); a,b=X[c["m"]]-c["mid"],np.array(c["alt"])-c["mid"]; x0,y0=(k%2)*(2*N+20),(k//2)*(N+22)
        q.text((x0+4,y0+4),f"#{s+k}   earlier ({c['refday']} days before) | the day",fill=(255,255,255)); S.paste(pic(c["ref"],[(0,0,"")]),(x0,y0+20)); S.paste(pic(c["img"],[(*a,"1" if one else "2"),(*b,"2" if one else "1")]),(x0+N+4,y0+20))
        key.append(dict(n=s+k,kind=c["kind"],rec="1" if one else "2",seg=c["seg"],fam=c["fam"],date=c["date"],refday=c["refday"],sep=float(np.hypot(*(a-b)))))
    S.save(f"{OUT}sheet_{s//per:02d}.png")
json.dump(key,open(OUT+"key.json","w")); print("cases",len(P),"sheets",-(-len(o)//per),"DONE")
