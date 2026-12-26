"""Daily Sentinel-1 EW HH mosaics, 100 m, EPSG:3031, for the small-iceberg pilot. usage: [S1DIR=s1/sw2019 S1X0=-1895 S1Y1=1390] s1_get.py 2019-03-01 2019-05-31. Output raw/<S1DIR>/YYYYMMDDTHHMM.npy (uint16, 0 = no data)"""
import json,urllib.request,urllib.parse,time,io,os,sys,numpy as np,cv2
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
OUT="C:/Users/miche/iceberg-drift/raw/"+os.environ.get("S1DIR","s1pilot")+"/"; os.makedirs(OUT,exist_ok=True); X0,Y1,N,PX=float(os.environ.get("S1X0",-2640))*1e3,float(os.environ.get("S1Y1",1700))*1e3,4096,100.; T=Transformer.from_crs(4326,3031,always_xy=True)
def items(a,b):
    c=[(X0+u*N*PX,Y1-v*N*PX) for u,v in [(k/8,0) for k in range(8)]+[(1,k/8) for k in range(8)]+[(1-k/8,1) for k in range(8)]+[(0,1-k/8) for k in range(9)]]; ring=[list(T.transform(*p,direction="INVERSE")) for p in c]
    f=[]; url="https://planetarycomputer.microsoft.com/api/stac/v1/search"; body={"collections":["sentinel-1-grd"],"intersects":{"type":"Polygon","coordinates":[ring]},"datetime":f"{a}T00:00:00Z/{b}T23:59:59Z","limit":500}
    while body:
        d=json.load(urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=120)); f+=d["features"]; nx=[l for l in d.get("links",[]) if l["rel"]=="next"]; body=nx[0].get("body") if nx and d["features"] else None
    return f
def foot(x):
    m=np.zeros((128,128),np.uint8); g=x["geometry"]; P=g["coordinates"] if g["type"]=="Polygon" else [r for q in g["coordinates"] for r in q]
    for r in P: r=np.array(r); u,v=T.transform(r[:,0],r[:,1]); cv2.fillPoly(m,[np.round(np.c_[(np.array(u)-X0)/PX/32,(Y1-np.array(v))/PX/32]).astype(np.int32)],1)
    return m
def tile(iid,i,j):
    x,y=X0+j*2048*PX,Y1-i*2048*PX; b=f"{x:.0f},{y-2048*PX:.0f},{x+2048*PX:.0f},{y:.0f}"; p=urllib.parse.urlencode(dict(collection="sentinel-1-grd",item=iid,assets="hh",coord_crs="EPSG:3031",dst_crs="EPSG:3031",resampling="average"))
    for k in range(6):
        try: a=np.load(io.BytesIO(urllib.request.urlopen(f"https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/{b}/2048x2048.npy?{p}",timeout=180).read())); return np.where(a[-1]>0,a[0],0).astype(np.uint16)
        except Exception as e: err=e; time.sleep(2*2**k)
    print("fail",iid[-6:],str(err)[:80]); return None
if __name__=="__main__":
    f=[x for x in items(*sys.argv[1:3]) if x["properties"]["sar:instrument_mode"]=="EW" and "hh" in x["assets"]]; f=list({x["id"]:x for x in f}.values()); f.sort(key=lambda x:x["properties"]["datetime"]); ps=[]
    for x in f:
        t=np.datetime64(x["properties"]["datetime"][:19]); m=foot(x)
        if not m.any(): continue
        if ps and ps[-1]["pl"]==x["id"][:3] and t-ps[-1]["t1"]<np.timedelta64(6,"m"): ps[-1]["m"]|=m; ps[-1]["x"].append((x["id"],m)); ps[-1]["t1"]=t
        else: ps.append(dict(pl=x["id"][:3],t=t,t1=t,m=m.copy(),x=[(x["id"],m)]))
    best={}
    for p in ps:
        d=str(p["t"])[:10]; 
        if d not in best or p["m"].mean()>best[d]["m"].mean(): best[d]=p
    print("scenes",len(f),"passes",len(ps),"days",len(best),"cover",np.percentile([p["m"].mean() for p in best.values()],[10,50,90]).round(2)); t0=time.time(); ex=ThreadPoolExecutor(8)
    for d,p in sorted(best.items()):
        fn=OUT+str(p["t"]).replace("-","").replace(":","")[:13]+".npy"
        if os.path.exists(fn) or p["m"].mean()<.15: continue
        J=[(iid,i,j) for iid,m in p["x"] for i in (0,1) for j in (0,1) if m[i*64:i*64+64,j*64:j*64+64].any()]; M=np.zeros((N,N),np.uint16)
        for (iid,i,j),a in zip(J,ex.map(lambda q:tile(*q),J)):
            if a is not None: s=M[i*2048:i*2048+2048,j*2048:j*2048+2048]; k=s==0; s[k]=a[k]
        np.save(fn,M); print(d,len(J),"filled",round(float((M>0).mean()),2),"s",round(time.time()-t0),flush=True)
    print("GETDONE")
