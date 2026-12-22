"""Blind contact sheets for radar_cases.json: resting place before | after, 120 km wide, shuffled. The key (key.json) stays unread until the judging is written down."""
import json, io, os, sys, time, urllib.request, urllib.parse, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
R="C:/Users/miche/iceberg-drift/"; S2=sys.argv[1] if len(sys.argv)>1 else ""; OUT=R+f"raw/radar_chips{S2}/"; os.makedirs(OUT,exist_ok=True); W=60; N=400
C=[c for c in json.load(open(R+"out/forces/stopgo/radar_cases"+S2+".json")) if c.get("before_img") and c.get("old_after") and not c.get("short")]
def chip(xy,q):
    f=f"{OUT}{q[1]}_{xy[0]:.0f}_{xy[1]:.0f}.npy"
    if os.path.exists(f): return np.load(f)
    x,y=xy[0]*1000,xy[1]*1000; b=f"{x-W*1000:.0f},{y-W*1000:.0f},{x+W*1000:.0f},{y+W*1000:.0f}"; p=urllib.parse.urlencode(dict(collection="sentinel-1-grd",item=q[1],assets=q[2][0],coord_crs="EPSG:3031",dst_crs="EPSG:3031"))
    for k in range(6):
        try: a=np.load(io.BytesIO(urllib.request.urlopen(f"https://planetarycomputer.microsoft.com/api/data/v1/item/bbox/{b}/{N}x{N}.npy?{p}",timeout=180).read())); break
        except Exception as e: err=e; time.sleep(3*2**k)
    else: print("fail",str(err)[:80]); return None
    v=np.where(a[-1]>0,a[0].astype(float),np.nan) if a.shape[0]>1 else a[0].astype(float); v[v==0]=np.nan; np.save(f,v.astype(np.float32)); return v
def best(xy,qs):                                                                # first candidate that covers the crop; else the fullest
    t=[]
    for q in qs[:4]:
        v=chip(xy,q)
        if v is None: continue
        s=np.isfinite(v).mean(); t.append((s,v,q[0]))
        if s>.95: break
    return max(t,key=lambda u:u[0]) if t else None
def do(c): return best(c["rest"],c["before_img"]),best(c["rest"],c["old_after"])
with ThreadPoolExecutor(3) as ex: P=list(ex.map(do,C))
ok=[i for i,(a,b) in enumerate(P) if a and b and min(a[0],b[0])>.6]; print("cases",len(C),"usable",len(ok))
def img(v):
    g=np.log(np.maximum(v,1)); lo,hi=np.nanpercentile(g,[2,99.5]); u=np.where(np.isfinite(g),np.clip((g-lo)/(hi-lo),0,1)*255,0).astype(np.uint8); im=Image.fromarray(u).convert("RGB"); d=ImageDraw.Draw(im); m=N//2
    d.ellipse([m-67,m-67,m+67,m+67],outline=(255,170,0)); return im             # ring: 20 km around the resting place
o=np.random.default_rng(20261222+len(S2)).permutation(ok); per=8
for s in range(0,len(o),per):
    S=Image.new("RGB",(4*N+30,4*(N+22)),(40,40,40)); d=ImageDraw.Draw(S)
    for k,i in enumerate(o[s:s+per]):
        x0,y0=(k%2)*(2*N+20),(k//2)*(N+22); d.text((x0+4,y0+4),f"#{s+k}   before | after",fill=(255,255,255)); S.paste(img(P[i][0][1]),(x0,y0+20)); S.paste(img(P[i][1][1]),(x0+N+4,y0+20))
    S.save(f"{OUT}sheet_{s//per:02d}.png")
json.dump([dict(n=int(k),leave=C[i]["leave"],name=C[i]["name"],month=C[i]["month"],year=C[i]["year"],since=C[i]["since"],fam=C[i]["fam"],tb=P[i][0][2],ta=P[i][1][2],t0=C[i]["t0"]) for k,i in enumerate(o)],open(OUT+"key.json","w")); print("sheets",-(-len(o)//per))
