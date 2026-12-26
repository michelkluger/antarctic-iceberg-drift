"""Giants against nearby pack ice in Sentinel-1 image pairs. Rule in PREREG. usage: s1_giants.py select | run [max pairs]"""
import os,sys,json,io,time,urllib.request,urllib.parse; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
import numpy as np,pandas as pd,cv2
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; NEW=os.environ.get("GNEW")=="1"; OUT=R+("raw/s1/giants_new/" if NEW else "raw/s1/giants/"); OUT=os.environ.get("GOUT",OUT); os.makedirs(OUT+"chips",exist_ok=True); os.makedirs(OUT+"patches",exist_ok=True); D0=pd.Timestamp("1976-01-01"); T=Transformer.from_crs(4326,3031,always_xy=True); H=102.4; NP=2048; cv2.setNumThreads(1)
API="https://planetarycomputer.microsoft.com/api/"
def post(b):
    for k in range(6):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(API+"stac/v1/search",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=120))
        except Exception as e: err=e; time.sleep(2**k)
    raise err
def select():
    m=pd.read_parquet(R+"paper/v2/out/moves.parquet"); m["t"]=D0+pd.to_timedelta(m.day,"D"); lo,hi=("2021-04-01","2025-11-01") if NEW else ("2015-04-01","2020-12-25")
    if NEW:
        import netCDF4
        for y in (2024,2025):
            for mo in range(4,11):
                k=np.flatnonzero((m.t.dt.year==y)&(m.t.dt.month==mo)); f=__import__("glob").glob(R+f"raw/seaice_v6/sic_pss25_{y}{mo:02d}_*.nc")[0]; d=netCDF4.Dataset(f); v=[q for q in d.variables if "conc_monthly" in q and "std" not in q and "qa" not in q][0]; a=np.ma.filled(d[v][0].astype("f4"),np.nan); a[(a<0)|(a>1)]=np.nan; X,Y=np.asarray(d["x" if "x" in d.variables else "xgrid"][:])/1e3,np.asarray(d["y" if "y" in d.variables else "ygrid"][:])/1e3; assert a.shape==(len(Y),len(X)); m.iloc[k,m.columns.get_loc("ice")]=a[np.abs(Y[:,None]-m.y.values[k]).argmin(0),np.abs(X[:,None]-m.x.values[k]).argmin(0)]
        print("ice cover missing by year",m[m.t.dt.month.between(4,10)&(m.t>=lo)].groupby(m.t.dt.year).ice.apply(lambda s:round(s.isna().mean(),2)).to_dict())
    m=m[(m.past30>=15)&(m.ice>=.86)&(m.t>=lo)&(m.t<hi)&m.t.dt.month.between(4,10)].copy(); sg="seg" if "seg" in m else "berg"; m["dc"]=np.where(m.depth<1000,0,np.where(m.depth<=3000,1,2)); print("moves",len(m),"segments",m[sg].nunique(),"families",m.family.nunique(),m.groupby("dc").size().to_dict()); fx_=pd.read_parquet(R+"paper/v2/out/tracks.parquet",columns=["seg","day","x","y"]); fx_=fx_[fx_.day>14000]; global FX; FX={s:(g.day.values,g.x.values,g.y.values) for s,g in fx_.groupby(fx_.seg.astype(str))}; print("segments with fixes",sum(s in FX for s in m[sg].unique())); jobs=[(s,p,h) for (s,p),h in m.groupby([sg,m.t.dt.to_period("M")]) if len(h)>=1]; print("giant-months",len(jobs),flush=True)
    def one(j):
        s,p,h=j; x0,x1,y0,y1=h.x.min()-60,h.x.max()+60,h.y.min()-60,h.y.max()+60; c=[(x0+(x1-x0)*u,y0+(y1-y0)*v) for u,v in [(k/4,0) for k in range(4)]+[(1,k/4) for k in range(4)]+[(1-k/4,1) for k in range(4)]+[(0,1-k/4) for k in range(5)]]; ring=[list(T.transform(a*1e3,b*1e3,direction="INVERSE")) for a,b in c]
        b={"collections":["sentinel-1-grd"],"intersects":{"type":"Polygon","coordinates":[ring]},"datetime":f"{h.t.min()-pd.Timedelta(days=5):%Y-%m-%d}T00:00:00Z/{h.t.max()+pd.Timedelta(days=9):%Y-%m-%d}T23:59:59Z","query":{"sar:instrument_mode":{"eq":"EW"}},"limit":250}; I=[]
        while b:
            d=post(b); I+=[x for x in d["features"] if "hh" in x["assets"]]; nx=[l for l in d.get("links",[]) if l["rel"]=="next"]; b=nx[0].get("body") if nx and d["features"] else None
        E=[]
        for x in I:
            g=x["geometry"]; P=g["coordinates"] if g["type"]=="Polygon" else [r for q in g["coordinates"] for r in q]; r=np.array(max(P,key=len)); u,v=T.transform(r[:,0],r[:,1]); E.append((x["id"],(pd.Timestamp(x["properties"]["datetime"][:19])-D0).total_seconds()/86400,np.c_[u,v]/1e3))
        E.sort(key=lambda e:e[1]); o=[]
        def cov(P,x,y): q=np.zeros((64,64),np.uint8); cv2.fillPoly(q,[np.round(np.c_[(P[:,0]-x+H)/H*32,(y+H-P[:,1])/H*32]).astype(np.int32)],1); c=q[8:56,8:56].mean(); return c
        for a in range(len(E)):
            e=(h.day-E[a][1]).abs(); fx=FX.get(s); k_=np.abs(fx[0]-E[a][1]).argmin() if fx is not None else 0
            if e.min()>5 or fx is None or abs(fx[0][k_]-E[a][1])>1: continue
            w=h.loc[e.idxmin()].copy(); w["x"],w["y"]=fx[1][k_],fx[2][k_]; c0=cov(E[a][2],w.x,w.y)
            if c0<.8: continue
            z=[(cov(E[b][2],w.x,w.y),b) for b in range(a+1,len(E)) if .9<=E[b][1]-E[a][1]<=4]; z=[q for q in z if q[0]>=.8]
            if not z: continue
            b=min(z,key=lambda q:abs(E[q[1]][1]-E[a][1]-2))[1]; o.append(dict(seg=str(s),family=str(w.family),day=int(w.day),x=w.x,y=w.y,depth=w.depth,ice=w.ice,length=w.length,dc=int(w.dc),t0=E[a][1],t1=E[b][1],i0=E[a][0],i1=E[b][0]))
        return o
    with ThreadPoolExecutor(8) as ex: A=pd.DataFrame([q for o in ex.map(one,jobs) for q in o]).sort_values(["seg","t0"])
    A["yr"]=(D0+pd.to_timedelta(A.day,"D")).dt.year; keep=[]
    for _,h in A.groupby(["seg","yr","dc"]):
        last=-99; c=[]
        for r in h.itertuples():
            if r.t0-last>=5: c.append(r.Index); last=r.t0
        keep+=c if len(c)<=8 else [c[i] for i in np.linspace(0,len(c)-1,8).astype(int)]
    A=A.loc[keep].reset_index(drop=True); A.to_parquet(OUT+"pairs.parquet"); print("candidates chosen",len(A),"giants",A.seg.nunique(),"families",A.family.nunique(),"by depth",A.groupby("dc").size().to_dict(),"by year",A.groupby("yr").size().to_dict()); print("SELDONE")
def chip(iid,x,y):
    p=urllib.parse.urlencode(dict(collection="sentinel-1-grd",item=iid,assets="hh",coord_crs="EPSG:3031",dst_crs="EPSG:3031",resampling="average")); b=f"{(x-H)*1e3:.0f},{(y-H)*1e3:.0f},{(x+H)*1e3:.0f},{(y+H)*1e3:.0f}"
    for k in range(5):
        try: a=np.load(io.BytesIO(urllib.request.urlopen(f"{API}data/v1/item/bbox/{b}/{NP}x{NP}.npy?{p}",timeout=180).read())); return np.where(a[-1]>0,a[0],0).astype(np.float32)
        except Exception as e: err=e; time.sleep(2*2**k)
    return None
LG=None
def land():
    """1 on land and shelf, 2 km grid, widened 4 km"""
    m=np.zeros((4000,4000),np.uint8)
    for f in ("ne_50m_land","ne_50m_antarctic_ice_shelves_polys"):
        for q in json.load(open(R+f"raw/naturalearth/{f}.geojson",encoding="utf-8"))["features"]:
            g=q["geometry"]
            for p in (g["coordinates"] if g["type"]=="MultiPolygon" else [g["coordinates"]]):
                r=np.array(p[0])[:,:2]
                if r[:,1].min()>-60: continue
                r=r[r[:,1]>-89.9]; u,v=T.transform(r[:,0],np.minimum(r[:,1],-30)); cv2.fillPoly(m,[np.round(np.c_[np.array(u)/2e3+2000,2000-np.array(v)/2e3]).astype(np.int32)],1)
    return cv2.dilate(m,np.ones((5,5),np.uint8))
def norm(a):
    ok=a>0; g=np.zeros_like(a); g[ok]=np.log2(a[ok]); md=np.median(g[ok]) if ok.any() else 0; return np.where(ok,g-md,0).astype(np.float32),ok
def flat(d,ok):
    s=cv2.resize(d,(256,256),interpolation=cv2.INTER_AREA); s=cv2.blur(cv2.medianBlur(s,5),(9,9)); return np.where(ok,d-cv2.resize(s,(NP,NP)),0).astype(np.float32)
def rot(t,a,b=0): h,w=t.shape; return cv2.warpAffine(t,cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),a,1),(w,h),flags=cv2.INTER_LINEAR,borderValue=b) if a else t
def berg(d,ok,L,lg):
    """the giant: brightest compact piece of about the known length within 40 km of our position, 200 m pixels"""
    s=cv2.GaussianBlur(cv2.resize(d,(NP//2,NP//2),interpolation=cv2.INTER_AREA),(0,0),2); best=None
    for th in (1.4,1.1,.9,.7,.5):
        m=((s>th)&(lg==0)).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); n,Lb,S,C=cv2.connectedComponentsWithStats(m,connectivity=4)
        for i in range(1,n):
            A=S[i,4]*.04
            if not 40<=A<=6000 or np.hypot(*(C[i]-NP/4))*.2>40: continue
            x,y,w,h=S[i,:4]
            if x<2 or y<2 or x+w>NP//2-2 or y+h>NP//2-2: continue
            q=max(cv2.findContours((Lb==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea); hu=cv2.contourArea(cv2.convexHull(q)); so=cv2.contourArea(q)/max(hu,1); ln=max(cv2.minAreaRect(q)[1])*.2
            if so<.8 or not .5<=ln/L<=1.8: continue
            f=cv2.drawContours(np.zeros((NP//2,NP//2),np.uint8),[q],-1,1,-1); con=float(s[f>0].mean()-np.median(s[(cv2.dilate(f,np.ones((31,31),np.uint8))>0)&(f==0)])); sc=so-abs(np.log(ln/L))*.7+min(con,2)*.3-np.hypot(*(C[i]-NP/4))*.2/100
            if con>=.5 and (best is None or sc>best[0]): best=(sc,x,y,w,h,f,ln,con,so,A)
    return best
ANG=(0,-4,4,-8,8,-14,14,-20,20)
def follow(s0,s1,m,cx,cy,r):
    """match the giant with a 1 km rim, 200 m pixels, back to 0.2 px"""
    ys,xs=np.nonzero(m); h=int(max(np.ptp(xs),np.ptp(ys))//2+8); n=s0.shape[0]; pad=h+r+2; a,b=cv2.copyMakeBorder(s0,pad,pad,pad,pad,cv2.BORDER_CONSTANT),cv2.copyMakeBorder(s1,pad,pad,pad,pad,cv2.BORDER_CONSTANT); M=cv2.copyMakeBorder(cv2.dilate(m,np.ones((11,11),np.uint8)),pad,pad,pad,pad,cv2.BORDER_CONSTANT)
    x,y=cx+pad,cy+pad; t=a[y-h:y+h+1,x-h:x+h+1]; k=M[y-h:y+h+1,x-h:x+h+1].astype(np.float32); w=b[y-h-r:y+h+r+1,x-h-r:x+h+r+1]; best=(-1,)
    for an in ANG:
        c=cv2.matchTemplate(w,rot(t,an),cv2.TM_CCOEFF_NORMED,mask=(rot(k,an)>.5).astype(np.float32)); c[~np.isfinite(c)|(c>1.001)]=-1; _,v,_,p=cv2.minMaxLoc(c)
        if v>best[0]: best=(v,p[0]-r,p[1]-r,an,c)
    if best[0]<0: return -1.,0,0,0
    v,dx,dy,an,c=best; i,j=dy+r,dx+r
    if 0<i<c.shape[0]-1 and 0<j<c.shape[1]-1:
        f=lambda l,m_,u:(l-u)/(2*(l-2*m_+u)) if (l-2*m_+u)<0 else 0; dx,dy=dx+f(c[i,j-1],c[i,j],c[i,j+1]),dy+f(c[i-1,j],c[i,j],c[i+1,j])
    return v,dx,dy,an
def ice(f0,f1,x,y,r):
    h=15
    if min(x,y)-h-r<0 or max(x,y)+h+r>=NP: return None
    t=f0[y-h:y+h+1,x-h:x+h+1]
    if (t==0).any() or t.std()<.15: return None
    w=f1[y-h-r:y+h+r+1,x-h-r:x+h+r+1]
    if (w==0).mean()>.05: return None
    c=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED); _,v,_,p=cv2.minMaxLoc(c)
    if v<.5: return None
    s=c.copy(); cv2.circle(s,p,6,-1,-1)
    if v-s.max()<.05: return None
    X,Y=x-r+p[0],y-r+p[1]
    if min(X,Y)-h-r<0 or max(X,Y)+h+r>=NP: return None
    b=f1[Y-h:Y+h+1,X-h:X+h+1]; c=cv2.matchTemplate(f0[Y-h-r:Y+h+r+1,X-h-r:X+h+r+1],b,cv2.TM_CCOEFF_NORMED); q=cv2.minMaxLoc(c)[3]; return (p[0]-r,p[1]-r) if np.hypot(X-r+q[0]-x,Y-r+q[1]-y)<=4 else None
def pair(a):
    n,r=a; o=dict(n=n,why="ok"); fn=OUT+f"chips/{n}.npz"; A,B=chip(r.i0,r.x,r.y),chip(r.i1,r.x,r.y)
    if A is None or B is None: return dict(n=n,why="download")
    d0,k0=norm(A); d1,k1=norm(B); g=np.arange(NP//2)*.2+.1; I=np.clip(((2000-(r.y+H-g)/2)).astype(int),0,3999); J=np.clip(((r.x-H+g)/2+2000).astype(int),0,3999); lg=LG[np.ix_(I,J)]; L=r.length if r.length>5 else 25.
    b=berg(d0,k0,L,lg)
    if b is None: return dict(n=n,why="giant not found")
    _,x,y,w,h,m,ln,con,so,ar=b; cx,cy=x+w//2,y+h//2; dt=r.t1-r.t0; s0,s1=[cv2.GaussianBlur(cv2.resize(q,(NP//2,NP//2),interpolation=cv2.INTER_AREA),(0,0),1) for q in (d0,d1)]; R_=int((12*dt+4)/.2); v,dx,dy,an=follow(s0,s1,m,cx,cy,R_)
    if v<.6: return dict(n=n,why="giant not matched",v=v)
    M=cv2.getRotationMatrix2D((float(cx),float(cy)),an,1); M[:,2]+=(dx,dy); m1=(cv2.warpAffine(m,M,m.shape[::-1])>0).astype(np.uint8)
    if m1.sum()<.98*m.sum(): return dict(n=n,why="leaves chip")
    vb,bx,by,_=follow(s1,s0,m1,int(round(cx+dx)),int(round(cy+dy)),R_); ex,ey=bx+round(cx+dx)-cx,by+round(cy+dy)-cy
    if np.hypot(ex,ey)>4: return dict(n=n,why="back match",v=v)
    np.savez_compressed(fn,a=cv2.resize(d0,(512,512),interpolation=cv2.INTER_AREA).astype(np.float16),b=cv2.resize(d1,(512,512),interpolation=cv2.INTER_AREA).astype(np.float16),c0=(cx/2,cy/2),c1=((cx+dx)/2,(cy+dy)/2),ln=ln)
    far=cv2.distanceTransform(((m==0)&(m1==0)).astype(np.uint8),cv2.DIST_L2,5)*.2; f0,f1=flat(d0,k0),flat(d1,k1); rr=int(min((15*dt+3)/.1,420)); V=[]
    for px in range(60,NP-60,60):
        for py in range(60,NP-60,60):
            e=far[py//2,px//2]
            if e<5 or e>90 or lg[py//2,px//2] or (e>20 and (px//60+py//60)%2) or (e>45 and (px//60)%2): continue
            q=ice(f0,f1,px,py,rr)
            if q: V.append((e,*q))
    V=np.array(V,float).reshape(-1,3); np.save(OUT+f"patches/{n}.npy",V); o.update(v=v,an=an,ln=ln,con=con,area=ar,dt=dt,bx=dx*.2/dt,by=-dy*.2/dt,px=r.x-H+cx*.2,py=r.y+H-cy*.2)
    for nm,lo,hi in (("a",5,20),("b",20,45),("c",45,90)):
        z=V[(V[:,0]>=lo)&(V[:,0]<hi),1:]; o["n"+nm]=len(z)
        if len(z)>=5: q=np.median(z,0); o["cx"+nm],o["cy"+nm]=q[0]*.1/dt,-q[1]*.1/dt; o["sp"+nm]=float(np.median(np.hypot(*(z-q).T)))*.1/dt
    return o
if __name__=="__main__":
    if sys.argv[1]=="select": select()
    else:
        LG=land(); P=pd.read_parquet(OUT+"pairs.parquet"); fo=OUT+"result.parquet"; old=pd.read_parquet(fo) if os.path.exists(fo) else pd.DataFrame(dict(n=[])); todo=[n for n in np.random.default_rng(3).permutation(len(P)) if n not in set(old.n)][:int(sys.argv[2]) if len(sys.argv)>2 else None]; t0=time.time(); res=[]
        with ThreadPoolExecutor(8) as ex:
            for k,o in enumerate(ex.map(pair,[(int(n),P.iloc[n]) for n in todo])):
                res.append(o)
                if k%40==39: pd.concat([old,pd.DataFrame(res)]).to_parquet(fo); print(k+1,"s",round(time.time()-t0),pd.DataFrame(res).why.value_counts().to_dict(),flush=True)
        z=pd.concat([old,pd.DataFrame(res)]); z.to_parquet(fo); print("s",round(time.time()-t0),z.why.value_counts().to_dict()); print(z[z.why=="ok"].describe().round(2).T.to_string() if len(z)<60 else ""); print("RUNDONE")
