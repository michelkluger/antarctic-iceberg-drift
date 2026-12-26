"""Shared by the Sentinel-1 pilot: grid, loading, iceberg detection."""
import glob,os,numpy as np,cv2,pandas as pd
R="C:/Users/miche/iceberg-drift/"; IMG=R+"raw/"+os.environ.get("S1DIR","s1pilot")+"/"; X0,Y1,N,PX=float(os.environ.get("S1X0",-2640)),float(os.environ.get("S1Y1",1700)),4096,.1      # km
def files(): return sorted(glob.glob(IMG+"2*.npy"))
def when(f): s=f.replace("\\","/").split("/")[-1][:13]; return pd.Timestamp(s[:8]+"T"+s[9:13])
def load(f):
    """local contrast: log amplitude minus the median of its surroundings (3 km), 0 where no data"""
    a=np.load(f); ok=a>0; g=np.zeros(a.shape,np.float32); g[ok]=np.log2(a[ok].astype(np.float32)); s=cv2.resize(np.where(ok,g,0),(512,512),interpolation=cv2.INTER_AREA); w=cv2.resize(ok.astype(np.float32),(512,512),interpolation=cv2.INTER_AREA); fill=np.where(w>.3,s/np.maximum(w,.01),0); med=cv2.medianBlur(fill.astype(np.float32),5); med=cv2.blur(med,(9,9)); return np.where(ok,g-cv2.resize(med,(N,N),interpolation=cv2.INTER_LINEAR),0).astype(np.float32),ok
def land():
    """1 on land and ice shelf (Natural Earth 1:50m, widened by 5 km because its coast is coarse)"""
    from pyproj import Transformer; import json
    T=Transformer.from_crs(4326,3031,always_xy=True); m=np.zeros((N,N),np.uint8)
    for f in (R+"raw/naturalearth/ne_50m_land.geojson",R+"raw/naturalearth/ne_50m_antarctic_ice_shelves_polys.geojson"):
        for q in json.load(open(f,encoding="utf-8"))["features"]:
            g=q["geometry"]; C=g["coordinates"] if g["type"]=="MultiPolygon" else [g["coordinates"]]
            for p in C:
                r=np.array(p[0])[:,:2]
                if r[:,1].min()>-60: continue
                r=r[r[:,1]>-89.9]; u,v=T.transform(r[:,0],np.minimum(r[:,1],-30)); cv2.fillPoly(m,[np.round(np.c_[(np.array(u)/1000-X0)/PX,(Y1-np.array(v)/1000)/PX]).astype(np.int32)],1)
    return cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(101,101)))
def detect(d,ok,thr=1.0,lo=100,hi=20000):
    """bright compact blobs, 1 to 200 km2: mean contrast thr (log2) above surroundings"""
    m=((cv2.GaussianBlur(d,(0,0),1)>thr)&ok).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); n,L,S,C=cv2.connectedComponentsWithStats(m,connectivity=4); out=[]
    for i in np.flatnonzero((S[:,4]>=lo)&(S[:,4]<=hi)):
        if i==0: continue
        x,y,w,h,a=S[i]; 
        if x<5 or y<5 or x+w>N-5 or y+h>N-5: continue
        b=(L[y:y+h,x:x+w]==i).astype(np.uint8); c,_=cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); q=max(c,key=cv2.contourArea); f=cv2.drawContours(np.zeros_like(b),[q],-1,1,-1); hull=cv2.contourArea(cv2.convexHull(q)); area=int(f.sum())
        if hull<=0 or area/hull<.8 or max(w,h)>5*min(w,h): continue
        out.append(dict(px=x+w/2,py=y+h/2,x=x,y=y,w=w,h=h,area=area*PX*PX,solid=area/hull,con=float(d[y:y+h,x:x+w][b>0].mean())))
    return pd.DataFrame(out)
def tokm(px,py): return X0+px*PX,Y1-py*PX
