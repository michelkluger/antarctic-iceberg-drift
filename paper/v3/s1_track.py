"""Follow small icebergs through the daily Sentinel-1 mosaics. Links: masked image matching of the iceberg and a 400 m rim, forward and back. Pack ice is matched on the same image pair, 6 to 12 km away. Output raw/s1pilot/links.parquet"""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from s1_common import *
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); LM=land(); F=files(); print(len(F),"images, land share",round(float(LM.mean()),2),flush=True)
ANG=(0,-6,6,-12,12,-20,20,-30,30)
def cut(d,cx,cy,h): x,y=int(round(cx)),int(round(cy)); return d[y-h:y+h+1,x-h:x+h+1] if min(x,y)-h>=0 and max(x,y)+h<N else None
def rot(t,a): h=t.shape[0]//2; return cv2.warpAffine(t,cv2.getRotationMatrix2D((h,h),a,1),t.shape[::-1],flags=cv2.INTER_LINEAR) if a else t
def half(a): return cv2.resize(a[:a.shape[0]//2*2,:a.shape[1]//2*2],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
def corr(w,t,m):
    q=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED,mask=m) if m is not None else cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED); q[~np.isfinite(q)]=-1; q[q>1.0001]=-1; return q
def find(t,m,d,cx,cy,r,angs):
    """best place of template t (mask m, None = all) in d within r pixels: half resolution first, then full resolution around the best place"""
    h=t.shape[0]//2; x0,y0=int(round(cx)),int(round(cy)); w=cut(d,x0,y0,r+h)
    if w is None or (w==0).mean()>.25: return None
    W=half(w); best=(-1,)
    for a in angs:
        ta,ma=half(rot(t,a)),None if m is None else (half(rot(m,a))>.5).astype(np.float32); q=corr(W,ta,ma); _,v,_,p=cv2.minMaxLoc(q)
        if v>best[0]: best=(v,p[0],p[1],a,q)
    if best[0]<.35: return -1.,x0,y0,0,0.
    v,px,py,a,q=best; s=q.copy(); cv2.circle(s,(px,py),max(4,h//3),-1,-1); sec=float(s.max()); fx,fy=2*px,2*py; e=5; ax,ay=max(fx-e,0),max(fy-e,0); z=w[ay:fy+e+2*h+1,ax:fx+e+2*h+1]; q=corr(z,rot(t,a),None if m is None else (rot(m,a)>.5).astype(np.float32)); _,vf,_,p=cv2.minMaxLoc(q)
    return min(vf,1.),x0-r+ax+p[0],y0-r+ay+p[1],a,sec+(vf-v)
def contrast(d,cx,cy,m0,m1): h=m0.shape[0]//2; c=cut(d,cx,cy,h); return np.nan if c is None else float(c[m0>.5].mean()-c[(m1>.5)&(m0<=.5)].mean())
def link(j,d0,d1,dt,rate=120):
    r=int(min(rate*dt+20,420)); u=find(j["t"],j["m1"],d1,j["px"]+j["vx"]*dt,j["py"]+j["vy"]*dt,r,ANG)
    if u is None: return None
    v,x,y,a,sec=u
    if v<.6 or v-sec<.05: return False
    h=j["t"].shape[0]//2; t2=cut(d1,x,y,h); m0,m1=rot(j["m0"],a),rot(j["m1"],a)
    if t2 is None or (t2==0).any(): return False
    c0,c1=contrast(d0,j["px"],j["py"],j["m0"],j["m1"]),contrast(d1,x,y,m0,m1)
    if not c1>.6*c0: return False
    b=find(t2,m1,d0,x-(x-j["px"]),y-(y-j["py"]),r,(-a,-a-6,-a+6))
    if b is None or np.hypot(b[1]-j["px"],b[2]-j["py"])>5: return False
    I=[]                                                                  # pack ice on the same pair
    for th in np.arange(0,2*np.pi,np.pi/6):
        ix,iy=j["px"]+90*np.cos(th),j["py"]+90*np.sin(th); T_=cut(d0,ix,iy,15)
        if T_ is None or (T_==0).any() or LM[int(iy),int(ix)] or T_.std()<.15: continue
        q=find(T_,None,d1,ix+(x-j["px"])*0,iy,r,(0,))
        if q and q[0]>.45 and q[0]-q[4]>.03:
            b2=cut(d1,q[1],q[2],15); q2=find(b2,None,d0,ix,iy,r,(0,)) if b2 is not None and not (b2==0).any() else None
            if q2 and np.hypot(q2[1]-ix,q2[2]-iy)<=5: I.append((q[1]-round(ix),q[2]-round(iy)))
    I=np.array(I,float).reshape(-1,2); ice=np.median(I,0) if len(I)>=3 else (np.nan,np.nan); sp=np.median(np.hypot(*(I-ice).T)) if len(I)>=3 else np.nan
    return dict(x=x,y=y,v=v,sec=sec,a=a,t=t2,m0=m0,m1=m1,ix=ice[0],iy=ice[1],ni=len(I),isp=sp)
def seed(r,d,n):
    h=int(max(r.w,r.h)//2+12); cx,cy=int(round(r.px)),int(round(r.py)); t=cut(d,cx,cy,h)
    if t is None or (t==0).mean()>.02: return None
    g=(cv2.GaussianBlur(t,(0,0),1)>.6*r.con).astype(np.uint8); k,L=cv2.connectedComponents(g); l=np.bincount(L[g>0]).argmax() if (g>0).any() else 0
    if not l: return None
    m0=(L==l).astype(np.float32); m1=cv2.dilate(m0,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); return dict(id=n,px=cx,py=cy,vx=0.,vy=0.,t=t.copy(),m0=m0,m1=m1,area=float(m0.sum()*PX*PX))
if __name__=="__main__":
    ex=ThreadPoolExecutor(10); act=[]; out=[]; hist={}; nid=0; t0=__import__("time").time()
    for k,f in enumerate(F):
        d1,ok=load(f); t1=when(f); hist={i:h for i,h in hist.items() if (t1-h[1]).total_seconds()<4*86400}; keep=[]
        J=[(j,hist[j["im"]][0],d1,(t1-j["time"]).total_seconds()/86400) for j in act if j["im"] in hist]
        for (j,_,_,dt),u in zip(J,ex.map(lambda a:link(*a),J)):
            if u: 
                out.append(dict(id=j["id"],t0=j["time"],t1=t1,im0=j["im"],im1=k,px0=j["px"],py0=j["py"],px1=u["x"],py1=u["y"],area=j["area"],score=u["v"],second=u["sec"],rot=u["a"],ix=u["ix"],iy=u["iy"],ni=u["ni"],isp=u["isp"])); j.update(vx=(u["x"]-j["px"])/dt*.5,vy=(u["y"]-j["py"])/dt*.5,px=u["x"],py=u["y"],t=u["t"],m0=u["m0"],m1=u["m1"],time=t1,im=k)
                j["miss"]=0; j["n"]=j.get("n",0)+1
            elif u is False: j["miss"]=j.get("miss",0)+1
            if j.get("n",0) or j.get("miss",0)<2: keep.append(j)
        act=keep; q=detect(d1,ok,1.0); q=q[(q.con>=1.2)&(LM[q.py.astype(int),q.px.astype(int)]==0)] if len(q) else q; P=np.array([[j["px"],j["py"]] for j in act if j["im"]==k]).reshape(-1,2); new=0
        for r in q.itertuples():
            if len(P) and np.hypot(*(P-[r.px,r.py]).T).min()<max(10,.6*max(r.w,r.h)): continue
            s=seed(r,d1,nid)
            if s: s.update(time=t1,im=k); act.append(s); nid+=1; new+=1
        hist[k]=(d1,t1); print(str(t1)[:16],"tried",len(J),"linked",sum(1 for o in out if o["im1"]==k),"new",new,"s",round(__import__("time").time()-t0),flush=True)
        if k%5==4: pd.DataFrame(out).to_parquet(IMG+"links.parquet")
    pd.DataFrame(out).to_parquet(IMG+"links.parquet"); print("TRACKDONE",len(out),"links",len({o["id"] for o in out}),"tracks")
