"""Giant A68b against nearby pack ice in the same radar images (pilot box) and against the ring product. Exploratory."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from s1_track import *
from pyproj import Transformer
a=np.load(IMG+"a68b_radar.npy"); D0=pd.Timestamp("1976-01-01"); T_=np.array([(when(f)-D0).total_seconds()/86400 for f in F]); im=[int(np.argmin(abs(T_-t))) for t in a[:,0]]; C={}
def L_(k):
    if k not in C:
        if len(C)>6: C.pop(next(iter(C)))
        C[k]=load(F[k])[0]
    return C[k]
def patch(q):
    d0,d1,x,y,r=q; t=cut(d0,x,y,15)
    if t is None or (t==0).any() or LM[int(y),int(x)] or t.std()<.15: return None
    u=find(t,None,d1,x,y,r,(0,))
    if not u or u[0]<=.45 or u[0]-u[4]<=.03: return None
    b=cut(d1,u[1],u[2],15); w=find(b,None,d0,x,y,r,(0,)) if b is not None and not (b==0).any() else None
    return (u[1]-round(x),u[2]-round(y)) if w and np.hypot(w[1]-x,w[2]-y)<=5 else None
rows=[]; ex=ThreadPoolExecutor(10)
for i in range(len(a)-1):
    j=next((j for j in range(i+1,len(a)) if a[j,0]-a[i,0]>=.9),None)
    if j is None or a[j,0]-a[i,0]>4: continue
    dt=a[j,0]-a[i,0]; px,py=(a[i,1]-X0)/PX,(Y1-a[i,2])/PX; d0,d1=L_(im[i]),L_(im[j]); r=int(min(120*dt+20,420)); q=[(d0,d1,px+R_*np.cos(t),py+R_*np.sin(t),r) for R_ in (120,180,240) for t in np.arange(0,2*np.pi,np.pi/8)]; I=np.array([v for v in ex.map(patch,q) if v],float).reshape(-1,2)
    if len(I)<5: continue
    m=np.median(I,0); rows.append((a[i,0],dt,(a[j,1]-a[i,1])/dt,(a[j,2]-a[i,2])/dt,m[0]*PX/dt,-m[1]*PX/dt,len(I),np.median(np.hypot(*(I-m).T))*PX/dt,(a[i,1]+a[j,1])/2,(a[i,2]+a[j,2])/2))
q=pd.DataFrame(rows,columns="d dt bx by cx cy n sp x y".split()); print("links",len(q),"patches",q.n.median(),"ice spread km/day",q.sp.median().round(2))
def slope(q): b=np.r_[q.bx,q.by]; c=np.r_[q.cx,q.cy]; n=len(q); X=np.c_[c,np.r_[np.ones(n),np.zeros(n)],np.r_[np.zeros(n),np.ones(n)]]; return np.linalg.lstsq(X,b,rcond=None)[0][0]
rg=np.random.default_rng(1)
def show(n,q):
    w=(q.d//7).values; u=np.unique(w); s=[slope(pd.concat([q[w==k] for k in rg.choice(u,len(u))])) for _ in range(1000)]; print(f"{n:28s} slope {slope(q):.2f} [{np.percentile(s,2.5):.2f}, {np.percentile(s,97.5):.2f}] (weeks resampled) r {np.corrcoef(np.r_[q.bx,q.by],np.r_[q.cx,q.cy])[0,1]:.2f} links {len(q)} | median km/day berg {np.median(np.hypot(q.bx,q.by)):.2f} ice {np.median(np.hypot(q.cx,q.cy)):.2f}")
show("A68b, ice 12-24 km away",q); f=q[np.hypot(q.bx,q.by)>.5]; show("  days A68b moves > 0.5",f) if len(f)>5 else print("few moving links",len(f))
I=np.load(R+"raw/icemotion_ring.npy",mmap_mode="r"); G=np.load(R+"raw/icemotion.npz"); gx,gy=G["x"],G["y"]; T=Transformer.from_crs("EPSG:3031","+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); X,Y=T.transform(q.x.values*1e3,q.y.values*1e3); o=[]
for d,dt,x,y in zip(q.d-(pd.Timestamp("1991-01-01")-D0).days,q.dt,X,Y): k=np.arange(int(d),int(d+dt)+1); o.append(np.nanmean(I[k,int(round((gy[0]-y)/75)),int(round((x-gx[0])/75))].astype(float),0))
z=q.copy(); z[["cx","cy"]]=np.array(o); z=z[z.cx.notna()]; show("A68b, ring 100-250 km",z)
print(q[["d","dt","bx","by","cx","cy","n"]].iloc[::4].round(2).to_string())
