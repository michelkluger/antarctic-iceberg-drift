"""Small icebergs against the ice-motion product used for the giants (ring 100 to 250 km). Rule in PREREG."""
src=open("C:/Users/miche/iceberg-drift/paper/v3/s1_pace_all.py",encoding="utf-8").read().split("A={S:one(S)")[0]; exec(src)
from scipy.interpolate import RegularGridInterpolator as RGI
from pyproj import Transformer
I=np.load(R+"raw/icemotion_ring.npy",mmap_mode="r"); G=np.load(R+"raw/icemotion.npz"); gx,gy=G["x"],G["y"]; print(I.shape,gx[[0,-1]],gy[[0,-1]])
la="+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km"; T=Transformer.from_crs("EPSG:3031",la,always_xy=True)
Q=pd.concat([one(s) for s in ("sw2018","sw2019","sw2020")]); Q=Q[(Q.net>1)&(Q.dt>=.9)].copy()
def ends(px,py): a,b=T.transform((X0_+px*PX)*1e3,(Y1_-py*PX)*1e3); return np.array(a),np.array(b)
X0_,Y1_=-1895.,1390.; ax,ay=ends(Q.px0.values,Q.py0.values); bx,by=ends(Q.px1.values,Q.py1.values); Q["bx"],Q["by"]=(bx-ax)/Q.dt.values,(by-ay)/Q.dt.values
d0=(Q.t0-pd.Timestamp("1991-01-01")).dt.total_seconds().values/86400
def ice(shift):
    o=np.full((len(Q),2),np.nan); gyy,Iy=(gy,1) if gy[1]>gy[0] else (gy[::-1],-1); gxx,Ix=(gx,1) if gx[1]>gx[0] else (gx[::-1],-1)
    for i,(d,dt,x,y) in enumerate(zip(d0+shift,Q.dt.values,(ax+bx)/2,(ay+by)/2)):
        k=np.arange(int(np.floor(d)),int(np.floor(d+dt))+1); w=np.minimum(k+1,d+dt)-np.maximum(k,d)
        if k[0]<0 or k[-1]>=len(I): continue
        v=np.array([RGI((gyy,gxx),I[j][::Iy,::Ix].astype(float),bounds_error=False)((y,x)) for j in k]); ok=np.isfinite(v).all(1)
        if w[ok].sum()>=.7*dt: o[i]=(v[ok]*w[ok,None]).sum(0)/w[ok].sum()
    return o
for n,s in (("SMALL, giants' ice data",0),("control, one year earlier",-365),("control, two years earlier",-730)):
    Q[["cx","cy"]]=ice(s); q=Q[Q.cx.notna()]; show(n,q)
    if s==0: show("  local ice, same links",q.assign(cx=q.ix*PX/q.dt,cy=-q.iy*PX/q.dt).pipe(lambda z:z[z.ni>=3])) if 0 else None; [show("  "+y,q[q.S==y]) for y in ("sw2018","sw2019","sw2020") if (q.S==y).sum()>5]; big=q.groupby("grp"); show("  without stuck groups",q[q.grp.map(big.apply(lambda h:np.median(np.hypot(h.bx,h.by))))>.5])
