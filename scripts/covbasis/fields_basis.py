
import os, sys, json, glob, time
os.environ["JAX_ENABLE_X64"]="1"
import numpy as np, pandas as pd, jax, jax.numpy as jnp
from scipy.ndimage import gaussian_filter, distance_transform_edt
from SFI import TrajectoryCollection, UnderdampedLangevinInference
from SFI.trajectory import function_extra
from SFI.statefunc.nodes.leaf import SimpleLeaf
from SFI.statefunc.basis import Basis
from SFI.bases import V, time_fourier, ones_basis
R="C:/Users/miche/iceberg-drift/"
t0=time.time()
def say(*a): print(f"[{time.time()-t0:.0f}s]",*a,flush=True)

# ---------- 1. grid -> smooth callable (cubic B-spline, C2 in x, y and t)
def w4(u): return jnp.stack([(1-u)**3, 3*u**3-6*u**2+4, -3*u**3+3*u**2+3*u+1, u**3])/6
def spline(G, x0, dx, t0=None, dt=None):
    """G: (ny,nx[,2]) or (nt,ny,nx[,2]); rows = y, columns = x"""
    G=jnp.asarray(G,jnp.float32); st=t0 is not None
    def f(x,t=None):
        q=[(t-t0)/dt] if st else []
        q+= [(x[1]-x0)/dx,(x[0]-x0)/dx]
        idx,ws=[],[]
        for k,c in enumerate(q):
            n=G.shape[k]; i=jnp.floor(jax.lax.stop_gradient(c)).astype(int); ws.append(w4(c-i)); idx.append(jnp.clip(i+jnp.arange(-1,3),0,n-1))
        B=G[jnp.ix_(*idx)]
        for w in ws: B=jnp.tensordot(w,B,axes=(0,0))
        return B
    return f

# ---------- 2. the only new symbol
def field(name, rank=0, dim=2, timed=False):
    def f(x,*,extras): return jnp.asarray(extras[name](x,extras["time"]) if timed else extras[name](x))[...,None]
    return Basis(SimpleLeaf(func=f,dim=dim,rank=rank,n_features=1,labels=(name,),extras_keys=(name,)+(("time",) if timed else ())))

def coast_field():
    from pyproj import Transformer
    from shapely.geometry import shape
    from scipy.spatial import cKDTree
    tr=Transformer.from_crs(4326,3031,always_xy=True); P=[]
    for ft in json.load(open(R+"out/coast.geojson"))["features"]:
        g=shape(ft["geometry"])
        for p in getattr(g,"geoms",[g]):
            lo,la=np.asarray(p.exterior.coords).T[:2]
            if la.max()<-55: P.append(np.c_[tr.transform(lo,la)]/1000)
    P=np.concatenate(P); ax=np.arange(-5000,5001,25.); XX,YY=np.meshgrid(ax,ax)
    return ax, cKDTree(P).query(np.c_[XX.ravel(),YY.ravel()])[0].reshape(XX.shape)

def regrid(U,V,lat,lon,ax,turn=0.):
    """east/north fields (n, lat, lon) -> x/y vectors (n, y, x, 2) on the EPSG:3031 grid ax (km); turn: read the field this many degrees of longitude away (control)"""
    from scipy.ndimage import map_coordinates
    from pyproj import Transformer
    if lat[0]>lat[-1]: lat,U,V=lat[::-1],U[:,::-1],V[:,::-1]
    XX,YY=np.meshgrid(ax,ax); lo,la=Transformer.from_crs(3031,4326,always_xy=True).transform(XX*1000,YY*1000); r=np.radians(lo)
    q=[np.interp(la,lat,np.arange(len(lat))),1+((lo+turn-lon[0])%360)/(lon[1]-lon[0])]; g=lambda A: np.stack([map_coordinates(np.pad(a,((0,0),(1,2)),mode="wrap"),q,order=1) for a in A])
    u,v=g(U),g(V); return np.stack([u*np.cos(r)+v*np.sin(r),-u*np.sin(r)+v*np.cos(r)],-1).astype(np.float32)

def current_field(train_end, turn=0.):
    """GLORYS 0-250 m mean current of each calendar month, 1993 to train_end, km/day; land takes the nearest sea value"""
    fs=[f for f in sorted(glob.glob(R+"raw/currents_early/currents/glorys_*.npz")+glob.glob(R+"raw/currents/glorys_*.npz"),key=lambda f: f[-8:-4]) if int(f[-8:-4])<=train_end]; zs=[np.load(f) for f in fs]
    assert [int(f[-8:-4]) for f in fs]==list(range(1993,train_end+1)),fs
    U,V=[np.nanmean(np.stack([z[k] for z in zs]),0) for k in "uv"]; ii=distance_transform_edt(np.isnan(U[0]),return_distances=False,return_indices=True); U,V=U[:,ii[0],ii[1]]*86.4,V[:,ii[0],ii[1]]*86.4
    G=regrid(U,V,zs[0]["lat"],zs[0]["lon"],np.arange(-5000,5001,25.),turn); G=G[np.arange(-3,17)%12]; f=spline(G,-5000,25,0.,1.); m=365.25/12
    return lambda x,t: f(x,3.+((t/m-.5)%12))           # 1976-01-01 is day 0, month centres at m*(k+.5)

def ice_memory(v, day, raw, typ, td, K, train_end, wrong):
    """(x, t, s) -> (motion, cover) to add to the typical ice at day t in a forecast started on day s: the anomaly of days s-12..s-3, fading at the rate seen at the icebergs in the training years"""
    d0=int(day[0]); last=(pd.Timestamp(f"{train_end}-12-31")-pd.Timestamp("1976-01-01")).days; lag=365 if wrong else 0
    typ=np.concatenate([typ[0],typ[1][...,None]],-1); raw=np.concatenate([raw[0],raw[1][...,None]],-1)
    def A(s):                                                                   # anomaly known at the start of day s
        b=v[s-12-d0:s-2-d0].astype(np.float32); g=np.concatenate([np.nansum(b,0),np.isfinite(b[...,:1]).sum(0)],-1)[::-1]/10
        q=(s-7.5-td)/K; i=int(q); return gaussian_filter(g,(.7,.7,0))-(typ[i]*(1-(q-i))+typ[i+1]*(q-i))
    p=data(1992,train_end)[3]; p=p[p.day%10==0]; ij=[np.round((p[a].values+5362.5)/75).astype(int) for a in "yx"]; pd_=p.day.values; n=len(typ); num=np.zeros((9,2)); den=np.zeros((9,2))
    for s in np.unique(pd_):
        m=pd_==s; y,x=ij[0][m],ij[1][m]; a=A(int(s))[y,x]
        for l in range(9):
            q=(s+10*l+4.5-td)/K; i=int(q)
            if s+10*l+9>last or i+1>=n: break
            b=(raw[i]-typ[i])[y,x]*(1-(q-i))+(raw[i+1]-typ[i+1])[y,x]*(q-i); num[l]+=[(a[:,:2]*b[:,:2]).sum(),(a[:,2]*b[:,2]).sum()]; den[l]+=[(a[:,:2]**2).sum(),(a[:,2]**2).sum()]
    S=np.clip(num/den,0,1); say("ice memory, slope per 10 days: motion",S[:,0].round(2),"cover",S[:,1].round(2))
    s0=last-10; G=np.stack([A(s-lag) for s in range(s0,min(last+5*366,int(day[-1])-5))]); f=spline(G,-5362.5,75,s0,1.); S=jnp.asarray(S); L=jnp.arange(9)*10+4.5
    return lambda x,t,s: f(x,s)*jnp.stack([jnp.interp(t-s,L,S[:,k]) for k in (0,0,1)])

def load_fields(ice="real", train_end=2014, want="", turn=0.):
    """ice: real | typical (mean of the training years for the calendar day) | wrongN (N years later, N may be negative)"""
    z=np.load(R+"raw/bathy/depth_3031_10km.npz"); h=z["h"].astype(float); say("bathy",{k:z[k].shape for k in z.files})
    h=np.clip(np.nan_to_num(h),0,None); h=gaussian_filter(h,2.5)/1000          # 25 km smoothing, km
    ax,cd=coast_field(); cd=gaussian_filter(cd,1)/100                           # 100 km
    m=np.load(R+"raw/icemotion.npz"); day=m["day"]; say("ice",m["v"].shape)
    v=m["v"]; K=10; n=len(day)//K; out=np.zeros((n,144,144,2),np.float32); cov=np.zeros((n,144,144),np.float32)
    for k in range(n):
        b=v[k*K:(k+1)*K].astype(np.float32); ok=np.isfinite(b[...,0]); c=ok.sum(0); cov[k]=c/K
        out[k]=np.nansum(b,0)/K                                                 # mean of (motion x present): 0 where no ice
    out=out[:,::-1]; cov=cov[:,::-1]                                            # rows to increasing y
    out=gaussian_filter(out,(0,.7,.7,0)); cov=gaussian_filter(cov,(0,.7,.7))
    td=day[0]+K/2-.5; W=None
    if "w" in want:                                                             # ERA5 10 m wind, 1% of its speed in km/day, same 10-day bins as the ice
        zs=[np.load(f"{R}raw/wind/era5_{y}.npz") for y in range(1991,2021)]; wd=np.concatenate([z["day"] for z in zs]); assert (np.diff(wd)==1).all() and (np.diff(day)==1).all(); i0=int(day[0]-wd[0]); assert i0>=0 and i0+n*K<=len(wd)
        a=[np.concatenate([z[k] for z in zs])[i0:i0+n*K].reshape(n,K,*zs[0]["u"].shape[1:]).mean(1)*.864 for k in "uv"]; W=regrid(*a,zs[0]["lat"],zs[0]["lon"],-5362.5+75*np.arange(144))
    if ice in ("typical","iceyear","windyear","memory","memwrong","first10"):                             # iceyear: actual ice, typical wind; windyear: the reverse
        Y=365.25/K; last=(pd.Timestamp(f"{train_end}-12-31")-pd.Timestamp("1976-01-01")).days; N=int((last-td)//K)
        def clim(G):
            o=np.empty_like(G)
            for k in range(n):
                q=k+Y*np.arange(-60,61); q=q[(q>=0)&(q<=N-1)]; i=q.astype(int); w=(q-i).astype(np.float32).reshape((-1,)+(1,)*(G.ndim-1))
                o[k]=(G[i]*(1-w)+G[i+1]*w).mean(0)
            return o
        if ice!="iceyear": raw,(out,cov)=(out,cov),(clim(out),clim(cov))
        if ice!="windyear" and W is not None: W=clim(W)
    elif ice!="real": td-=float(ice.removeprefix("wrong"))*365.25
    if ice=="typical":                                                          # the files end in 2020: later dates read the same calendar day of a covered year
        e_=td+(n-4)*K; late=lambda f: lambda x,t: f(x,t-365.25*jnp.ceil(jnp.maximum(t-e_,0.)/365.25))
    else: late=lambda f: f
    X={} if W is None else {"wind":late(spline(W,-5362.5,75,td,K))}
    if ice.startswith("mem"): X["memory"]=ice_memory(v,day,raw,(out,cov),td,K,train_end,ice=="memwrong")
    if ice=="first10":                                                          # best case of a weather forecast: the actual ice for the first 10 days
        e=spline(np.concatenate([raw[0]-out,(raw[1]-cov)[...,None]],-1),-5362.5,75,td,K); X["memory"]=lambda x,t,s: e(x,t)*(t-s<10)
    if "c" in want: X["current"]=current_field(train_end,turn)
    return {**X,"depth":spline(h,-5000,10),"coast":spline(cd,-5000,25),
            "ice_drift":late(spline(out,-5362.5,75,td,K)),"ice_cover":late(spline(cov,-5362.5,75,td,K))}

def held(d):                                      # as stopgo/clean_freeze.py: moved under 0.2 km since yesterday although the track covers over 20 km from day-5 to day+5
    X=d[["x","y"]].values; I=pd.MultiIndex.from_arrays([d.seg,d.day]); at=lambda q: np.where((j:=I.get_indexer(pd.MultiIndex.from_arrays([d.seg,d.day+q])))[:,None]>=0,X[j],np.nan)
    return (np.hypot(*(X-at(-1)).T)<.2)&(np.hypot(*(at(5)-at(-5)).T)>20)
def suspect(d):                                   # positions flagged by scripts/track_errors.py
    w=pd.read_csv(R+"out/forces/track_errors.csv"); w=w[w.err.notna()]
    return pd.MultiIndex.from_arrays([d.seg,d.day.astype(int)]).isin(pd.MultiIndex.from_arrays([w.seg,w.day.astype(int)]))
def data(y0=1992,y1=2013,src="out/forces/fixes.parquet",fresh=False):
    d=pd.read_parquet(R+src); d=d[~d.grounded]
    if fresh: d=d.drop_duplicates(["seg","day"]); h=suspect(d) if fresh=="errors" else held(d); say("suspect positions taken out" if fresh=="errors" else "held days taken out",int(h.sum()),"of",len(d)); d=d[~h]
    yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(d.day,"D")).dt.year; d=d[(yr>=y0)&(yr<=y1)].drop_duplicates(["seg","day"])
    D0=int(d.day.min()); T=int(d.day.max())-D0+1; ends=[]; lane={}
    for s,(a,b) in sorted(d.groupby("seg").day.agg(["min","max"]).apply(tuple,axis=1).items(),key=lambda r:r[1]):
        j=next((i for i,e in enumerate(ends) if e+1<a),None)
        if j is None: ends.append(0); j=len(ends)-1
        ends[j]=b; lane[s]=j
    X=np.zeros((T,len(ends),2)); M=np.zeros((T,len(ends)),bool); i,j=d.day.values-D0,d.seg.map(lane).values
    X[i,j]=d[["x","y"]].values; M[i,j]=True
    return X,M,D0+np.arange(T),d

# ---------- 3. symbols and composition
def symbols():
    h,c=field("depth"),field("coast"); a=field("ice_cover",timed=True); u=field("ice_drift",1,timed=True)
    return h,c,a,u
def build(season=0):
    h,c,a,u=symbols(); v=V(dim=2); J=jnp.array([[0.,-1.],[1.,0.]])
    rot=lambda e: Basis.einsum("ij,j->i",J,e).with_labels([f"rot({l})" for l in e.labels]) if hasattr(Basis,"with_labels") else Basis.einsum("ij,j->i",J,e)
    one=ones_basis(dim=2)
    shallow=(-2.0*h).elementwisemap(jnp.exp,label_fn=lambda s:"shallow")
    near=(-1.0*c).elementwisemap(jnp.exp,label_fn=lambda s:"near_coast")
    w=one & shallow & near & a
    if season: w=w*time_fourier(season,period=365.25) 
    gh,gc=h.d_x(),c.d_x()
    return dict(h=h,c=c,a=a,u=u,w=w,gh=gh,gc=gc,v=v,rot=rot)
