"""How many days of known ice motion does a better forecast need? Rule in stopgo/PREREG.md."""
import re,os
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
rng=np.random.default_rng(0); S_=R+"out/forces/stopgo/"; t_=np.radians(10); ROT=np.array([[np.cos(t_),-np.sin(t_)],[np.sin(t_),np.cos(t_)]])
hs=lambda p,turn=False:bat("hs",p@ROT.T if turn else p); cls=lambda h:np.where(h<1000,0,np.where(h<=2000,1,2))
def load(w,H):
    p=R+f"out/forces/blind_test/detail_x_G_G_m_final_d{H}.npz" if w=="G" else S_+f"detail_x_{w}_{w}_m_v14"+("_d90" if H==90 else "")+".npz"
    z=np.load(p,allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]; n=len(j)
    h0=hs(T.P[j]); s=np.ones(len(j),bool); c=z["cl"][i].astype(float); y=E[j]
    fam=np.array([re.match(r"[a-z]+\d+",str(q).lower())[0] for q in np.asarray(f.seg)[j]])
    return dict(L=f["length"].values.astype(float)[j],x0=T.P[j],xp=T.P[j]-p30[j],day=d[j],c=c,y=y,fam=fam,n=n,o={t:cls(hs(y,t)) for t in (False,True)},m={t:cls(hs(c.reshape(-1,2),t)).reshape(c.shape[:2]) for t in (False,True)})
def score(c,y,w):                                        # weighted energy score and miss of the weighted median
    e=np.zeros(len(c)); ms=np.zeros(len(c))
    for a in range(len(c)):
        q=w[a]/w[a].sum(); D=np.hypot(*(c[a][:,None]-c[a][None]).transpose(2,0,1)); e[a]=q@np.hypot(*(c[a]-y[a]).T)-.5*q@D@q
        md=[]
        for x in (0,1): o=np.argsort(c[a][:,x]); md.append(c[a][o,x][np.searchsorted(np.cumsum(q[o]),.5).clip(0,len(o)-1)])
        ms[a]=np.hypot(*(np.array(md)-y[a]))
    return e,ms

def boot(D,fam,base,n=2000):
    U,F=np.unique(fam,return_inverse=True); s=np.bincount(F,D); b=np.bincount(F,base); J=rng.integers(0,len(U),(n,len(U))); return 100*np.percentile(s[J].sum(1)/b[J].sum(1),[2.5,97.5])
sys.path.insert(0,R+"scripts")
from seaice import Ice
from pyproj import Transformer
z=np.load(R+"raw/icemotion.npz"); gx,gy,gdv=z["x"],z["y"],z["day"]; D0,nT=int(gdv[0]),len(gdv); assert (np.diff(gdv)==1).all(); RI=np.load(R+"raw/icemotion_ring.npy",mmap_mode="r"); ic=Ice(R+"raw"); TL=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True)
dt=pd.Timestamp("1976-01-01")+pd.to_timedelta(gdv,"D"); GM_,GY=dt.month.values-1,dt.year.values; WY={"G":(2020,2026),"A":(2014,2017),"B":(2010,2013),"C":(1992,1999)}; YR=(0,-3,-2,-1,1,2,3)
def clim(w):
    y0,y1=WY[w]; s=np.zeros((12,)+RI.shape[1:],"f8"); n=np.zeros((12,)+RI.shape[1:3])
    for m in range(12):
        for i in np.array_split(np.flatnonzero((GM_==m)&((GY<y0)|(GY>y1))),12): v=RI[i].astype("f4"); ok=np.isfinite(v[...,0]); s[m]+=np.where(ok[...,None],v,0).sum(0); n[m]+=ok.sum(0)
    s/=np.maximum(n,1)[...,None]; s[n<100]=np.nan; return s
def leftover(CL,xy,day):
    X_,Y_=TL.transform(xy[:,0]*1000,xy[:,1]*1000); i,j=np.clip(np.round((gy[0]-Y_)/75).astype(int),0,143),np.clip(np.round((X_-gx[0])/75).astype(int),0,143); t=np.asarray(day).astype(int)-D0; ok=(t>=0)&(t<nT); t=np.clip(t,0,nT-1); r=np.asarray(RI[t,i,j]).astype(float)-CL[GM_[t],i,j]; r[~ok]=np.nan; return r

import glob,re,netCDF4
NC=R+"raw/icemotion_nrt_all.npz"; F_=sorted(glob.glob(R+"raw/icemotion_nrt/*.nc"))
if not os.path.exists(NC):
    DY=[];VN=[];bad=0
    for q in F_:
        try:
            with netCDF4.Dataset(q) as w: xn,yn=np.asarray(w["xc"][:]),np.asarray(w["yc"][:]); VN.append((np.stack([np.ma.filled(w[k][0].astype("f4"),np.nan) for k in ("dX","dY")],-1)/2).astype("f2")); DY.append((pd.Timestamp(re.search(r"-(\d{8})1200\.nc",q)[1])-pd.Timestamp("1976-01-01")).days)
        except Exception as e: bad+=1; print("bad",q[-40:],e)
    np.savez_compressed(NC,x=xn,y=yn,day=np.array(DY),v=np.array(VN)); print("files",len(F_),"bad",bad)
zn=np.load(NC); VN=zn["v"]; IXN={int(k):i for i,k in enumerate(zn["day"])}; XN,YN=[u.ravel() for u in np.meshgrid(zn["x"],zn["y"])]; VN=VN.reshape(len(VN),-1,2); print("days of new ice",len(IXN),dates(np.array([min(IXN),max(IXN)])))
CLW={w:clim(w) for w in "GABC"}; CL=CLW["G"]          # monthly means of OSI-455 outside 2020-2026
def left2(p,day):
    X_,Y_=TL.transform(p[:,0]*1000,p[:,1]*1000); i,j=np.clip(np.round((gy[0]-Y_)/75).astype(int),0,143),np.clip(np.round((X_-gx[0])/75).astype(int),0,143); m=dates(np.asarray(day)).month.values-1; o=np.full((len(p),2),np.nan)
    for a in range(len(p)):
        t=IXN.get(int(day[a]))
        if t is None: continue
        r=np.hypot(XN-p[a,0],YN-p[a,1]); u=VN[t][(r>100)&(r<=250)].astype(float); u=u[np.isfinite(u[:,0])]
        if len(u)>=3: o[a]=u.mean(0)
    return o-CL[m,i,j]
def ci(D,fam,n=2000):
    U,F=np.unique(fam,return_inverse=True); s=np.bincount(F,D); c=np.bincount(F); J=rng.integers(0,len(U),(n,len(U))); return np.percentile(s[J].sum(1)/c[J].sum(1),[2.5,97.5])

LEAD=(5,10,20,30,60,90); KY=(0,-1,-2); OUT={}
for w in "GABC":
    for H in (30,90):
        x=load(w,H); x0=x["x0"].astype(float); L=np.median(x["c"],1)-x0; cum={k:np.zeros((len(x0),2)) for k in KY}; S={}
        for s in range(H):
            p=x0+L*(s+.5)/H; C=np.asarray(ic.at(p[:,0],p[:,1],x["day"]+s),float)>=.86
            for k in KY:
                if C.any():
                    t=x["day"][C]+s+1+round(365.25*k); a=left2(p[C],t) if w=="G" else leftover(CLW[w],p[C],t); cum[k][C]+=np.nan_to_num(a)
                if s+1 in LEAD: S[k,s+1]=cum[k].copy()
        h=hs(x0); lat=Transformer.from_crs(3031,4326,always_xy=True).transform(x0[:,0]*1000,x0[:,1]*1000)[1]; lon=np.degrees(np.arctan2(*x0.T)); one=np.ones(x["c"].shape[:2]); r=dict(fam=x["fam"],e0=score(x["c"],x["y"],one),g={"all":np.ones(len(h),bool),"Weddell slope":(h>=1000)&(h<2000)&(lon>-68)&(lon<0)&(lat<-60),"deep south of 60S":(h>=2000)&(lat<-60),"north of 60S":lat>=-60})
        for q,v in S.items(): r[q]=score(x["c"]+.5*v[:,None],x["y"],one)
        OUT[w,H]=r; print(w,H,"n",len(h),flush=True)
for H in (30,90):
    for nm,ws in (("2020-26","G"),("1992-2017","ABC")):
        for g in ("all","Weddell slope","deep south of 60S","north of 60S"):
            J=lambda q,i:np.concatenate([OUT[w,H][q][i][OUT[w,H]["g"][g]] for w in ws]); F=np.concatenate([OUT[w,H]["fam"][OUT[w,H]["g"][g]] for w in ws]); e0,m0=J("e0",0),J("e0",1); print(f"\n{H} d | {nm} | {g}: n {len(e0)} fam {len(np.unique(F))} energy {e0.mean():.1f} median miss {np.median(m0):.0f} mean {m0.mean():.0f}")
            for N in [n for n in LEAD if n<=H]:
                s=f"   ice known {N:2d} d:"
                for k in KY: D=J((k,N),0)-e0; l,h=ci(D,F); s+=f" {'REAL' if k==0 else f'{k} y'} {100*D.mean()/e0.mean():+5.1f}% [{100*l/e0.mean():+.1f}, {100*h/e0.mean():+.1f}]"+(f" miss {np.median(J((k,N),1)):.0f}/{J((k,N),1).mean():.0f} |" if k==0 else "")
                print(s)
