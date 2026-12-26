"""ice_leave.py on 2020-2026, years that played no part in finding the effect. Rule in stopgo/PREREG.md."""
import re,os
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
rng=np.random.default_rng(0); S_=R+"out/forces/stopgo/"; t_=np.radians(10); ROT=np.array([[np.cos(t_),-np.sin(t_)],[np.sin(t_),np.cos(t_)]])
hs=lambda p,turn=False:bat("hs",p@ROT.T if turn else p); cls=lambda h:np.where(h<1000,0,np.where(h<=2000,1,2))
def load(w,H):
    p=R+f"out/forces/blind_test/detail_x_G_G_m_final_d{H}.npz" if w=="G" else S_+f"detail_x_{w}_{w}_m_v14"+("_d90" if H==90 else "")+".npz"
    z=np.load(p,allow_pickle=True); i,j=match(z); E=T.at(T.id,d+H); k=np.isfinite(E[j]).all(1)&np.isfinite(p30[j]).all(1); k[k]=np.hypot(*(E[j[k]]-z["xe"][i[k]]).T)<=1; k&=mv[j]; i,j=i[k],j[k]; n=len(j)
    h0=hs(T.P[j]); s=(h0>=1000)&(h0<=2000); i,j=i[s],j[s]; c=z["cl"][i].astype(float); y=E[j]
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
CL=clim("G")          # monthly means of OSI-455 outside 2020-2026
def left2(p,day):
    X_,Y_=TL.transform(p[:,0]*1000,p[:,1]*1000); i,j=np.clip(np.round((gy[0]-Y_)/75).astype(int),0,143),np.clip(np.round((X_-gx[0])/75).astype(int),0,143); m=dates(np.asarray(day)).month.values-1; o=np.full((len(p),2),np.nan)
    for a in range(len(p)):
        t=IXN.get(int(day[a]))
        if t is None: continue
        r=np.hypot(XN-p[a,0],YN-p[a,1]); u=VN[t][(r>100)&(r<=250)].astype(float); u=u[np.isfinite(u[:,0])]
        if len(u)>=3: o[a]=u.mean(0)
    return o-CL[m,i,j]
Z={}
for H in (30,90):
    x=load("G",H); x0=x["x0"].astype(float); L=np.median(x["c"],1)-x0; S={k:np.zeros((len(x0),2)) for k in YR}; dn=np.zeros(len(x0)); se={k:np.zeros(len(x0)) for k in YR}; nc=0
    for s in range(H):
        p=x0+L*(s+.5)/H; c_=np.asarray(ic.at(p[:,0],p[:,1],x["day"]+s),float); nc+=np.isfinite(c_).mean(); C=c_>=.86; dn+=C
        for k in YR: a=left2(p,x["day"]+s+1+round(365.25*k)); S[k]+=np.where(C[:,None],np.nan_to_num(a),0); se[k]+=np.isfinite(a[:,0])&C
    lon=np.degrees(np.arctan2(*x0.T)); Z["G",H]=dict(x,S=S,wd=(lon>-68)&(lon<0),dn=dn/H); print(H,"n",len(x0),"Weddell",((lon>-68)&(lon<0)).sum(),f"cover known {nc/H:.0%}, dense {dn.mean()/H:.0%}, ice seen",{k:round(float(se[k].sum()/max(dn.sum(),1)),2) for k in YR},f"median shift {np.median(.5*np.hypot(*S[0].T)):.0f} km",flush=True)
def auc(p,o):
    a,b=p[o],p[~o]; return np.nan if not len(a) or not len(b) else ((a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean())
def ci(D,fam,n=2000):
    U,F=np.unique(fam,return_inverse=True); s=np.bincount(F,D); c=np.bincount(F); J=rng.integers(0,len(U),(n,len(U))); return np.percentile(s[J].sum(1)/c[J].sum(1),[2.5,97.5])
def run(H,ws,k,b,sel=None):
    P,O,F,E,M=[],[],[],[],[]
    for w in ws:
        q=Z[w,H]; m=q["wd"] if sel=="wd" else np.ones(len(q["day"]),bool); c=q["c"][m]+b*q["S"][k][m][:,None]; P.append((hs(c.reshape(-1,2))>2000).reshape(c.shape[:2]).mean(1)); O.append(q["o"][False][m]==2); F.append(q["fam"][m]); e,ms=score(c,q["y"][m],np.ones(c.shape[:2])); E.append(e); M.append(ms)
    return [np.concatenate(v) for v in (P,O,F,E,M)]

for H in (90,30):
    for nm,sel in (("WEDDELL","wd"),("ALL",None)):
        p0,o,fa,e0,m0=run(H,"G",0,0.,sel); print(f"\n{H} d {nm} 2020-26: n {len(o)} families {len(np.unique(fa))} left {o.sum()} ({o.mean():.2f}), model {p0.mean():.2f} | AUC {auc(p0,o):.2f} Brier {((p0-o)**2).mean():.4f} energy {e0.mean():.1f} median miss {np.median(m0):.0f}")
        for lab,k,b in [("REAL ice 0.5",0,.5),("real ice 0.25",0,.25),("real ice 1.0",0,1.)]+[(f"control {k:+d} y",k,.5) for k in YR[1:]]:
            p,_,_,e,m=run(H,"G",k,b,sel); D=(p-o)**2-(p0-o)**2; l,h=ci(D,fa); l2,h2=ci(e-e0,fa); print(f"   {lab:14s} leaves {p.mean():.2f} AUC {auc(p,o):.2f} Brier {1e4*D.mean():+5.0f} [{1e4*l:+.0f}, {1e4*h:+.0f}] e-4 | energy {100*(e-e0).mean()/e0.mean():+.1f}% [{100*l2/e0.mean():+.1f}, {100*h2/e0.mean():+.1f}] median miss {np.median(m):.0f}",flush=True)
        if sel:
            p=run(H,"G",0,.5,sel)[0]; D=(p-o)**2-(p0-o)**2; J=[D[fa!=u].mean() for u in np.unique(fa)]; print(f"   leaving one family out {1e4*min(J):+.0f} to {1e4*max(J):+.0f}")
