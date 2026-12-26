"""Does the real ice drift of the forecast period decide who leaves the slope? Rule in stopgo/PREREG.md."""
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
dt=pd.Timestamp("1976-01-01")+pd.to_timedelta(gdv,"D"); GM_,GY=dt.month.values-1,dt.year.values; WY={"A":(2014,2017),"B":(2010,2013),"C":(1992,1999)}; YR=(0,-3,-2,-1,1,2,3)
def clim(w):
    y0,y1=WY[w]; s=np.zeros((12,)+RI.shape[1:],"f8"); n=np.zeros((12,)+RI.shape[1:3])
    for m in range(12):
        for i in np.array_split(np.flatnonzero((GM_==m)&((GY<y0)|(GY>y1))),12): v=RI[i].astype("f4"); ok=np.isfinite(v[...,0]); s[m]+=np.where(ok[...,None],v,0).sum(0); n[m]+=ok.sum(0)
    s/=np.maximum(n,1)[...,None]; s[n<100]=np.nan; return s
def leftover(CL,xy,day):
    X_,Y_=TL.transform(xy[:,0]*1000,xy[:,1]*1000); i,j=np.clip(np.round((gy[0]-Y_)/75).astype(int),0,143),np.clip(np.round((X_-gx[0])/75).astype(int),0,143); t=np.asarray(day).astype(int)-D0; ok=(t>=0)&(t<nT); t=np.clip(t,0,nT-1); r=np.asarray(RI[t,i,j]).astype(float)-CL[GM_[t],i,j]; r[~ok]=np.nan; return r
Z={}
for w in "ABC":
    CL=clim(w)
    for H in (30,90):
        x=load(w,H); x0=x["x0"].astype(float); L=np.median(x["c"],1)-x0; S={k:np.zeros((len(x0),2)) for k in YR}; dn=np.zeros(len(x0)); se={k:np.zeros(len(x0)) for k in YR}
        for s in range(H):
            p=x0+L*(s+.5)/H; C=np.asarray(ic.at(p[:,0],p[:,1],x["day"]+s),float)>=.86; dn+=C
            for k in YR: a=leftover(CL,p,x["day"]+s+1+round(365.25*k)); S[k]+=np.where(C[:,None],np.nan_to_num(a),0); se[k]+=np.isfinite(a[:,0])&C
        lon=np.degrees(np.arctan2(*x0.T)); Z[w,H]=dict(x,S=S,wd=(lon>-68)&(lon<0),dn=dn/H); print(w,H,"n",len(x0),"families",len(np.unique(x["fam"])),f"dense-ice days {dn.mean()/H:.0%}, ice seen on them",{k:round(float(se[k].sum()/max(dn.sum(),1)),2) for k in YR},f"median shift at 0.5: {np.median(.5*np.hypot(*S[0].T)):.0f} km",flush=True)
def auc(p,o):
    a,b=p[o],p[~o]; return np.nan if not len(a) or not len(b) else ((a[:,None]>b[None]).mean()+.5*(a[:,None]==b[None]).mean())
def ci(D,fam,n=2000):
    U,F=np.unique(fam,return_inverse=True); s=np.bincount(F,D); c=np.bincount(F); J=rng.integers(0,len(U),(n,len(U))); return np.percentile(s[J].sum(1)/c[J].sum(1),[2.5,97.5])
def run(H,ws,k,b,sel=None):
    P,O,F,E,M=[],[],[],[],[]
    for w in ws:
        q=Z[w,H]; m=q["wd"] if sel=="wd" else np.ones(len(q["day"]),bool); c=q["c"][m]+b*q["S"][k][m][:,None]; P.append((hs(c.reshape(-1,2))>2000).reshape(c.shape[:2]).mean(1)); O.append(q["o"][False][m]==2); F.append(q["fam"][m]); e,ms=score(c,q["y"][m],np.ones(c.shape[:2])); E.append(e); M.append(ms)
    return [np.concatenate(v) for v in (P,O,F,E,M)]

def row(lab,q,m,k=0,b=.5):
    c=q["c"][m]; f=lambda c:(hs(c.reshape(-1,2))>2000).reshape(c.shape[:2]).mean(1); p0,p=f(c),f(c+b*q["S"][k][m][:,None]); o=q["o"][False][m]==2; D=(p-o)**2-(p0-o)**2; l,h=ci(D,q["fam"][m]); print(f"   {lab:26s} n {len(o)} families {len(np.unique(q['fam'][m]))} left {o.mean():.2f} model {p0.mean():.2f}->{p.mean():.2f} AUC {auc(p0,o):.2f}->{auc(p,o):.2f} Brier {1e4*D.mean():+.0f} [{1e4*l:+.0f}, {1e4*h:+.0f}]"); return D
for H in (30,90):
    q={k:np.concatenate([Z[w,H][k] for w in "ABC"]) for k in ("c","y","fam","wd","day")}; q["o"]={False:np.concatenate([Z[w,H]["o"][False] for w in "ABC"])}; q["S"]={k:np.concatenate([Z[w,H]["S"][k] for w in "ABC"]) for k in YR}; W=np.concatenate([[w]*len(Z[w,H]["day"]) for w in "ABC"]); yr=dates(q["day"]).year.values
    print(H,"days"); wd=q["wd"]; D=row("Weddell",q,wd); fw=q["fam"][wd]; J=[D[fw!=u].mean() for u in np.unique(fw)]; print(f"      leaving one family out: {1e4*min(J):+.0f} to {1e4*max(J):+.0f}")
    row("Weddell without 2016",q,wd&(yr!=2016)); row("Weddell 2016 only",q,wd&(yr==2016)); [row("Weddell "+w,q,wd&(W==w)) for w in "ABC"]; row("outside Weddell",q,~wd)
    if H==90:
        for k in YR[1:]: row(f"no 2016, control {k:+d} y",q,wd&(yr!=2016),k)
