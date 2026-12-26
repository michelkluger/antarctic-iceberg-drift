"""Do icebergs pushed across the depth contours come back? Rule in stopgo/PREREG.md. Anomalies as in paper/v2/s4_ice.py."""
import sys,os; os.chdir("C:/Users/miche/iceberg-drift/paper/v2"); sys.path.insert(0,os.getcwd()); sys.argv=sys.argv[:1]
src=open("s4_ice.py",encoding="utf-8").read(); exec(src[:src.index("C = a.ice.values; dense")].rstrip().rstrip(";"))
rg=np.random.default_rng(5); T=Tracks(pd.read_parquet(OUT+"tracks.parquet")); sg=T.names.get_indexer(a.seg); assert (sg>=0).all()
h=np.abs(np.load(RAW+"bathy/depth_3031_10km.npz")["hs"].astype(float)); GY_,GX_=np.gradient(h,10.)
def grad(M,deg):
    c_,s_=np.cos(np.radians(deg)),np.sin(np.radians(deg)); A=np.array([[c_,-s_],[s_,c_]]); q=np.nan_to_num(M)@A.T; j,i=[np.clip(np.round((q[:,k]+5000)/10).astype(int),0,h.shape[1]-1) for k in (0,1)]; return np.c_[GX_[i,j],GY_[i,j]]@A
def comp(g,v): n=g/np.maximum(np.hypot(*g.T),1e-9)[:,None]; return np.c_[(v*n).sum(1),v[:,0]*n[:,1]-v[:,1]*n[:,0]]     # across (deeper), along
X2=T.at(sg,t+20); LATER={}
cell=np.unique(np.c_[np.floor(np.nan_to_num(X2)/200),win],axis=0,return_inverse=True)[1].ravel()
for e in (30,50): LATER[e]=anom(T.at(sg,t+e,0 if e==30 else 1)-X2)
g1,g2=grad(P,0),grad(X2,0); st=(np.hypot(*g1.T)>=2)&(np.hypot(*g2.T)>=2); FR=[(g1,g2)]+[(grad(P,d),grad(X2,d)) for d in range(40,360,40)]
sl=lambda x,y:(x*y).sum()/(x*x).sum()
for lab,lo,hi in (("500-2,000 m SLOPE",500,2000),("2,000-3,500 m",2000,3500)):
    for e in (30,50):
        L=LATER[e]; J=np.flatnonzero(st&np.isfinite(Va).all(1)&np.isfinite(L).all(1)&(a.depth.values>=lo)&(a.depth.values<hi)); f_=fam[J]; U_=np.unique(f_); ix=[np.flatnonzero(f_==u) for u in U_]; Z=[(comp(p[J],Va[J]),comp(q[J],L[J])) for p,q in FR]
        S=lambda q:np.array([[sl(x[q,k],y[q,k]) for k in (0,1)] for x,y in Z]); r=S(np.arange(len(J))); B_=np.array([S(np.concatenate([ix[k] for k in rg.integers(0,len(U_),len(U_))])) for _ in range(1000)])
        D_=lambda s:(s[...,0,0]-s[...,0,1])-(s[...,1:,0]-s[...,1:,1]).mean(-1); c=lambda b:"[%.2f, %.2f]"%tuple(np.percentile(b,[2.5,97.5]))
        print(f"{lab} later move days 20-{e} | n {len(J)} families {len(U_)} | across {r[0,0]:.2f} {c(B_[:,0,0])} along {r[0,1]:.2f} {c(B_[:,0,1])} | across-along {r[0,0]-r[0,1]:.2f}, wrong place {(r[1:,0]-r[1:,1]).mean():.2f}, real minus wrong {D_(r):.2f} {c(D_(B_))}")
