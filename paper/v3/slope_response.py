"""Is the push of the ice weaker across the depth contours than along them? Rule in stopgo/PREREG.md. Uses the anomalies of paper/v2/s4_ice.py."""
import sys,os; os.chdir("C:/Users/miche/iceberg-drift/paper/v2"); sys.path.insert(0,os.getcwd()); sys.argv=sys.argv[:1]
src=open("s4_ice.py",encoding="utf-8").read(); exec(src[:src.index("C = a.ice.values; dense")].rstrip().rstrip(";"))
rg=np.random.default_rng(4); C=a.ice.values; win=np.isin(mo,range(4,11)); I_=Ua[0,0]; M=P+V/2; h=np.load(RAW+"bathy/depth_3031_10km.npz")["hs"].astype(float); h=np.abs(h); GY_,GX_=np.gradient(h,10.)
def grad(deg):                                                           # depth gradient at the midpoint, read deg degrees of longitude away and turned back
    c_,s_=np.cos(np.radians(deg)),np.sin(np.radians(deg)); A=np.array([[c_,-s_],[s_,c_]]); q=M@A.T; j,i=[np.clip(np.round((q[:,k]+5000)/10).astype(int),0,h.shape[1]-1) for k in (0,1)]; return np.c_[GX_[i,j],GY_[i,j]]@A,h[i,j]
g0,dep=grad(0); print("check gradient against moves.parquet:",np.corrcoef(g0[:,0],a.gx)[0,1].round(3),np.corrcoef(g0[:,1],a.gy)[0,1].round(3),"depth",np.corrcoef(dep,a.depth)[0,1].round(3))
def frame(g): n=g/np.maximum(np.hypot(*g.T),1e-9)[:,None]; return n,np.c_[n[:,1],-n[:,0]]     # across (deeper), along
def comp(g,v): n,l=frame(g); return np.c_[(v*n).sum(1),(v*l).sum(1)]
base=np.isfinite(I_).all(1)&np.isfinite(Va).all(1)&np.isfinite(Wa).all(1)&(C>=.86)&win
def B(X,Y,Z): return np.linalg.lstsq(Z.T@X,Z.T@Y,rcond=None)[0]           # Z=X plain; Z=wind instrument. rows driver, columns iceberg
def stat(q,F): x,y,w=F; p=B(x[q],y[q],x[q]); iv=B(x[q],y[q],w[q]); return np.r_[p[0,0],p[1,1],p[1,1]-p[0,0],iv[0,0],iv[1,1],iv[1,1]-iv[0,0]]
CL=[("under 500 m",0,500),("500-2,000 m SLOPE",500,2000),("2,000-3,500 m",2000,3500),("over 3,500 m",3500,9999),("1,000-2,000 m",1000,2000)]; F0=[comp(g0,v) for v in (I_,Va,Wa)]; FW=[[comp(grad(d)[0],v) for v in (I_,Va,Wa)] for d in range(40,360,40)]
steep=np.hypot(*g0.T); O=[]
for lab,lo,hi in CL:
    J=np.flatnonzero(base&(a.depth.values>=lo)&(a.depth.values<hi)&(steep>=2 if hi<=3500 else True)); f_=fam[J]; U_=np.unique(f_); ix=[J[f_==u] for u in U_]; r=stat(J,F0); wr=np.mean([stat(J,q) for q in FW],0); bt=[]
    for _ in range(1000):
        q=np.concatenate([ix[k] for k in rg.integers(0,len(U_),len(U_))]); s=stat(q,F0); w=np.mean([stat(q,z)[[2,5]] for z in FW],0); bt.append(np.r_[s,s[2]-w[0],s[5]-w[1]])
    lo_,hi_=np.percentile(bt,[2.5,97.5],axis=0); t=lambda k,v:f"{v:.2f} [{lo_[k]:.2f}, {hi_[k]:.2f}]"
    print(f"\n{lab} | moves {len(J)} families {len(U_)}\n  plain: across {t(0,r[0])} along {t(1,r[1])} difference {t(2,r[2])} | wrong place {wr[2]:.2f}, real minus wrong {t(6,r[2]-wr[2])}\n  wind as instrument: across {t(3,r[3])} along {t(4,r[4])} difference {t(5,r[5])} | wrong place {wr[5]:.2f}, real minus wrong {t(7,r[5]-wr[5])}")
    print("  spread, km per 10 days: ice across/along",np.std(F0[0][J],0).round(1),"iceberg across/along",np.std(F0[1][J],0).round(1))
