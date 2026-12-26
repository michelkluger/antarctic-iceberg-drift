"""Spin and orientation of giants from the radar pairs. Rule in PREREG."""
import numpy as np,pandas as pd,cv2,os
R="C:/Users/miche/iceberg-drift/"; rg=np.random.default_rng(6); b=np.load(R+"raw/bathy/depth_3031_10km.npz"); hs=b["hs"].astype(float); gy_,gx_=np.gradient(hs,10.); ch=[]
for d in ("giants","giants_new"):
    z=pd.read_parquet(R+f"raw/s1/{d}/pace.parquet"); z["dir"]=d; ch.append(z)
z=pd.concat(ch,ignore_index=True)
def turn(a,b_,c0,c1,L):
    h=int(min(L/.4*.62+6,150)); p=170; A,B=[cv2.copyMakeBorder(q,p,p,p,p,cv2.BORDER_CONSTANT) for q in (a,b_)]; t=cv2.getRectSubPix(A,(2*h+1,2*h+1),(float(c0[0]+p),float(c0[1]+p))); w=cv2.getRectSubPix(B,(2*h+7,2*h+7),(float(c1[0]+p),float(c1[1]+p))); m=(cv2.GaussianBlur(t,(0,0),1)>.8).astype(np.uint8); n,lb,S,_=cv2.connectedComponentsWithStats(m)
    if n<2: return None
    k=lb[h-3:h+4,h-3:h+4]; k=np.bincount(k[k>0]).argmax() if (k>0).any() else 1+S[1:,4].argmax(); m=(lb==k).astype(np.uint8); M=cv2.dilate(m,np.ones((5,5),np.uint8)).astype(np.float32); best=(-1,0)
    def sc(an):
        X=cv2.getRotationMatrix2D((h,h),an,1); c=cv2.matchTemplate(w,cv2.warpAffine(t,X,t.shape[::-1]),cv2.TM_CCOEFF_NORMED,mask=(cv2.warpAffine(M,X,M.shape[::-1])>.5).astype(np.float32)); c[~np.isfinite(c)|(c>1.001)]=-1; return c.max()
    for an in range(-30,31,2): best=max(best,(sc(an),an))
    for an in np.arange(best[1]-1.5,best[1]+1.6,.5): best=max(best,(sc(an),an))
    y,x=np.nonzero(m); C=np.cov(np.stack([x,-y])); ev,U=np.linalg.eigh(C); return best[1],best[0],np.degrees(np.arctan2(U[1,1],U[0,1]))%180,np.sqrt(ev[1]/max(ev[0],1e-6))
o=[]
for r in z.itertuples():
    q=np.load(R+f"raw/s1/{r.dir}/chips/{r.n}.npz"); a,b1=q["a"].astype(np.float32),q["b"].astype(np.float32); f=turn(a,b1,q["c0"],q["c1"],float(q["ln"])); g=turn(b1,a,q["c1"],q["c0"],float(q["ln"])); o.append((f[0],g[0],f[1],f[2],f[3]) if f and g else (np.nan,)*5)
z[["an","ab","sc","ax","el"]]=o; ok=(abs(z.an+z.ab)<=2)&(z.sc>.6)&(abs(z.an)<29); print("pairs",len(z),"turn measured both ways",ok.sum()); s=z[ok].copy(); s["rate"]=(s.an-s.ab)/2/s.dt
ix=lambda q:[np.flatnonzero(q.family.values==k) for k in q.family.unique()]
def boot(q,f):
    I=ix(q); v=[f(q.iloc[np.concatenate([I[a] for a in rg.integers(0,len(I),len(I))])]) for _ in range(2000)]; return f"{f(q):.2f} [{np.nanpercentile(v,2.5):.2f}, {np.nanpercentile(v,97.5):.2f}] n {len(q)} families {len(I)}"
print("SENSE mean turn deg/day",boot(s,lambda q:q.rate.mean())); print("  share anticlockwise of turns over 0.5 deg/day",boot(s[abs(s.rate)>.5],lambda q:(q.rate>0).mean())); print("  size of turn: median",abs(s.rate).median().round(2),"90th",abs(s.rate).quantile(.9).round(1),"share under 0.5",(abs(s.rate)<.5).mean().round(2))
for n,k in (("under 1000 m",s.dc==0),("1000-3000 m",s.dc==1),("over 3000 m",s.dc==2),("length under 25 km",s.ln<25),("25 km or more",s.ln>=25),("moves > 3 km/day",np.hypot(s.bx,s.by)>3),("slower",np.hypot(s.bx,s.by)<=3)): print(f"  {n:20s} mean {boot(s[k],lambda q:q.rate.mean())} | median size {abs(s.rate[k]).median():.2f}")
P=[]
for _,h in s.sort_values("t0").groupby("seg"):
    for i in range(len(h)-1):
        if 5<=h.t0.iloc[i+1]-h.t0.iloc[i]<=20: P.append((h.family.iloc[0],h.rate.iloc[i],h.rate.iloc[i+1]))
P=pd.DataFrame(P,columns=["family","r0","r1"]); print("PERSISTENCE correlation",boot(P,lambda q:np.corrcoef(q.r0,q.r1)[0,1]),"| ranks",boot(P,lambda q:q.r0.rank().corr(q.r1.rank())))
e=z[z.el>=1.4].copy(); i,j=np.round((e.py+5000)/10).astype(int),np.round((e.px+5000)/10).astype(int); cd=np.degrees(np.arctan2(gx_[i,j],-gy_[i,j])); mv=np.hypot(e.bx,e.by)>1; md=np.degrees(np.arctan2(e.by,e.bx)); sl=np.hypot(gx_[i,j],gy_[i,j])
e["cm"]=np.cos(2*np.radians(e.ax-md)); e["cc"]=np.cos(2*np.radians(e.ax-cd)); e["mc"]=np.cos(2*np.radians(md-cd)); print("ORIENTATION long axis - motion",boot(e[mv],lambda q:q.cm.mean()),"\n  long axis - depth contour",boot(e[sl>np.median(sl)],lambda q:q.cc.mean())," (steeper half)\n  motion - depth contour",boot(e[mv&(sl>np.median(sl))],lambda q:q.mc.mean())); s.to_parquet(R+"raw/s1/giants_new/spin.parquet")
