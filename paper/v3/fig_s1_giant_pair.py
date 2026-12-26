"""One real Sentinel-1 pair: a giant and the ice around it, with the motion measured between the two images. usage: fig_s1_giant_pair.py [n]"""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
import s1_giants as g, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Arial"
z=pd.read_parquet(g.OUT+"pace.parquet"); P=pd.read_parquet(g.OUT+"pairs.parquet"); b=np.hypot(z.bx,z.by); c=np.hypot(z.cxb,z.cyb); z["ratio"]=b/c; z["cos"]=(z.bx*z.cxb+z.by*z.cyb)/(b*c); z["ice_km"]=c*z.dt; z["berg_km"]=b*z.dt
q=z[(z.nb>=20)&z.ratio.between(.5,.68)&(z.cos>.93)&(z.ice_km>6)&(z.spb/c<.25)].copy(); q["s"]=q.nb/60+q.ln/40+q.ice_km/20; q=q.sort_values("s",ascending=False); print(q[["n","seg","yr","dt","ln","nb","ratio","cos","ice_km","berg_km","depth"]].head(8).round(2).to_string())
n=int(sys.argv[1]) if len(sys.argv)>1 else int(q.n.iloc[0]); r=P.iloc[n]; g.LG=g.land(); C=[]; M=[]; V=[]
c0,b0,i0=g.chip,g.berg,g.ice
def chip(*a): o=c0(*a); C.append(o); return o
def berg(*a): o=b0(*a); M.append(o[5]); return o
def ice(f0,f1,x,y,rr):
    o=i0(f0,f1,x,y,rr)
    if o: V.append((x,y,*o))
    return o
g.chip,g.berg,g.ice=chip,berg,ice; o=g.pair((n,r)); print({k:o[k] for k in ("why","dt","bx","by","cxb","cyb","nb")}); V=np.array(V,float)
bx,by=o["bx"]*o["dt"],o["by"]*o["dt"]; ix,iy=o["cxb"]*o["dt"],o["cyb"]*o["dt"]; ext=(0,204.8,0,204.8); ct=[k[:,0,:]*.2+.1 for k in cv2.findContours(M[0],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]]; t=[g.D0+pd.Timedelta(days=float(x)) for x in (r.t0,r.t1)]
cx,cy=o["px"]-(r.x-g.H),o["py"]-(r.y-g.H); W=62; x0,y0=np.clip(cx+bx/2-W,0,204.8-2*W),np.clip(cy+by/2-W,0,204.8-2*W); BL,OR="#1f77b4","#ff7f0e"
fig,A=plt.subplots(1,2,figsize=(12,6.7))
for k,a in enumerate(A):
    d,ok=g.norm(C[k]); d=cv2.resize(d,(1024,1024),interpolation=cv2.INTER_AREA); a.imshow(d,cmap="gray",extent=ext,vmin=-1.8,vmax=2.4); a.set(xlim=(x0,x0+2*W),ylim=(y0,y0+2*W),xticks=[],yticks=[]); a.set_title(f"{t[k].day} {t[k]:%B %Y}",loc="left",fontsize=12)
    for p in ct: a.plot(p[:,0],204.8-p[:,1],color=BL,lw=1.8,ls="-" if k==0 else (0,(3,2)))
a=A[1]
m=M[0]; m1=cv2.warpAffine(m,np.float32([[1,0,bx/.2],[0,1,-by/.2]]),m.shape[::-1]); far=cv2.distanceTransform(((m==0)&(m1==0)).astype(np.uint8),cv2.DIST_L2,5)*.2
for x,y,u,v in V:
    X,Y=x*.1,204.8-y*.1
    if not 20<=far[int(y)//2,int(x)//2]<45 or min(X,X+u*.1)<x0+1 or max(X,X+u*.1)>x0+2*W-1 or min(Y,Y-v*.1)<y0+1 or max(Y,Y-v*.1)>y0+2*W-1: continue
    a.annotate("",(X+u*.1,Y-v*.1),(X,Y),arrowprops=dict(arrowstyle="-|>",color=OR,lw=1.1,mutation_scale=8,shrinkA=0,shrinkB=0))
a.annotate("",(cx+bx,cy+by),(cx,cy),arrowprops=dict(arrowstyle="-|>",color=BL,lw=3,mutation_scale=18,shrinkA=0,shrinkB=0))
A[0].plot([x0+6,x0+26],[y0+6]*2,color="white",lw=3); A[0].text(x0+16,y0+8,"20 km",color="white",ha="center",fontsize=10)
L=[plt.Line2D([],[],color=BL,lw=3,label=f"{r.seg.split('/')[0].upper()} moved {np.hypot(bx,by):.1f} km"),plt.Line2D([],[],color=OR,lw=1.5,label=f"Pack ice 20–45 km away moved {np.hypot(ix,iy):.1f} km"),plt.Line2D([],[],color=BL,lw=1.8,ls=(0,(3,2)),label=f"Outline of {r.seg.split('/')[0].upper()} on {t[0].day} {t[0]:%B}")]
fig.legend(handles=L,loc="lower center",ncol=3,frameon=False,fontsize=11); fig.subplots_adjust(left=.01,right=.99,top=.94,bottom=.07,wspace=.02); fig.savefig(g.R+"paper/v3/out/s1_giant_pair.png",dpi=160)
print("length km",round(o["ln"],1),"lat lon",[round(v,1) for v in g.T.transform(o["px"]*1e3,o["py"]*1e3,direction="INVERSE")][::-1],"depth",round(r.depth))
