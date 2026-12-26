"""The denser the pack ice, the more giants move with it: two real radar pairs, and all pairs 2015-2025 by ice cover. Numbers from s1_lock.py."""
import sys,os; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3"); import s1_giants as g,numpy as np,pandas as pd,cv2,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt,matplotlib.patheffects as pe
plt.rcParams.update({"font.family":"Arial","font.size":11}); R=g.R; BL="#1f77b4"; INK="#222222"; SP=sys.argv[1]; [os.makedirs(SP+"/tmpfig/"+k,exist_ok=True) for k in ("chips","patches")]; g.OUT=SP+"/tmpfig/"; g.LG=g.land(); c0,b0,i0=g.chip,g.berg,g.ice
def measure(d,n):
    r=pd.read_parquet(R+f"raw/s1/{d}/pairs.parquet").iloc[n]; C=[];M=[];V=[]
    def chip(*a): o=c0(*a); C.append(o); return o
    def berg(*a): o=b0(*a); M.append(o[5]); return o
    def ice(f0,f1,x,y,rr):
        o=i0(f0,f1,x,y,rr)
        if o: V.append((x*.1,204.8-y*.1,o[0]*.1,-o[1]*.1))
        return o
    g.chip,g.berg,g.ice=chip,berg,ice; o=g.pair((n,r)); assert o["why"]=="ok",o; return r,o,C,M[0],np.array(V,float)
A=pd.read_parquet(R+"raw/s1/giants_new/lock.parquet"); A["dir"]=["giants"]*0+list(np.where(A.t0<(pd.Timestamp("2021-01-01")-g.D0).days,"giants","giants_new")); A["n"]=A.n.astype(int)
A["gk"]=np.hypot(A.bx,A.by)*A["dt"]; A["ik"]=np.hypot(A.cxb,A.cyb)*A["dt"]; A["share"]=(A.bx*A.cxb+A.by*A.cyb)/(A.cxb**2+A.cyb**2); A["cos"]=A.share*A.ik/A.gk; A["nn"]=[int(((v[:,0]<45)&(np.hypot(v[:,1],v[:,2])*.1>=.35)).sum()) for v in (np.load(R+f"raw/s1/{d}_p/patches/{n}.npy") for d,n in zip(A["dir"],A.n))]; ok=(A.ik.between(8,26))&(A.cos>.93)&A.ln.between(14,45); L_=A[ok&(A.ice<.95)&A.share.between(.44,.66)].sort_values("nn",ascending=False); H_=A[ok&(A.ice>=.98)&A.share.between(.85,1)].sort_values("nn",ascending=False)
for q in (L_,H_): print(q[["dir","n","seg","yr","ice","gk","ik","share","nn","ln"]].head(8).round(2).to_string())
PICK=[("giants",382),("giants",216)]      # share 0.52 and 0.91, near the averages of their groups
fig=plt.figure(figsize=(13.2,5.0)); ax=[fig.add_axes([.005+.317*k,.105,.31,.31*13.2/5.0]) for k in range(2)]+[fig.add_axes([.705,.215,.285,.70])]
for a,lt,(d,n) in zip(ax,"ab",PICK):
    r,o,C,m,V=measure(d,n); dt=o["dt"]; bx,by=o["bx"]*dt,o["by"]*dt; q_=A[(A["dir"]==d)&(A.n==n)].iloc[0]; ix,iy=q_.cxb*dt,q_.cyb*dt; cx,cy=o["px"]-(r.x-g.H),o["py"]-(r.y-g.H); W=51; x0,y0=np.clip(cx+bx/2-W,0,204.8-2*W),np.clip(cy+by/2-W,0,204.8-2*W); im=cv2.resize(g.norm(C[1])[0],(1024,1024),interpolation=cv2.INTER_AREA); a.imshow(im,cmap="gray",extent=(0,204.8,0,204.8),vmin=-2.4,vmax=2.6); a.set(xlim=(x0,x0+2*W),ylim=(y0,y0+2*W),xticks=[],yticks=[]); ang=np.deg2rad(o["an"]); name=r.seg.split("/")[0]; name=name[0].upper()+name[1:]
    for p in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]: q=p[:,0,:]*.2+.1; q=np.r_[q,q[:1]]; a.plot(q[:,0],204.8-q[:,1],color=BL,lw=2,ls=(0,(3,1.6)))
    far=cv2.distanceTransform((m==0).astype(np.uint8),cv2.DIST_L2,5)*.2; k=0
    for x,y,u,v in V:
        if np.hypot(u,v)<.35: continue
        if not 5<=far[min(int((204.8-y)*5),1023),min(int(x*5),1023)]<45 or min(x,x+u)<x0+1.5 or max(x,x+u)>x0+2*W-1.5 or min(y,y+v)<y0+1.5 or max(y,y+v)>y0+2*W-1.5: continue
        k+=1; a.annotate("",(x+u,y+v),(x,y),arrowprops=dict(arrowstyle="-|>",color="white",lw=1.2,mutation_scale=9,shrinkA=0,shrinkB=0,path_effects=[pe.withStroke(linewidth=2.6,foreground="#333333")]))
    a.annotate("",(cx+bx,cy+by),(cx,cy),arrowprops=dict(arrowstyle="-|>",color=BL,lw=4,mutation_scale=22,shrinkA=0,shrinkB=0)); T0,T1=[g.D0+pd.Timedelta(days=float(t)) for t in (r.t0,r.t1)]
    a.set_title(f"{lt}   {q_.ice*100:.0f}% ice cover: iceberg {np.hypot(bx,by):.1f} km, ice {np.hypot(ix,iy):.1f} km",loc="left",fontsize=11.5); a.text(x0+2*W-3,y0+2*W-4,f"{name}, {T0.day}–{T1.day} {T1:%B %Y}" if T0.month==T1.month else f"{name}, {T0.day} {T0:%B} – {T1.day} {T1:%B %Y}",ha="right",va="top",color="white",path_effects=[pe.withStroke(linewidth=2.5,foreground="#333333")]); a.plot([x0+5,x0+25],[y0+5]*2,color="white",lw=3,path_effects=[pe.withStroke(linewidth=5,foreground="#333333")]); a.text(x0+15,y0+7,"20 km",color="white",ha="center",path_effects=[pe.withStroke(linewidth=2.5,foreground="#333333")]); print(name,"arrows",k,"of",len(V),"dt",round(dt,2),"angle",o["an"])
import re,subprocess
T_=open(sys.argv[2],encoding="utf-8").read(); E=[[tuple(map(float,re.search(k+r" (-?[\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]",b).groups())) for k in ("A ice maps","B wind")] for b in re.findall(r"^(?:86-95%|95-98%|98% or more) \|.*\n.*",T_,re.M)]; assert len(E)==3; a=ax[2]; a.axhline(100,color="#888888",lw=1,ls=(0,(4,3))); a.text(-.42,102,"moves exactly with the ice",color="#555555",fontsize=10,va="bottom")
for j,(c,dx,fc) in enumerate(((BL,-.09,BL),(BL,.09,"white"))):
    for i,e in enumerate(E): v,l,h=[100*q for q in e[j]]; a.plot([i+dx]*2,[l,h],color=c,lw=2,zorder=2); a.scatter(i+dx,v,s=85,fc=fc,ec=c,lw=2,zorder=3,label=("corrected with ice maps","corrected with wind")[j] if i==0 else None)
a.set(xlim=(-.45,2.45),ylim=(0,125),xticks=[0,1,2],xticklabels=["86–95%","95–98%","98–100%"],yticks=[0,25,50,75,100],yticklabels=["0","25%","50%","75%","100%"],xlabel="Ice cover",ylabel="Share of the ice motion that icebergs follow"); a.spines[["top","right"]].set_visible(False); a.set_title(f"c   All {len(A)} image pairs, 2015–2025",loc="left",fontsize=11.5); a.legend(loc="lower right",frameon=False,fontsize=10.5)
fig.legend(handles=[plt.Line2D([],[],color=BL,lw=4,label="Motion of the iceberg"),plt.Line2D([],[],color=BL,lw=2,ls=(0,(3,1.6)),label="Where it was in the first image"),plt.Line2D([],[],color="white",lw=2,label="Motion of the ice",path_effects=[pe.withStroke(linewidth=4,foreground="#333333")])],loc="lower left",bbox_to_anchor=(.06,0),ncol=3,frameon=False); fig.savefig(R+"paper/v3/out/giants_with_ice.png",dpi=170)
