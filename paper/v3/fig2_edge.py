"""Figure 2: ribbon of westward speed along the shelf edge, and the edge-against-edge test. Writes out/fig2_edge.png. Test designed after seeing the data (see notes/experiments-log.md, 2026-12-27)."""
import sys; import numpy as np
from scipy import ndimage as nd
sys.argv=["figs"]; V3="C:/Users/miche/iceberg-drift/paper/v3/"
r={}; exec(open(V3+"fig_mock23.py",encoding="utf-8").read().split("# 2A: cleaned map")[0],r)
q={}; exec(open(V3+"figs.py",encoding="utf-8").read().split("\ndef tracks():")[0]+"\nQQ=rose()",q); q=q["QQ"]
plt,Line2D,Patch,INK,SEC,LAND,COAST,TWO,NM,RAMP,RED=[r[x] for x in "plt Line2D Patch INK SEC LAND COAST TWO NM RAMP RED".split()]
HIT,MISS="#0c2f4a","#e07b1a"; WATER=["#eaf2f7","#bdd6e6","#8db4cf"]; bat=q["bat"]
# --- test: 10-day moves at 1,000-2,000 m, against their own contour and against that of another longitude also 1,000-2,000 m deep
V,A,P=(np.asarray(q[x]) for x in "VAP"); dep=np.asarray(q["dep"]); K=(dep>=1000)&(dep<2000)&np.asarray(q["ok"])&np.asarray(q["big"]); fam=np.unique(q["a"].family.values,return_inverse=True)[1]; DG=(40,80,120,160,200,240,280,320)
rot=lambda d: np.array([[np.cos(np.radians(d)),-np.sin(np.radians(d))],[np.sin(np.radians(d)),np.cos(np.radians(d))]])
hit=lambda B: (V*B).sum(1)>np.cos(np.radians(30))*np.maximum(np.hypot(*V.T)*np.hypot(*B.T),1e-9)
own=hit(A); oth=[hit(B) for B,_ in q["ctl"]]; D2=[np.asarray(bat("hs",P@rot(d).T)) for d in DG]; E=[K&(n>.5)&(z>=1000)&(z<2000) for (_,n),z in zip(q["ctl"],D2)]
def pool(w,m=True): t=sum(w[e&m].sum() for e in E); return 100*sum((w*own)[e&m].sum() for e in E)/t,100*sum((w*o)[e&m].sum() for o,e in zip(oth,E))/t
def ci(m=True):
    F=np.unique(fam[np.any(E,0)&m]); g=np.random.default_rng(0); b=np.array([pool(np.bincount(g.choice(F,len(F)),minlength=fam.max()+1)[fam].astype(float),m) for _ in range(1000)]); return np.percentile(b,[2.5,97.5],axis=0),np.percentile(b[:,0]-b[:,1],[2.5,97.5]),len(F)
S=pool(np.ones(len(P))); (lo,hi),gap,nF=ci(); nM=int(np.any(E,0).sum()); print("ALL",np.round(S,1),"CI own/other",np.round([lo,hi],1).tolist(),"gap",np.round(gap,1),"families",nF,"moves",nM,"pairs",sum(e.sum() for e in E))
lon=np.degrees(np.arctan2(P[:,0],P[:,1]))
for l,m in (("Weddell 60W-0",(lon>=-60)&(lon<0)),("East 0-80E",(lon>=0)&(lon<80)),("East 80-160E",(lon>=80)&(lon<160)),("Ross-Bell 160E-60W",(lon>=160)|(lon<-60))):
    n=int((np.any(E,0)&m).sum())
    if n>=30: c=ci(m); print(l,np.round(pool(np.ones(len(P)),m),1),"gap",np.round(c[1],1),"families",c[2],"moves",n)
    else: print(l,"moves",n)
# --- example: window whose two shares are nearest the overall ones, on one continuous edge in both places
W=230; g=np.linspace(-W,W,185); gx,gy=np.meshgrid(g,g); G2=np.c_[gx.ravel(),gy.ravel()]; best=None
def cont(z,xy):
    lb=nd.label((z>=1000)&(z<2000))[0]; i=np.clip(np.round((xy+W)/(g[1]-g[0])).astype(int),0,184); c=lb[i[:,1],i[:,0]]; return (c>0).all() and len(set(c))==1 and np.ptp(np.argwhere(lb==c[0]),0).max()>=175
for L in np.arange(-180,180,4):
    for rad in np.arange(1500,3600,75):
        T=rot(L); c0=np.array([0,rad])@T
        for j,e in enumerate(E):
            m=e&(np.abs((P-c0)@T.T).max(1)<W*.8)
            if not 10<=m.sum()<=45 or len(set(fam[m]))<3: continue
            sc=abs(100*own[m].mean()-S[0])+abs(100*oth[j][m].mean()-S[1])-.05*np.ptp(P[m],0).max()
            if best is not None and sc>=best[0]: continue
            wd=(G2+[0,rad])@T; xy=(P[m])@T.T-[0,rad]
            if cont(np.asarray(bat("hs",wd)).reshape(gx.shape),xy) and cont(np.asarray(bat("hs",wd@rot(DG[j]).T)).reshape(gx.shape),xy): best=(sc,L,rad,j,m)
_,L,rad,j,m=best; T=rot(L); xy=P[m]@T.T-[0,rad]; v=V[m]@T.T; wd=(G2+[0,rad])@T; print("EXAMPLE lon",L,"shift",DG[j],"moves",m.sum(),"families",len(set(fam[m])),"own",own[m].sum(),"other",oth[j][m].sum())
# --- draw, zoomed on the moves
W=115; c_=xy.mean(0); g=np.linspace(-W,W,185); gx,gy=np.meshgrid(g+c_[0],g+c_[1]); wd=(np.c_[gx.ravel(),gy.ravel()]+[0,rad])@T
H_=8.6; fig=plt.figure(figsize=(TWO,H_)); X,Y=r["X"],r["Y"]; mw=.83; mh=mw*TWO*(Y[1]-Y[0])/(X[1]-X[0])/H_; a=fig.add_axes([.0,.995-mh,mw,mh]); r["ground"](a,lines=False)
C,mv,nb,ln=r["C"],r["mv"],r["nb"],r["ln"]; C2=r["gaussian_filter1d"](C,15,axis=0,mode="wrap")
for b in range(nb):
    i=np.arange(int(b*ln/2),int((b+1)*ln/2)+2)%len(C); s=mv[b]
    if np.isnan(s): a.plot(*C2[i].T,color="#b9bfc4",lw=1,ls=(0,(2,2)),zorder=4)
    else: a.plot(*C2[i].T,color=RAMP(NM(s)) if s>0 else RED,lw=1.7+.9*min(abs(s),10),solid_capstyle="butt",zorder=4+min(abs(s),10)/100)
for b in range(3,nb,8):
    if np.isfinite(mv[b]) and abs(mv[b])>1:
        c=int((b+.5)*ln/2); p0,p1=C2[(c+25)%len(C)],C2[(c-25)%len(C)]
        if mv[b]<0: p0,p1=p1,p0
        t=(p0+p1)/2; n=t/np.hypot(*t)*150; u=(p1-p0)/np.hypot(*(p1-p0))*130; a.annotate("",t+n+u,t+n-u,arrowprops=dict(arrowstyle="-|>",color=INK,lw=1.1),zorder=7)
r["places"](a,SEC,"white"); c1=(c_+[0,rad])@T
for c,l in ((c1,"b"),(c1@rot(DG[j]).T,"c")):
    k=np.array([[-W,-W],[W,-W],[W,W],[-W,W],[-W,-W]])+c_+[0,rad]; k=k@T if l=="b" else k@T@rot(DG[j]).T; a.plot(*k.T,color=MISS,lw=1.5,zorder=9); t=c*(1-250/np.hypot(*c)); a.text(*t,l,color=MISS,fontsize=11,fontweight="bold",ha="center",va="center",zorder=9)
fig.text(.012,.985,"a",fontsize=10,fontweight="bold",va="top"); fig.text(.035,.985,"Icebergs travel west along the shelf edge",fontsize=9,va="top",fontweight="bold")
r["cbar"](fig,[.72,.93,.25,.011],lab="Westward speed (km per day)")
for y,col,ls,t in ((.885,RED,"-","eastward"),(.864,"#8a9298",(0,(2,2)),"too few icebergs")): fig.add_artist(Line2D([.72,.745],[y]*2,color=col,lw=2.5 if ls=="-" else 1,ls=ls)); fig.text(.755,y,t,fontsize=7.5,va="center")
pw=.325; ph=pw*TWO/H_; y0=.06
for x0,pts,h,l,t,ed in ((.012,wd,own[m],"b","Where the icebergs were",A[m]),(.352,wd@rot(DG[j]).T,oth[j][m],"c","Same arrows, another place",q["ctl"][j][0][m])):
    a=fig.add_axes([x0,y0,pw,ph]); z=np.asarray(bat("hs",pts)).reshape(gx.shape); a.contourf(gx,gy,z,[-1e4,1000,2000,1e4],colors=WATER); a.contour(gx,gy,z,[1000,2000],colors="#41647c",linewidths=.8); a.contourf(gx,gy,np.asarray(bat("h",pts)).reshape(gx.shape),[-1e5,0],colors=[LAND])
    u=v/np.hypot(*v.T)[:,None]*36; a.quiver(xy[:,0]-u[:,0]/2,xy[:,1]-u[:,1]/2,u[:,0],u[:,1],color=np.where(h,HIT,MISS),angles="xy",scale_units="xy",scale=1,width=.011,headwidth=4,headlength=4.3,headaxislength=3.8,edgecolor="white",linewidth=.4,zorder=5)
    e_=ed.mean(0)@T.T; e_=e_/np.hypot(*e_)*38; o_=c_+[0,.68*W]; a.annotate("",o_+e_,o_-e_,arrowprops=dict(arrowstyle="-|>,head_width=.45,head_length=.8",color="white",lw=4.5,shrinkA=0,shrinkB=0),zorder=6); a.text(.5,.965,"the edge runs this way",transform=a.transAxes,ha="center",va="top",fontsize=8.5,fontweight="bold",color="white",zorder=7)
    a.set_xlim(c_[0]-W,c_[0]+W); a.set_ylim(c_[1]-W,c_[1]+W); a.set_xticks([]); a.set_yticks([]); [s_.set_visible(True) for s_ in a.spines.values()]; fig.text(x0,y0+ph+.009,l,fontsize=10,fontweight="bold"); fig.text(x0+.023,y0+ph+.009,t,fontsize=8.5,fontweight="bold"); a.text(.97,.03,f"{h.sum()} of {len(h)} fit",transform=a.transAxes,ha="right",va="bottom",fontsize=8.5,fontweight="bold",bbox=dict(fc="white",ec="none",alpha=.9,pad=2),zorder=8)
a=fig.add_axes([.74,y0+.022,.235,ph-.04]); a.bar([0,1],S,color=HIT,width=.62); a.errorbar([0,1],S,yerr=[np.array(S)-lo,hi-np.array(S)],fmt="none",ecolor="#7d8890",lw=1.3)
for i in (0,1): a.text(i,hi[i]+2,f"{S[i]:.0f}%",ha="center",fontsize=12,fontweight="bold")
a.set_xticks([0,1],["where they\nwere","another\nplace"],fontsize=8); a.set_ylim(0,100); a.set_yticks([]); a.spines["left"].set_visible(False); a.tick_params(length=0); fig.text(.72,y0+ph+.009,"d",fontsize=10,fontweight="bold"); fig.text(.743,y0+ph+.009,"Moves that fit, all tested",fontsize=8.5,fontweight="bold")
fig.legend(handles=[Patch(color=HIT,label="west along the edge"),Patch(color=MISS,label="not along it"),Patch(color=WATER[0],label="shallow"),Patch(color=WATER[1],label="edge, 1,000–2,000 m"),Patch(color=WATER[2],label="deep")],loc="lower left",bbox_to_anchor=(.005,.005),ncol=5,fontsize=7.5,columnspacing=1.2,handlelength=1.2,frameon=False)
fig.savefig(V3+"out/fig2_edge.png",dpi=250,facecolor="white"); print("wrote")
