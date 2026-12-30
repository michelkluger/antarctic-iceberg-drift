"""Figure 2 as one map: ribbon = mean westward speed along the shelf edge, arrows = measured mean direction of the icebergs (not of the edge). Writes out/fig2_one.png. The edge-against-edge test is in fig2_edge.py."""
import sys; import numpy as np
sys.argv=["figs"]; V3="C:/Users/miche/iceberg-drift/paper/v3/"
r={}; exec(open(V3+"fig_mock23.py",encoding="utf-8").read().split("# 2A: cleaned map")[0],r)
plt,Line2D,INK,SEC,LAND,COAST,TWO,NM,RAMP,RED,LL,pe=[r[x] for x in "plt Line2D INK SEC LAND COAST TWO NM RAMP RED LL pe".split()]
C,mv,nb,ln,L,V,P,near,SP,fam,z=[r[x] for x in "C mv nb ln L V P near SP fam z".split()]
C2=r["gaussian_filter1d"](C,15,axis=0,mode="wrap"); X,Y=(-3150,3150),(-2700,3420); H_=TWO*(Y[1]-Y[0])/(X[1]-X[0])
fig=plt.figure(figsize=(TWO,H_)); a=fig.add_axes([0,0,1,1]); ax=z["ax"]; i=np.flatnonzero((ax>=X[0]-20)&(ax<=X[1]+20))[::2]; j=np.flatnonzero((ax>=Y[0]-20)&(ax<=Y[1]+20))[::2]; n=np.ix_(j,i); l=z["land"][n].astype(float)
a.contourf(ax[i],ax[j],z["d1000"][n],[-1e4,1000,1e4],colors=["#ffffff","#e3edf4"],zorder=0); a.contourf(ax[i],ax[j],l,[.5,2],colors=[LAND],zorder=2); a.contour(ax[i],ax[j],l,[.5],colors=COAST,linewidths=.4,zorder=2.1)
xy=lambda lon,lat: np.array(LL.transform(lon,lat))/1000; halo=lambda c,w=2: [pe.withStroke(linewidth=w,foreground=c)]
th=np.linspace(-180,180,721)
for la in (-60,-65,-70,-75,-80): a.plot(*np.array(LL.transform(th,np.full(721,la)))/1000,color="#b3c0c9",lw=.45,ls=(0,(3,3)),zorder=1)
for lo in range(-180,180,30):
    k=np.array(LL.transform(np.full(50,lo),np.linspace(-89,-50,50)))/1000; a.plot(*k,color="#b3c0c9",lw=.45,ls=(0,(3,3)),zorder=1)
    u=xy(lo,-70); u=u/np.hypot(*u); t=min((X[1]-130)/u[0] if u[0]>1e-6 else (X[0]+130)/u[0] if u[0]<-1e-6 else 1e9,(Y[1]-70)/u[1] if u[1]>1e-6 else (Y[0]+70)/u[1] if u[1]<-1e-6 else 1e9)
    if lo not in (30,): a.text(*(u*t),"0°" if lo==0 else "180°" if lo==-180 else f"{abs(lo)}° {'E' if lo>0 else 'W'}",ha="center",va="center",fontsize=7,color=SEC,path_effects=halo("#e3edf4",3),zorder=8)
for la in (-60,-70): a.text(*xy(-135,la),f"{-la}° S",ha="center",va="center",fontsize=6.5,color=SEC,path_effects=halo("#e3edf4",3),zorder=8)
for b in range(nb):
    k=np.arange(int(b*ln/2),int((b+1)*ln/2)+2)%len(C); s=mv[b]
    if np.isnan(s): a.plot(*C2[k].T,color="#7f8a92",lw=1,ls=(0,(2,2)),zorder=4)
    else: a.plot(*C2[k].T,color=RAMP(NM(s)) if s>0 else RED,lw=1.7+.8*min(abs(s),10),solid_capstyle="butt",zorder=4+min(abs(s),10)/100)
dev=[]
for b in range(nb):                                 # measured mean velocity of the same moves that give the ribbon its speed
    if not np.isfinite(mv[b]): continue
    k=np.flatnonzero(near&(np.abs((SP-(b+.5)*ln+L/2)%L-L/2)<=100)); v=V[k].mean(0); c=int((b+.5)*ln/2); t=C2[(c-10)%len(C)]-C2[(c+10)%len(C)]; t=t/np.hypot(*t); dev.append(np.degrees(np.arccos(np.clip(v@t/np.hypot(*v),-1,1))))
    if b%3: continue
    m=C2[c%len(C)]; o=np.array([-t[1],t[0]]); dp=lambda w: z["d1000"][int(np.argmin(abs(ax-w[1]))),int(np.argmin(abs(ax-w[0])))]; o=o if dp(m+o*110)>dp(m-o*110) else -o; p=m+o*165; u=v/np.hypot(*v)*105; a.annotate("",p+u,p-u,arrowprops=dict(arrowstyle="-|>,head_width=.22,head_length=.42",color=INK,lw=1.2,shrinkA=0,shrinkB=0),zorder=7)
dev=np.array(dev); print("pieces",len(dev),"angle between mean iceberg direction and west along the edge: median",np.median(dev).round(1),"within 30 deg",(dev<=30).sum(),"within 45",(dev<=45).sum(),"max",dev.max().round())
for t,lo,la,c,s in (("Weddell Sea",-40,-67.3,"#e3edf4",8.5),("Ross Sea",-172,-71.2,"#e3edf4",8.5),("Amundsen\nSea",-116,-65.6,"#e3edf4",8.5),("Bellingshausen\nSea",-88,-66.8,"#e3edf4",8.5)): a.text(*xy(lo,la),t,ha="center",va="center",style="italic",fontsize=s,color="#3d6480",path_effects=halo(c),zorder=8)
for t,lo,la in (("Antarctic\nPeninsula",-68.5,-72.6),("Ronne\nIce Shelf",-61,-78.6),("Brunt\nIce Shelf",-19,-77.2),("Dronning\nMaud Land",12,-74.8),("Enderby\nLand",50,-70.6),("Amery\nIce Shelf",70,-72.8),("Wilkes Land",117,-71),("Ross\nIce Shelf",-176,-81.4),("Victoria\nLand",156,-73.4)): a.text(*xy(lo,la),t,ha="center",va="center",fontsize=7,color=SEC,path_effects=halo(LAND),zorder=8)
for t,lo,la in (("EAST ANTARCTICA",80,-81),("WEST\nANTARCTICA",-108,-79.5)): a.text(*xy(lo,la),t,ha="center",va="center",fontsize=9,color=INK,zorder=8)
bx=fig.add_axes([.7,.822,.29,.17]); bx.set_xticks([]); bx.set_yticks([]); bx.set_facecolor("white"); [s.set_visible(True) for s in bx.spines.values()]; [s.set_color("#c4ccd2") for s in bx.spines.values()]; bx.set_xlim(0,1); bx.set_ylim(0,1)
bx.annotate("",(.17,.51),(.04,.51),arrowprops=dict(arrowstyle="-|>,head_width=.22,head_length=.42",color=INK,lw=1.2,shrinkA=0,shrinkB=0)); bx.text(.21,.51,"mean direction of the icebergs",fontsize=7,va="center")
bx.plot([.04,.17],[.37]*2,color=RED,lw=3); bx.text(.21,.37,"eastward",fontsize=7,va="center"); bx.plot([.04,.17],[.23]*2,color="#7f8a92",lw=1,ls=(0,(2,2))); bx.text(.21,.23,"shelf edge, too few icebergs",fontsize=7,va="center"); bx.add_patch(plt.Rectangle((.04,.045),.13,.09,fc="white",ec="#7f8a92",lw=.6)); bx.text(.21,.09,"continental shelf, under 1,000 m",fontsize=7,va="center")
r["cbar"](fig,[.715,.947,.26,.011],lab="Speed west along the shelf edge (km per day)"); fig.axes[-1].title.set_fontsize(7); fig.axes[-1].tick_params(labelsize=6.5)
a.set_aspect("equal"); a.set_xlim(*X); a.set_ylim(*Y); a.axis("off"); fig.savefig(V3+"out/fig2_one.png",dpi=250,facecolor="white"); print("wrote")
