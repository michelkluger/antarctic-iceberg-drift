"""Chance of stopping and leaving by depth, above a schematic seabed on the same axis. Data: stop_counts.py."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from matplotlib.patches import Polygon,FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap as LC
O_="C:/Users/miche/iceberg-drift/paper/v3/out/"; d=json.load(open(O_+"stop_leave.json")); x=np.arange(6); XL=(-.6,5.6); C1,C2=OBS,"#b0476f"; rng=np.random.default_rng(5)
fig=plt.figure(figsize=(7.09,5.9)); a=fig.add_axes([.095,.5,.89,.475]); s=fig.add_axes([.095,.105,.89,.385])
# chart
for i in x: a.axvline(i,color="#e8edf0",lw=.8,zorder=0)
for k,c in (("stop",C1),("leave",C2)):
    r=np.array(d[k])[:,:3]; a.fill_between(x,r[:,1],r[:,2],color=c,alpha=.13,lw=0,zorder=2); a.plot(x,r[:,0],color=c,lw=2.6,zorder=4,solid_capstyle="round",solid_joinstyle="round"); a.plot(x,r[:,0],"o",ms=7.5,color=c,mec="white",mew=1.5,zorder=5)
    for i in (0,5): v=r[i,0]; a.text(x[i]+(-.13 if i==0 else .13),v,f"{v:.0f}%" if v>=1 else f"{v:.1f}%",ha="right" if i==0 else "left",va="center",fontsize=10,color=c,fontweight="bold")
a.text(1.12,6.7,"Moving icebergs that stop",fontsize=10,fontweight="bold",color=C1); a.text(1.12,.86,"Stopped icebergs that leave",fontsize=10,fontweight="bold",color=C2)
a.set_yscale("log"); a.set_ylim(.22,16); a.set_xlim(*XL); a.set_yticks([.3,1,3,10]); a.set_yticklabels(["0.3%","1%","3%","10%"]); a.minorticks_off(); a.grid(axis="y",color="#e8edf0"); a.set_xticks([]); a.tick_params(axis="y",length=0); [q.set_visible(False) for q in a.spines.values()]; a.set_ylabel("Chance per day")
# scene, depth on a square-root scale
y_=lambda z:-np.sqrt(np.maximum(z,0)); BT=y_(3900); TOP=11; xs=np.linspace(*XL,900); bed=np.interp(xs,[-.6,0,1,2,3,4,5,5.6],[120,165,300,500,800,1500,2700,3200]); k=np.hanning(151); bed=np.convolve(np.pad(bed,75,mode="edge"),k/k.sum(),"valid")
NZ=lambda sd,n=61: np.convolve(np.random.default_rng(sd).normal(0,1,899+n),np.hanning(n)/np.sqrt((np.hanning(n)**2).sum()),"valid"); nz=NZ(5); by=y_(bed)+.42*nz
s.set_xlim(*XL); s.set_ylim(BT,TOP); s.imshow(np.linspace(0,1,256)[:,None],extent=(*XL,BT,0),origin="upper",aspect="auto",cmap=LC.from_list("w",["#dceef6","#a5cbe0","#5f97b9","#3a7299"]),zorder=1)
for off,c in ((0,"#8c7f6a"),(-.9,"#a3967f"),(-3.2,"#b3a78f"),(-7.5,"#c0b59f"),(-14,"#cbc1ad")): s.fill_between(xs,BT,np.maximum(by+off+(0 if off==0 else .4*NZ(int(20-10*off),121)),BT),color=c,lw=0,zorder=2)
s.plot(XL,[0,0],color="#4f86a8",lw=1,zorder=3)
def berg(c,w,dr,seat):
    u=np.linspace(-1,1,160); sm=lambda n,am: am*np.convolve(rng.normal(0,1,160+n),np.hanning(n)/np.sqrt((np.hanning(n)**2).sum()),"valid")[:160]
    top=4.7+sm(41,.22); X_=c+w*u; base_=np.interp(X_,xs,by); bot=y_(dr)+sm(31,.5)-1.3*np.cos(u*1.35)+1.3; bot=np.maximum(bot,base_+.02) if seat else bot
    ed=lambda side: c+side*w*(1-.05*np.linspace(0,1,24)**1.5)+np.cumsum(rng.normal(0,.0035,24)); yr_=np.linspace(0,bot[-1],24); yl_=np.linspace(0,bot[0],24); R_=ed(1); L_=ed(-1); xb=np.linspace(R_[-1],L_[-1],160)
    s.add_patch(Polygon(np.c_[np.r_[R_,xb,L_[::-1]],np.r_[yr_,bot[::-1],yl_[::-1]]],closed=True,fc="#f1f8fb",ec="#3d5a6c",lw=.9,alpha=.96,zorder=5)); s.add_patch(Polygon(np.c_[np.r_[X_,X_[::-1]],np.r_[top,np.zeros(160)]],closed=True,fc="white",ec="#3d5a6c",lw=.9,zorder=5.1))
    for q in (.22,.45,.7): m=slice(12,148); s.plot(xb[m],(bot[::-1]*q+sm(31,.12))[m],color="#cfe2ec",lw=.7,zorder=5.2)
    s.plot([L_[0],R_[0]],[0,0],color="#4f86a8",lw=1,zorder=5.3)
berg(.5,.52,235,True); berg(4.05,.52,235,False); s.add_patch(FancyArrowPatch((4.68,-6.5),(5.3,-6.5),arrowstyle="-|>,head_length=5,head_width=3",lw=1.8,color="white",zorder=6))
s.text(.5,y_(960),"rests on the seabed",ha="center",va="center",fontsize=9,color="#3b3427",fontweight="bold",zorder=7); s.text(4.05,y_(620),"floats free",ha="center",va="center",fontsize=9,color="white",fontweight="bold",zorder=7)
for i,n in enumerate(np.array(d["stop"])[:,3]): s.text(i,y_(3350),f"{int(n)} stops",ha="center",va="center",fontsize=7.5,color="#4a4234",zorder=7)
s.set_yticks([y_(z) for z in (0,500,1000,2000,3000)]); s.set_yticklabels(["0 m","500","1,000","2,000","3,000"]); s.tick_params(axis="both",length=0); s.set_ylabel("Depth"); [q.set_visible(False) for q in s.spines.values()]
s.set_xticks(x); s.set_xticklabels(["under 200","200–400","400–600","600–1,000","1,000–2,000","over 2,000"],fontsize=8.5); s.set_xlabel("Water depth (m)",fontsize=9.5,labelpad=5); fig.align_ylabels([a,s])
fig.savefig(O_+"underwater_mockup.png",dpi=230); print("ok")
