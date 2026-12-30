"""Four options for Figure 2, real data (10-day moves of moving icebergs, depth and contour direction at the midpoint)."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.spatial import cKDTree; from matplotlib.colors import LinearSegmentedColormap,Normalize; from matplotlib.cm import ScalarMappable
SEA=["#f4f6f7"]*4; ISO="#8b959e"; CM=LinearSegmentedColormap.from_list("sp",["#f3ecae","#d8c55f","#b8b22f","#8ea20b","#5f920c","#32801f","#0f6b2b","#10542c","#193b23"]); NM=Normalize(0,12)
q=rose(); k=np.asarray(q["ok"]&q["big"]); P=np.asarray(q["P"])[k]; V=np.asarray(q["V"])[k]; A=np.asarray(q["A"])[k]; dep=np.asarray(q["dep"])[k]; a_=q["a"][k]; fam=pd.factorize(a_.family)[0]; mon=a_.month.values
west=(V*A).sum(1)/np.maximum(np.hypot(*V.T),1e-9); z=(dep>=1000)&(dep<2000); print("moves",len(P),"families",len(set(fam)),"west share 1-2 km",round(100*(west[z]>.85).mean(),1),"n",z.sum())
X,Y=(-3300,3000),(-2900,3950)
def field(s,step,R_,nmin):                          # mean velocity within R_ km, only where nmin moves of 3 families support it
    gx,gy=np.meshgrid(np.arange(X[0],X[1]+1,step),np.arange(Y[0],Y[1]+1,step)); g=np.c_[gx.ravel(),gy.ravel()]; t=cKDTree(P[s]); W=np.full(g.shape,np.nan); vv,ff,pp=V[s],fam[s],P[s]
    for i,n in enumerate(t.query_ball_point(g,R_)):
        if len(n)>=nmin and len(set(ff[n]))>=3: w=np.exp(-.5*((pp[n]-g[i])**2).sum(1)/(R_/2)**2); W[i]=(w[:,None]*vv[n]).sum(0)/w.sum()
    return gx,gy,W.reshape(gx.shape+(2,))
def speedmap(a,s,step=25,R_=70,nmin=8,arr=6,full=True):
    base(a,X,Y); gx,gy,W=field(s,step,R_,nmin); sp=np.hypot(W[...,0],W[...,1]); hh=H[np.clip(((gy+5000)/10).astype(int),0,1000),np.clip(((gx+5000)/10).astype(int),0,1000)]; land=hh<=0 if (H<0).mean()<.5 else hh>=0
    a.pcolormesh(gx,gy,np.ma.masked_invalid(sp),cmap=CM,norm=NM,shading="nearest",zorder=.5,rasterized=True)
    j=np.s_[::arr,::arr]; w=W[j]; m=np.isfinite(w[...,0]); l=np.hypot(w[...,0],w[...,1])[m]; f_=np.clip(l,2.5,10)/l*21
    a.quiver(gx[j][m],gy[j][m],w[...,0][m]*f_,w[...,1][m]*f_,color=INK,angles="xy",scale_units="xy",scale=1,width=.0032 if full else .005,headwidth=3.8,headlength=4,headaxislength=3.7,zorder=5,path_effects=[matplotlib.patheffects.withStroke(linewidth=1.1,foreground="white")]); return sp
def key(fig,r,lab="Mean drift speed (km per day)"):
    c=fig.add_axes(r); cb=fig.colorbar(ScalarMappable(NM,CM),cax=c,orientation="horizontal",ticks=[0,4,8,12]); cb.ax.set_xticklabels(["0","4","8","12+"]); cb.outline.set_visible(False); cb.ax.tick_params(length=0); c.set_title(lab,fontsize=7,color=SEC,pad=3)
import matplotlib.patheffects
W_,H_=13,14.6; fig=plt.figure(figsize=(W_,H_)); hh_=lambda w: w*(Y[1]-Y[0])/(X[1]-X[0])*W_/H_
al=np.ones(len(P),bool)
def ttl(x,y,t): fig.text(x,y,t,fontsize=12,fontweight="bold",color=INK,va="bottom")
ttl(.02,.975,"A  One map, colour = speed"); a=fig.add_axes([.02,.97-hh_(.45),.45,hh_(.45)]); sp=speedmap(a,al); print("speed percentiles",np.nanpercentile(sp,[10,50,90,97]).round(1)); key(fig,[.3,.535,.14,.008])
ttl(.52,.975,"B  Map + speed by depth"); a=fig.add_axes([.52,.97-hh_(.27),.27,hh_(.27)]); speedmap(a,al,arr=8,full=False); key(fig,[.585,.68,.14,.008])
r=pd.read_csv(OUT+"mid50_contours.csv").iloc[:5]; b=fig.add_axes([.86,.74,.13,.215])
for i,t in enumerate(r.itertuples()): b.barh(i-.17,t.along,.36,color=CM(NM(t.along)),ec=INK,lw=.4); b.plot([t.alo,t.ahi],[i-.17]*2,color=INK,lw=1); b.barh(i+.23,-t.up,.24,color="#8b959e")
b.set_yticks(range(5),DEP); b.invert_yaxis(); b.set_ylabel("Water depth (km)"); b.set_xlabel("km per day"); b.set_xlim(0,7); b.text(6.4,2.62,"along contours",fontsize=6.5,ha="right"); b.text(.5,2.98+.02,"",fontsize=6)
b.legend(handles=[Patch(fc=CM(.5),ec=INK,lw=.4,label="along the contours"),Patch(color="#8b959e",label="across them")],loc="upper center",bbox_to_anchor=(.42,-.2),fontsize=6.5); b.texts[0].remove()
ttl(.02,.475,"C  Each move, colour = direction along the contours"); a=fig.add_axes([.02,.47-hh_(.4),.4,hh_(.4)]); base(a,X,Y); s=dep<3500; o=np.random.default_rng(0).permutation(np.flatnonzero(s)); cl=np.where(west>.707,"#1f77b4",np.where(west<-.707,"#d6409f","#b9c0c6")); d=P[o]-5*V[o]; e=P[o]+5*V[o]
from matplotlib.collections import LineCollection
a.add_collection(LineCollection(np.stack([d,e],1),colors=cl[o],lw=.7,alpha=.65,zorder=4)); sh=[100*(west[s]>.707).mean(),100*(np.abs(west[s])<=.707).mean(),100*(west[s]<-.707).mean()]; print("shares under 3500 m",np.round(sh))
a.legend(handles=[Line2D([],[],color=c,lw=2.4,label=f"{n} ({v:.0f}%)") for c,n,v in (("#1f77b4","west along the contours",sh[0]),("#b9c0c6","across the contours",sh[1]),("#d6409f","east along the contours",sh[2]))],loc="lower left",fontsize=7,frameon=True,framealpha=.9,edgecolor="none")
ttl(.47,.475,"D  Speed by season")
for i,(n,mm) in enumerate((("Dec–Feb",(12,1,2)),("Mar–May",(3,4,5)),("Jun–Aug",(6,7,8)),("Sep–Nov",(9,10,11)))):
    w=.245; a=fig.add_axes([.47+(i%2)*.262,.47-hh_(w)-(i//2)*(hh_(w)+.004),w,hh_(w)]); speedmap(a,np.isin(mon,mm),R_=85,nmin=5,arr=9,full=False); a.text(X[0]+120,Y[1]-120,n,fontsize=9.5,fontweight="bold",va="top",zorder=9,path_effects=HALO)
key(fig,[.655,-.012,.14,.008])
fig.savefig(D+"fig2_options.png",dpi=130,bbox_inches="tight",facecolor="white")
