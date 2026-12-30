"""Mockups, Figures 2 and 3: three options each, real data. Writes only fig2_mock_*.png and fig3_mock_*.png."""
src=open("C:/Users/miche/iceberg-drift/paper/v3/fig_straight.py",encoding="utf-8").read().split("H_=4.1;")[0].replace('Q.to_csv(D+"straight_speed.csv",index=False)','')
exec(src)
from matplotlib.colors import Normalize,ListedColormap
from matplotlib.cm import ScalarMappable
import matplotlib.patheffects as pe
from scipy import ndimage as nd
z=np.load(R+"raw/bathy/map_depth_2500m.npz")
RAMP=LSC.from_list("sp",["#c6dcec","#8fbbd9","#1f77b4","#0c3a5a","#06192b"]); NM=Normalize(0,10); RED="#c0392b"; NOD="#e4e6e8"
spd=np.hypot(*V.T); X,Y=(-2950,3000),(-2450,3000)
def out(fig,n): fig.savefig(D+n+".png",dpi=200,facecolor=fig.get_facecolor()); plt.close(fig); print("wrote",n)
def cbar(fig,box,cm_=RAMP,nm=NM,ticks=(0,2,4,6,8,10),lab="Mean drift speed (km per day)",c_=INK):
    c=fig.add_axes(box); q=fig.colorbar(ScalarMappable(nm,cm_),cax=c,orientation="horizontal",ticks=list(ticks)); q.ax.set_xticklabels([str(t).replace("-","−")+("+" if t==ticks[-1] else "") for t in ticks],color=c_); q.outline.set_visible(False); q.ax.tick_params(length=0); c.set_title(lab,fontsize=8,color=c_,pad=4)
def ground(a,land=LAND,coast=COAST,iso=ISO,lines=True):
    x_=z["ax"]; i=(x_>=X[0]-20)&(x_<=X[1]+20); j=(x_>=Y[0]-20)&(x_<=Y[1]+20); n=np.ix_(j,i); l_=z["land"][n].astype(float)
    if lines: a.contour(x_[i],x_[j],z["d1000"][n],[1000],colors=iso,linewidths=.8,zorder=2)
    a.contourf(x_[i],x_[j],l_,[.5,2],colors=[land],zorder=3); a.contour(x_[i],x_[j],l_,[.5],colors=coast,linewidths=.4,zorder=3.1)
    a.set_aspect("equal"); a.set_xlim(*X); a.set_ylim(*Y); a.axis("off")
def places(a,c_,bg):
    for t_,x,y in (("Weddell\nSea",-1050,1900),("Ross\nSea",-450,-2250),("Amundsen\nSea",-2250,-900),("EAST\nANTARCTICA",1000,250),("WEST\nANTARCTICA",-850,-350)): a.text(x,y,t_,color=c_,ha="center",va="center",style="italic",fontsize=8,zorder=8,path_effects=[pe.withStroke(linewidth=2,foreground=bg)])
sz=(TWO,TWO*(Y[1]-Y[0])/(X[1]-X[0]))
# lane numbers: 100 km pieces of the 1,000 m line, moves within 50 km of it
SP=flat(P)[0]; ln=100.; nb=int(L//ln); near=k&(np.abs(D_)<=50); piece=np.minimum((SP//ln).astype(int),nb-1); mv=np.full(nb,np.nan); nf=np.zeros(nb,int)
for b_ in range(nb):
    j=np.flatnonzero(near&(np.abs((SP-(b_+.5)*ln+L/2)%L-L/2)<=100)); nf[b_]=len(set(fam[j]))
    if nf[b_]>=3: mv[b_]=al[j].mean()
ok=np.isfinite(mv); print("LANE pieces",nb,"with 3+ families",ok.sum(),"westward",int((mv[ok]>0).sum()),"share of covered",round((mv[ok]>0).mean(),2),"share of whole line",round((mv[ok]>0).sum()/nb,2),"over 3 km/day",round((mv[ok]>3).mean(),2),"quantiles",np.percentile(mv[ok],[10,50,90]).round(1))
for lon in range(-180,180,30): b_=int(s[np.argmin(np.abs((lonC-lon+180)%360-180))]//ln)%nb; print(" lon",lon,"speed",np.round(mv[b_],1),"families",nf[b_])
# 2A: cleaned map
st=25; gx,gy=np.meshgrid(np.arange(X[0],X[1]+1,st),np.arange(Y[0],Y[1]+1,st)); g=np.c_[gx.ravel(),gy.ravel()]; t=cKDTree(P); W=np.full(g.shape,np.nan); NF=np.zeros(len(g),int)
for i,n in enumerate(t.query_ball_point(g,120)):
    NF[i]=len(set(fam[n]))
    if n: w=np.exp(-.5*((P[n]-g[i])**2).sum(1)/50**2); W[i]=(w[:,None]*V[n]).sum(0)/w.sum()
dd=t.query(g)[0].reshape(gx.shape)<=80; good=dd&(NF.reshape(gx.shape)>=3); W=W.reshape(gx.shape+(2,)); sp=np.hypot(W[...,0],W[...,1]); ext=(X[0]-12.5,gx.max()+12.5,Y[0]-12.5,gy.max()+12.5)
fig=plt.figure(figsize=sz); a=fig.add_axes([0,0,1,1]); ground(a,iso=INK)
a.imshow(np.where(dd&~good,1.,np.nan),origin="lower",extent=ext,cmap=ListedColormap([NOD]),zorder=1,interpolation="nearest"); a.imshow(np.where(good,sp,np.nan),origin="lower",extent=ext,cmap=RAMP,norm=NM,zorder=1.1,interpolation="nearest")
q=np.s_[4::9,4::9]; r_=tree.query(g)[0].reshape(gx.shape); landg=z["land"][np.clip(((gy-z["ax"][0])/2.5).round().astype(int),0,len(z["ax"])-1),np.clip(((gx-z["ax"][0])/2.5).round().astype(int),0,len(z["ax"])-1)]
kk=(good&~landg)[q]; w=W[q][kk]; l=np.hypot(*w.T); f_=np.clip(l,3,10)/l*26; a.quiver(gx[q][kk],gy[q][kk],w[:,0]*f_,w[:,1]*f_,color="white",angles="xy",scale_units="xy",scale=1,pivot="mid",width=.003,headwidth=4.4,headlength=4.2,headaxislength=3.6,minlength=0,zorder=5,path_effects=[pe.withStroke(linewidth=1.5,foreground=INK)])
places(a,SEC,"white"); cbar(fig,[.69,.94,.27,.014]); fig.text(.69,.885,"■",color=NOD,fontsize=11,va="center"); fig.text(.72,.885,"1 or 2 iceberg families",fontsize=7.5,va="center"); fig.add_artist(Line2D([.69,.712],[.86]*2,color=INK,lw=2.5,ls="-")); fig.text(.72,.86,"1,000 m water depth",fontsize=7.5,va="center"); out(fig,"fig2_mock_A")
# 2B: the lane as a ribbon
fig=plt.figure(figsize=sz); a=fig.add_axes([0,0,1,1]); ground(a,lines=False); C2=gaussian_filter1d(C,15,axis=0,mode="wrap"); i0=np.arange(nb)
for b_ in range(nb):
    i=np.arange(int(b_*ln/2),int((b_+1)*ln/2)+2)%len(C); v=mv[b_]
    if np.isnan(v): a.plot(*C2[i].T,color="#b9bfc4",lw=1,ls=(0,(2,2)),zorder=4); continue
    a.plot(*C2[i].T,color=RAMP(NM(v)) if v>0 else RED,lw=2+1.1*min(abs(v),10),solid_capstyle="butt",zorder=4+min(abs(v),10)/100)
for b_ in range(3,nb,8):
    if np.isfinite(mv[b_]) and abs(mv[b_])>1:
        c0=int((b_+.5)*ln/2); p0,p1=C2[(c0+25)%len(C)],C2[(c0-25)%len(C)]
        if mv[b_]<0: p0,p1=p1,p0
        t_=(p0+p1)/2; n_=t_/np.hypot(*t_)*150; u=(p1-p0)/np.hypot(*(p1-p0))*130; a.annotate("",t_+n_+u,t_+n_-u,arrowprops=dict(arrowstyle="-|>",color=INK,lw=1.3),zorder=7)
places(a,SEC,"white"); cbar(fig,[.69,.94,.27,.014],lab="Westward speed at the shelf edge (km/day)"); fig.add_artist(Line2D([.69,.712],[.885]*2,color=RED,lw=2.5,ls="-")); fig.text(.72,.885,"eastward",fontsize=7.5,va="center"); fig.add_artist(Line2D([.69,.712],[.86]*2,color="#8a9298",lw=1,ls=(0,(2,2)))); fig.text(.72,.86,"under 3 iceberg families",fontsize=7.5,va="center"); out(fig,"fig2_mock_B")
# 2C: every real move, coloured by speed
rg=np.random.default_rng(0).permutation(len(P)); SG=np.stack([P0,P0+10*V],1)[rg]
fig=plt.figure(figsize=sz); a=fig.add_axes([0,0,1,1]); ground(a,iso="#c9d3d9"); a.add_collection(LineCollection(SG,colors=RAMP(NM(spd[rg])),lw=.8,alpha=.7,capstyle="round",zorder=2.5)); places(a,SEC,"white"); cbar(fig,[.69,.94,.27,.014],lab="Speed of each 10-day move (km per day)"); out(fig,"fig2_mock_C")
# figure 3
S1,Y1_=flat(P0); S2,Y2_=flat(P0+10*V); XL=(500,L-500); LO,HI=-250,250
def strip(fig,box):
    a=fig.add_axes(box); a.fill_between(sb+25,co,-900,color="#e5e2db",lw=0,zorder=3); a.axhline(0,color=INK,lw=1,zorder=4); a.set_xlim(*XL); a.set_ylim(LO,HI)
    tk=[(-30,"30° W"),(0,"0°"),(60,"60° E"),(120,"120° E"),(180,"180°"),(-120,"120° W"),(-75,"75° W")]; a.set_xticks([s[np.argmin(np.abs((lonC-q+180)%360-180))] for q,_ in tk],[t for _,t in tk]); a.set_xlabel("Position along the shelf edge"); a.set_ylabel("Distance from the 1,000 m line (km)"); a.text(s[np.argmin(np.abs(lonC-25))],-150,"land",ha="center",fontsize=8,style="italic",color=SEC,zorder=5)
    for lon,t in ((-35,"Weddell Sea"),(70,"East Antarctica"),(-175,"Ross Sea"),(-110,"Amundsen Sea")): a.text(s[np.argmin(np.abs((lonC-lon+180)%360-180))],HI+8,t,ha="center",fontsize=7,style="italic",color=SEC)
    return a
def prof(b):
    b.axhline(0,color=INK,lw=1,zorder=2); b.axvline(0,color=RULE,lw=.8)
    b.fill_betweenx(Q.dist,Q.alo,Q.ahi,color=OBS,alpha=.2,lw=0); b.plot(Q.along,Q.dist,color=OBS,lw=1.8)
    for d_ in (0,-50): v=Q.along[Q.dist==d_].iloc[0]; b.plot(v,d_,"o",color=OBS,ms=5,mec="white",zorder=5); b.annotate(f"{v:.1f}",(v,d_),xytext=(9,-9),textcoords="offset points",fontsize=9,weight="bold",va="center")
    b.set_ylim(LO,HI); b.set_xlim(-.3,7.5); b.tick_params(labelleft=False); b.set_xlabel("Mean westward speed\n(km per day)")
fig=plt.figure(figsize=(TWO,4.3)); a=strip(fig,[.085,.28,.64,.62]); j=np.flatnonzero((np.abs(S2-S1)<250)&(np.abs(Y1_)<400)&(np.abs(Y2_)<400)); j=j[np.random.default_rng(0).permutation(len(j))]; a.add_collection(LineCollection(np.stack([np.c_[S1[j],Y1_[j]],np.c_[S2[j],Y2_[j]]],1),colors=RAMP(NM(spd[j])),lw=.7,alpha=.7,zorder=2)); prof(fig.add_axes([.755,.28,.225,.62])); cbar(fig,[.255,.075,.3,.018],lab="Speed of each 10-day move (km per day)"); out(fig,"fig3_mock_A")
bx,by=200.,25.; ex=np.arange(0,L+bx,bx); ey=np.arange(-250,251,by); Z=np.full((len(ey)-1,len(ex)-1),np.nan); ii=np.digitize(SP,ex)-1; jj=np.digitize(D_,ey)-1
for u in range(len(ex)-1):
    for v in range(len(ey)-1):
        n=np.flatnonzero(k&(ii==u)&(jj==v))
        if len(set(fam[n]))>=3: Z[v,u]=al[n].mean()
print("HEAT cells",np.isfinite(Z).sum(),"westward",round((Z[np.isfinite(Z)]>0).mean(),2))
fig=plt.figure(figsize=(TWO,4.3)); a=strip(fig,[.085,.28,.64,.62]); a.set_facecolor("#f1f2f3"); DV=LSC.from_list("dv",["#c0392b","#e9b8b2","#e6e6e6","#8fbbd9","#1f77b4","#0c3a5a"]); DV=LSC.from_list("dv",[(0,"#c0392b"),(.5,"#e6e6e6"),(.75,"#4f97c7"),(1,"#0c3a5a")]); a.pcolormesh(ex,ey,Z,cmap=DV,norm=Normalize(-10,10),zorder=2); prof(fig.add_axes([.755,.28,.225,.62])); cbar(fig,[.255,.075,.3,.018],DV,Normalize(-10,10),(-10,-5,0,5,10),"Mean speed: eastward (−), westward (+), km per day"); out(fig,"fig3_mock_B")
# 3C: speed above a mean cross-section of the seabed
x_=z["ax"][::4]; gx3,gy3=np.meshgrid(x_,x_); hh=z["d"][::4,::4]; ld=z["land"][::4,::4]; p3=np.c_[gx3.ravel(),gy3.ravel()]; r3=tree.query(p3)[0]; m3=(r3<290)&~ld.ravel()&np.isfinite(hh.ravel()); d3=flat(p3[m3])[1]; h3=hh.ravel()[m3]; e3=np.arange(-275,276,10); md=np.array([np.percentile(h3[(d3>=u)&(d3<u+10)],[25,50,75]) for u in e3[:-1]]); xc=e3[:-1]+5; print("DEPTH median at -50,0,50,100",[md[np.argmin(np.abs(xc-u)),1].round() for u in (-50,0,50,100)])
fig=plt.figure(figsize=(TWO,4.4)); a=fig.add_axes([.09,.46,.88,.47]); b=fig.add_axes([.09,.11,.88,.3],sharex=a)
a.fill_between(Q.dist,Q.alo,Q.ahi,color=OBS,alpha=.2,lw=0); a.plot(Q.dist,Q.along,color=OBS,lw=2); a.fill_between(Q.dist,Q.clo,Q.chi,color=CTL,alpha=.2,lw=0); a.plot(Q.dist,Q.across,color=CTL,lw=1.6); a.text(135,3.75,"along the shelf edge, westward",fontsize=8); a.text(-240,.62-.35,"",fontsize=8); a.text(30,.62,"across it, seaward",fontsize=8,color=INK)
for d_,dx in ((0,-14),(-50,-14)): v=Q.along[Q.dist==d_].iloc[0]; a.plot(d_,v,"o",color=OBS,ms=6,mec="white",zorder=5); a.annotate(f"{v:.1f}",(d_,v),xytext=(dx,8),textcoords="offset points",fontsize=11,weight="bold",ha="center")
a.set_ylim(-.3,7); a.set_ylabel("Mean speed (km per day)"); a.tick_params(labelbottom=False); a.grid(axis="y")
b.fill_between(xc,0,md[:,1],color="#d9e8f1",lw=0); b.fill_between(xc,md[:,1],4500,color="#cfc9bd",lw=0); b.plot(xc,md[:,1],color=INK,lw=1); b.set_ylim(4500,0); b.set_ylabel("Water depth (m)"); b.set_xlabel("Distance from the 1,000 m line (km)"); b.set_xlim(-250,250); b.text(-240,3900,"towards the coast",fontsize=8); b.text(240,700,"open ocean",fontsize=8,ha="right"); [q_.axvline(0,color=INK,lw=.8,ls=(0,(3,3)),zorder=1) for q_ in (a,b)]; out(fig,"fig3_mock_C")
