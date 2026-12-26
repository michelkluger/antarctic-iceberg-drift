"""Mockup, Figure 1: all tracks on one map, coloured by 10-day speed, with the three regimes of the paper labelled."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
X,Y=(-4150,3950),(-3000,3700); H_=TWO*(Y[1]-Y[0])/(X[1]-X[0])*.985+.36; fig=plt.figure(figsize=(TWO,H_)); hh=TWO*.99*(Y[1]-Y[0])/(X[1]-X[0])/H_; a=fig.add_axes([.005,.995-hh,.99,hh]); base(a,X,Y); graticule(a,*X,*Y)
a.add_patch(plt.Rectangle((X[0],Y[0]),X[1]-X[0],Y[1]-Y[0],fc="white",ec="none",alpha=.55,zorder=.9))      # paler sea, so that the tracks stand out
cm=LinearSegmentedColormap.from_list("s",["#8fbfe0","#3f8fc8","#165a94","#062a4f"]); nm=BoundaryNorm([0,2,4,7,30],cm.N); S=[];V=[]
for _,q in f.sort_values("day").groupby("seg"):
    d,p=q.day.values,q[["x","y"]].values.astype(float); k=np.searchsorted(d,d+10); ok=k<len(d); ok[ok]&=(d[k[ok]]-d[ok])==10
    for i in np.flatnonzero(ok)[::5]:
        w=p[i:k[i]+1]
        if np.diff(d[i:k[i]+1]).max()<=5: S.append(w[:6] if len(w)>6 else w); V.append(np.hypot(*(p[k[i]]-p[i]))/10)
V=np.array(V); o=np.random.default_rng(0).permutation(len(S)); print("pieces",len(S),"speed quartiles",np.percentile(V,[25,50,75,95]).round(1))
a.add_collection(LineCollection([S[i] for i in o],array=V[o],cmap=cm,norm=nm,linewidths=.75,alpha=.75,capstyle="round",zorder=3))
def note(n,h,t,x,y,px,py,ha):
    a.plot([x,px],[y,py],color=INK,lw=.8,zorder=6); a.plot(px,py,"o",ms=3.6,color=INK,mec="white",mew=.7,zorder=7)
    dx=60 if ha=="left" else -60; a.text(x+dx,y+20,h,ha=ha,va="bottom",fontsize=9.5,fontweight="bold",color=INK,path_effects=HALO,zorder=8); a.text(x+dx,y-20,t,ha=ha,va="top",fontsize=7.3,color=INK,linespacing=1.25,path_effects=HALO,zorder=8)
note(1,"Stuck","in shallow water, 45% stop\nwithin a month",-1130,640,-1720,1130,"left")
note(2,"Steered","along the slope,\n5.8 km per day",1130,960,2262,1330,"right")
note(3,"Adrift","north of 60° S, away from ice\nand slope: hardest to forecast",-640,3180,-1750,3120,"left")
a.text(560,-330,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=8)
for t,x,y in (("Weddell Sea",-560,2330),("Ross Sea",-1150,-2560),("Amundsen Sea",-3100,-900)): a.text(x,y,t,color=SEC,ha="center",va="center",style="italic",fontsize=7,path_effects=HALO,zorder=6)
fig.legend(handles=[Line2D([],[],color=cm(nm(v)),lw=2.6,label=l) for v,l in ((1,"under 2"),(3,"2–4"),(5,"4–7"),(9,"over 7 km per day"))]+[Line2D([],[],color=ISO,lw=.9,label="1,000 and 2,000 m deep")],loc="lower center",bbox_to_anchor=(.5,.0),ncol=5,handlelength=1.6,columnspacing=1.6,handletextpad=.5)
save(fig,D+"fig1_mockup")
