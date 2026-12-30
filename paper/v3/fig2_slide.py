"""Figure 2 idea: one real iceberg path along the shelf edge, and the same path slid (rotated about the pole) to another part of Antarctica. Illustrates the test in fig2_edge.py. Writes out/fig2_slide.png."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/fig2_one.py",encoding="utf-8").read().split("for b in range(nb):")[0])
from scipy.spatial import cKDTree
g={}; exec(open(V3+"figs.py",encoding="utf-8").read().split("\ndef tracks():")[0],g); f=g["f"]; print("columns",list(f.columns))
T=cKDTree(C2); N=len(C2); W=np.roll(C2,10,0)-np.roll(C2,-10,0); W/=np.hypot(*W.T)[:,None]
rot=lambda d: np.array([[np.cos(np.radians(d)),-np.sin(np.radians(d))],[np.sin(np.radians(d)),np.cos(np.radians(d))]])
def share(p,dist=False):                              # 10-day moves of a daily path within 30 deg of west along the nearest piece of the edge
    q=p[::10]; v=np.diff(q,axis=0); d,i=T.query((q[1:]+q[:-1])/2); return ((v*W[i]).sum(1)>np.cos(np.radians(30))*np.maximum(np.hypot(*v.T),1e-9)).mean()*100,np.median(d),np.percentile(d,90)
cand=[]
for s,u in f.sort_values("day").groupby("seg"):
    u=u.drop_duplicates("day"); day=u.day.values.astype(float); p=u[["x","y"]].values.astype(float)
    if len(p)<60: continue
    p=np.c_[np.interp(np.arange(day[0],day[-1]+1),day,p[:,0]),np.interp(np.arange(day[0],day[-1]+1),day,p[:,1])]; hole=np.zeros(len(p),bool)
    for x in np.flatnonzero(np.diff(day)>5): hole[int(day[x]-day[0]):int(day[x+1]-day[0])]=True
    good=(T.query(p)[0]<=90)&~hole; e=np.flatnonzero(np.diff(np.r_[0,good.astype(int),0]))
    for i0,i1 in zip(e[::2],e[1::2]):
        w=p[i0:i1]
        if len(w)<60 or np.hypot(*(w[-1]-w[0]))<900: continue
        o=share(w)
        for d in (40,80,120,160,200,240,280,320):
            h=share(w@rot(d).T); cand.append((s,i0,len(w),np.hypot(*(w[-1]-w[0])),o[0],h[0],h[1],h[2],d,w))
print("paths",len({c[:2] for c in cand}),"mean share own",np.mean([c[4] for c in cand]).round(1),"slid",np.mean([c[5] for c in cand]).round(1))
ok=[c for c in cand if abs(c[4]-78)<=12 and abs(c[5]-37)<=12]; ok.sort(key=lambda c:c[6]-.05*c[3])
for c in ok[:12]: print(c[0],"days",c[2],"km",round(c[3]),"own",round(c[4]),"slid",round(c[5]),"slid median/90% km from edge",round(c[6]),round(c[7]),"shift",c[8])
c=ok[0]; w=c[9]; w2=w@rot(c[8]).T
HIT,MISS="#0c2f4a","#e07b1a"
a.plot(*np.r_[C2,C2[:1]].T,color="#8fbbd9",lw=5,zorder=4,solid_capstyle="round")
for p,col in ((w,HIT),(w2,MISS)):
    a.plot(*p.T,color="white",lw=4,zorder=6); a.plot(*p.T,color=col,lw=2.2,zorder=7); a.plot(*p[0],"o",ms=6,mfc="white",mec=col,mew=1.6,zorder=8); n=min(12,len(p)-1); a.annotate("",p[-1],p[-1-n],arrowprops=dict(arrowstyle="-|>,head_width=.4,head_length=.7",color=col,lw=2.2,shrinkA=0,shrinkB=0),zorder=8)
nm=c[0].split("/")[0].upper(); assert (nm,c[8])==("D11",320)
def lab(x,y,t,col,ha="center",fs=10,bg="#e3edf4",**k): a.text(x,y,t,color=col,ha=ha,va="center",fontsize=fs,path_effects=halo(bg,3),zorder=9,**k)
lab(330,2620,"Real path of iceberg D11:\nit follows the shelf edge",HIT,fontweight="bold"); lab(980,900,"The same path, moved 40° east:\nit no longer fits",MISS,bg=LAND,fontweight="bold")
lab(-2080,-1500,"edge of the\ncontinental shelf","#3b7ba8",fs=8.5)
for t,lo,la,bg in (("Weddell Sea",-40,-67.3,"#e3edf4"),("Ross Sea",-172,-70.6,"#e3edf4"),("Amundsen\nSea",-108,-67.2,"#e3edf4"),("Bellingshausen\nSea",-84,-65.6,"#e3edf4")): lab(*xy(lo,la),t,"#3d6480",fs=8.5,bg=bg,style="italic")
for t,x,y in (("Antarctic\nPeninsula",-1780,760),("Ross\nIce Shelf",-60,-1060),("WEST\nANTARCTICA",-1080,-330),("EAST ANTARCTICA",900,-250),("Wilkes Land",1800,-960)): lab(x,y,t,SEC,fs=8,bg=LAND)
a.set_aspect("equal"); a.set_xlim(*X); a.set_ylim(*Y); a.axis("off"); fig.savefig(V3+"out/fig2_slide.png",dpi=250,facecolor="white"); print("wrote")
