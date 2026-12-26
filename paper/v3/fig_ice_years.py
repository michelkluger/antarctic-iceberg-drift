"""Same place, same date, 30 different years: where the pack ice would carry a marker in 90 days."""
import sys; PAPER="paper" in sys.argv      # read before exec: the shared code changes sys.argv
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import sys
from pyproj import Transformer
import matplotlib.patheffects as pe
z=np.load(R+"raw/icemotion.npz"); gx,gy,gdv=z["x"],z["y"],z["day"]; D0,nT=int(gdv[0]),len(gdv); RI=np.load(R+"raw/icemotion_ring.npy",mmap_mode="r"); TL=Transformer.from_crs(3031,"+proj=laea +lat_0=-90 +lon_0=0 +datum=WGS84 +units=km",always_xy=True); hs=lambda p:bat("hs",np.atleast_2d(p).astype(float)); LLm=Transformer.from_crs(4326,3031,always_xy=True)
def ice(p,t):
    X_,Y_=TL.transform(p[0]*1000,p[1]*1000); k=t-D0; i,j=int(round((gy[0]-Y_)/75)),int(round((X_-gx[0])/75)); return np.asarray(RI[k,i,j]).astype(float) if 0<=k<nT and 0<=i<144 and 0<=j<144 else np.full(2,np.nan)
def slope(lon,la0,la1):        # first point at 1,500 m going north from the coast
    for la in np.arange(la0,la1,.02):
        p=np.array(LLm.transform(lon,la))/1000; h=hs(p)[0]
        if h>=1500: return p,la
def go(p0,y,m,n=90):
    t0=(pd.Timestamp(y,m,1)-pd.Timestamp("1976-01-01")).days; p=[p0]; miss=0
    for s in range(n):
        v=ice(p[-1],t0+s+1); miss+=~np.isfinite(v[0]); p.append(p[-1]+np.nan_to_num(v))
    return np.array(p),miss
S0,la=slope(-35.,-77.,-68.); S1,lb=slope(-54.,-73.,-62.); print("start south 35 W",round(la,2),hs(S0)[0].round(),"| west 54 W",round(lb,2),hs(S1)[0].round())
Yr=range(1991,2021); 
for nm,s in (("south",S0),("west",S1)):
    for m in (1,4,7,10):
        q=[(y,*go(s,y,m)) for y in Yr]; q=[u for u in q if u[2]<=20]
        if len(q)<8: print(nm,m,"too few years",len(q)); continue
        e=np.array([u[1][-1] for u in q]); d=np.hypot(*(e-s).T); c=e.mean(0); print(f"{nm} from month {m}: years {len(q)}, distance median {np.median(d):.0f} km, range {d.min():.0f}-{d.max():.0f}, mean path {np.hypot(*(c-s)):.0f} km, spread around it (rms) {np.sqrt((np.hypot(*(e-c).T)**2).mean()):.0f} km, over 2,000 m {np.mean(hs(e)>2000):.0%}")
Q=[(y,*go(S0,y,4)) for y in Yr]; print("missing days",{y:n for y,_,n in Q if n}); Q=[u for u in Q if u[2]<=20]; dd={y:np.hypot(*(p[-1]-S0)) for y,p,_ in Q}; print({y:(round(v),round(hs(p[-1])[0])) for (y,p,_),v in zip(Q,dd.values())}); so=sorted(dd,key=dd.get); far,near=so[-1],so[0]
# 2021-2026: operational product (OSI-405 merged, 48 h, 62.5 km), checked against 2016-2020
import glob,netCDF4,re
NC=R+"raw/icemotion_nrt.npz"
if not os.path.exists(NC):
    F_=sorted(glob.glob(R+"raw/icemotion_nrt/*.nc")); DY=[]; VN=[]
    for q in F_:
        with netCDF4.Dataset(q) as w: xn,yn=np.asarray(w["xc"][:]),np.asarray(w["yc"][:]); VN.append(np.stack([np.ma.filled(w[k][0].astype("f4"),np.nan) for k in ("dX","dY")],-1)/2); DY.append((pd.Timestamp(re.search(r"-(\d{8})1200\.nc",q)[1])-pd.Timestamp("1976-01-01")).days)
    np.savez_compressed(NC,x=xn,y=yn,day=np.array(DY),v=np.array(VN))
zn=np.load(NC); xn,yn,VN=zn["x"],zn["y"],zn["v"]; IXN={int(k):i for i,k in enumerate(zn["day"])}; XN,YN=np.meshgrid(xn,yn)
def ice2(p,t):
    if t not in IXN: return np.full(2,np.nan)
    r=np.hypot(XN-p[0],YN-p[1]); u=VN[IXN[t]][(r>100)&(r<=250)]; u=u[np.isfinite(u[:,0])]; return u.mean(0).astype(float) if len(u)>=3 else np.full(2,np.nan)
def go2(p0,y,m,n=90):
    t0=(pd.Timestamp(y,m,1)-pd.Timestamp("1976-01-01")).days; p=[p0]; miss=0
    for s in range(n): v=ice2(p[-1],t0+s+1); miss+=~np.isfinite(v[0]); p.append(p[-1]+np.nan_to_num(v))
    return np.array(p),miss
old={y:p[-1] for y,p,_ in Q}; ag=[]
for y in range(2016,2027):
    p,ms=go2(S0,y,4); h=hs(p[-1])[0]; ln=f"new product {y}: missing days {ms}, distance {np.hypot(*(p[-1]-S0)):.0f} km, depth at the end {h:.0f} m"
    if y in old: g=np.hypot(*(p[-1]-old[y])); same=(h>2000)==(hs(old[y])[0]>2000); ag.append((g,same)); ln+=f" | old product {np.hypot(*(old[y]-S0)):.0f} km, {hs(old[y])[0]:.0f} m, end points {g:.0f} km apart, same side {same}"
    print(ln)
    if y>2020 and ms<=20: Q.append((y,p,ms))
OKN=sum(s for _,s in ag)>=4 and np.median([g for g,_ in ag])<=75; print("OVERLAP",("PASSES" if OKN else "FAILS"),"median apart",round(np.median([g for g,_ in ag])),"same side",sum(s for _,s in ag),"of",len(ag))
if not OKN: Q=[q for q in Q if q[0]<=2020]
X,Y=(-1600,-840),(1120,1860); W=6.2; Hh=W*(Y[1]-Y[0])/(X[1]-X[0]); T0=.02 if PAPER else .62; fig=plt.figure(figsize=(W,Hh+T0+.35)); a=fig.add_axes([0,.35/(Hh+T0+.35),1,Hh/(Hh+T0+.35)]); a.set_facecolor("#e4edf4"); base(a,X,Y); hl=[pe.withStroke(linewidth=2.2,foreground="white")]; IN="#b0476f"
import matplotlib as mpl; CM=mpl.colors.LinearSegmentedColormap.from_list("yr",["#f6b26b","#e0702a","#a8323e","#4a1030"]); NM=mpl.colors.Normalize(1991,2026)
for y,p,_ in Q: e=p[-1]; c=CM(NM(y)); a.plot([S0[0],e[0]],[S0[1],e[1]],color=c,lw=1.5,ls=(0,(4,1.6)) if y>2020 else "-",zorder=5+(y-1990)/100); a.scatter(*e,s=30,fc=c,ec="white",lw=.7,zorder=8)
km=(X[1]-X[0])/(W*72); E_={y:p[-1] for y,p,_ in Q}; PT=np.array(list(E_.values())); box=[]      # km per point; every year gets the nearest free spot beside its dot
for y in sorted(E_,key=lambda y:(y not in (2016,2026),E_[y][0])):
    b=y in (2016,2026); fs=9 if b else 7.2; w,h=2.35*fs*km,1.0*fs*km; best=None
    for r in (0,3,6,10,15,21,28):
        for ang in (180,0,150,210,30,330,90,270,120,240,60,300):
            u=np.array([np.cos(np.radians(ang)),np.sin(np.radians(ang))]); c=E_[y]+u*(np.array([w,h])/2+(4.5+r)*km); B=(c[0]-w/2,c[0]+w/2,c[1]-h/2,c[1]+h/2)
            if B[0]<X[0]+5 or B[1]>X[1]-5 or B[3]>Y[1]-5: continue
            if any(B[0]<o[1] and B[1]>o[0] and B[2]<o[3] and B[3]>o[2] for o in box): continue
            q=3.2*km
            if ((PT[:,0]>B[0]-q)&(PT[:,0]<B[1]+q)&(PT[:,1]>B[2]-q)&(PT[:,1]<B[3]+q)).any(): continue
            best=(c,B,r); break
        if best: break
    assert best,y; c,B,r=best; box.append(B); a.text(*c,str(y),ha="center",va="center",fontsize=fs,fontweight="bold" if b else "normal",color=INK,path_effects=hl,zorder=9)
    if r>=6: a.plot([E_[y][0],c[0]],[E_[y][1],c[1]],color=SEC,lw=.5,zorder=8.5)
print("labels",len(box),"of",len(Q))
a.scatter(*S0,s=70,fc="white",ec="black",lw=1.5,zorder=10); a.annotate("start on the slope,\n1 April",S0,xytext=(11,-2),textcoords="offset points",fontsize=9,va="center",ha="left",color=INK,path_effects=hl,zorder=10)
a.contour(gX,gY,gH,[2000],colors=INK,linewidths=.9,linestyles=[(0,(5,3))],zorder=4) if "gH" in globals() else None
a.plot([X[0]+40,X[0]+240],[Y[0]+40]*2,color=INK,lw=1.5,zorder=9); a.text(X[0]+140,Y[0]+52,"200 km",ha="center",fontsize=8,zorder=9); a.text(X[1]-15,Y[0]+20,"shallow shelf",ha="right",fontsize=9,style="italic",color=SEC,zorder=9); a.text(X[0]+20,Y[1]-25,"deep Weddell Sea",ha="left",va="top",fontsize=9,style="italic",color=SEC,zorder=9)
if not PAPER:
    fig.text(.012,1-.08/(Hh+T0+.35),"The pack ice goes somewhere else each year",va="top",fontsize=12.5,fontweight="bold",color=INK)
    fig.text(.012,1-.36/(Hh+T0+.35),f"Same place, same date: where the ice went in 90 days, {Q[0][0]}–{Q[-1][0]}, one line per year",va="top",fontsize=9,color=INK)
n=sum(hs(p[-1])[0]>2000 for _,p,_ in Q); FH=Hh+T0+.35; cx=fig.add_axes([.06,.19/FH,.5,.09/FH]); cb=fig.colorbar(mpl.cm.ScalarMappable(NM,CM),cax=cx,orientation="horizontal"); cb.set_ticks([1991,2000,2010,2020,2026]); cb.ax.tick_params(length=0,labelsize=8,pad=2); cb.outline.set_visible(False); fig.legend(handles=[Line2D([],[],color="#4a1030",lw=1.5,ls=(0,(4,1.6)),label="2021–2026, newer ice data")],loc="lower right",bbox_to_anchor=(1,0),fontsize=8,frameon=False)
save(fig,D+("figS2" if PAPER else "ice_years")); print("deep",n,"of",len(Q))
