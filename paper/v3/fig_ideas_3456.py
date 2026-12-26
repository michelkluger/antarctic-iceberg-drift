exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from matplotlib.colors import LinearSegmentedColormap as LC
from matplotlib.patches import Rectangle,Circle
import glob
DK="#174a75"; PL="#8dbbd9"; RR="C:/Users/miche/iceberg-drift/"
F_=pd.read_parquet(RR+"out/forces/fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); F_["seg"]=F_.seg.astype(str); r=pd.read_parquet("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/stops.parquet"); on=np.zeros(len(F_),bool); ix=F_.groupby("seg").indices
for w in r.itertuples(): k=ix[w.seg]; dd=F_.day.values[k]; on[k[(dd>=w.beg)&(dd<=w.end)]]=True
F_["on"]=on; F_["b"]=F_.seg.str.split("/").str[0].str.lower(); T=F_[dates(F_.day.values).year<=2019].copy(); r["b"]=r.seg.str.split("/").str[0]
def new(w,h,t,sub): f=plt.figure(figsize=(w,h)); f.text(.03,1-.28/h,t,fontsize=13,fontweight="bold",color=INK,va="center"); f.text(.03,1-.53/h,sub,fontsize=9,color=SEC,va="center"); return f
def out(f,n): f.savefig(RR+f"paper/v3/out/idea_{n}.png",dpi=200); plt.close(f)
# 3
f=new(7.2,6.6,"The trap","East Antarctica: icebergs stream past along the shelf edge while others stay for years"); a=f.add_axes([.03,.03,.94,.86]); cx,cy,hy=2745,-310,185; hx=hy*(.94*7.2)/(.86*6.6)
j=(ax_>cy-300)&(ax_<cy+300); i=(ax_>cx-420)&(ax_<cx+420); hh=G["h"][np.ix_(j,i)]; lv=[0,250,500,1000,2000,3000,9e3]; cs=["#eef5f8","#dcebf2","#c5deea","#a4cade","#80b1cd","#5f97b9"]; a.contourf(ax_[i],ax_[j],hh,[-9e3,0],colors=[LAND]); a.contourf(ax_[i],ax_[j],hh,lv,colors=cs); a.contour(ax_[i],ax_[j],hh,[0],colors=COAST,linewidths=.8)
q=T[(abs(T.x-cx)<hx+60)&(abs(T.y-cy)<hy+60)]; nb=0
for sg,v in q.groupby("seg"):
    X_=v.x.rolling(5,center=True,min_periods=1).median().values; Y_=v.y.rolling(5,center=True,min_periods=1).median().values
    if np.hypot(np.ptp(X_),np.ptp(Y_))<60: continue
    nb+=1; h_=np.flatnonzero(np.diff(v.day)>5)+1; a.plot(np.insert(X_,h_,np.nan),np.insert(Y_,h_,np.nan),color="white",lw=1.0,alpha=.8,zorder=3)
w=r[(r.dur>=30)&(abs(r.x-cx)<hx*.97)&(abs(r.y-cy)<hy*.97)]; g=w.groupby("b").apply(lambda v:pd.Series(dict(x=np.average(v.x,weights=v.dur),y=np.average(v.y,weights=v.dur),dur=v.dur.sum(),h=np.average(v.h,weights=v.dur)))).sort_values("dur",ascending=False); print("trap tracks",nb,"stuck bergs",len(g)); print(g.head(12).round(1).to_string())
sz=lambda d:d*.42; a.scatter(g.x,g.y,s=sz(g.dur),color=DK,alpha=.62,ec="white",lw=1,zorder=5)
R_=0
for nm,v in g.head(5).sort_values("y",ascending=False).iterrows(): yy=cy+hy*(.62-.15*R_); R_+=1; a.annotate(f"{nm}  {v.dur/365.25:.1f} years",(v.x,v.y),xytext=(cx+hx*.52,yy),fontsize=9.5,fontweight="bold",color=INK,va="center",arrowprops=dict(arrowstyle="-",color=INK,lw=.7,shrinkB=0),zorder=8)
for k,(d_,l) in enumerate(((365,"1 year stuck"),(1826,"5 years"))): a.scatter([cx-hx*.9],[cy-hy*(.66+.16*k)],s=sz(d_),color=DK,alpha=.62,ec="white",zorder=7); a.text(cx-hx*.8,cy-hy*(.66+.16*k),l,fontsize=8.5,va="center",zorder=7)
a.plot([cx-hx*.95,cx-hx*.95+100],[cy-hy*.95]*2,color=INK,lw=2); a.text(cx-hx*.95+108,cy-hy*.95,"100 km",fontsize=8.5,va="center"); a.set_xlim(cx-hx,cx+hx); a.set_ylim(cy-hy,cy+hy); a.set_xticks([]); a.set_yticks([])
ca=f.add_axes([.6,.075,.34,.02],zorder=9); [ca.add_patch(Rectangle((k,0),1,1,color=c)) for k,c in enumerate(cs)]; ca.set_xlim(0,6); ca.set_ylim(0,1); ca.set_yticks([]); ca.set_xticks(range(1,6)); ca.set_xticklabels(["250","500","1,000","2,000","3,000"],fontsize=7.5); ca.set_title("Seabed depth (m)",fontsize=8,color=INK,pad=3); ca.tick_params(length=0)
n_=f.add_axes([.035,.68,.2,.2],zorder=9); n_.contourf(ax_[::4],ax_[::4],G["h"][::4,::4],[-9e3,0],colors=["#b9b2a6"]); n_.set_xlim(-3100,3100); n_.set_ylim(-3000,3000); n_.set_aspect("equal"); n_.axis("off"); n_.add_patch(Rectangle((cx-hx,cy-hy),2*hx,2*hy,fc="none",ec="#c0392b",lw=1.6)); out(f,3)
# 4
f=new(7.2,7.4,"Life calendar","one row per iceberg: dark = stuck, pale = drifting, white = no position"); a=f.add_axes([.085,.06,.885,.84]); L=T.groupby("b").day.agg(["min","max","size"]); L=L[(L["size"]>900)&(dates(L["min"].values).year>=1998)].sort_values("min"); N_=pd.read_parquet("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/nic.parquet"); g0=T[T.day<12500].day.max(); g1=T[T.day>12500].day.min(); print("gap",dates(int(g0)),dates(int(g1)))
from matplotlib.collections import PolyCollection
def bars(D,O,k,half,al=1):
    s=np.r_[0,np.flatnonzero((np.diff(D)>half*2+3)|(np.diff(O.astype(int))!=0))+1,len(D)]
    for u,v in zip(s,s[1:]): a.add_patch(Rectangle((matplotlib.dates.date2num(dates(int(D[u]))-pd.Timedelta(days=half)),-k-.41),D[v-1]-D[u]+2*half,.82,color=DK if O[u] else PL,lw=0,alpha=al))
nf=0
for k,(b_,z) in enumerate(L.iterrows()):
    v=T[T.b==b_].drop_duplicates("day").sort_values("day"); bars(v.day.values,v.on.values,k,1.5)
    q=N_[(N_.b==b_)&(N_.day>g0)&(N_.day<g1)&N_.on.notna()].drop_duplicates("day"); nf+=len(q)>0
    if len(q): bars(q.day.values,q.on.values==1,k,10)
    if k==0 or b_ in ("a23a","b15a","c19a","d15a","b31","c28b","b30","a43a","b22a","c15","b09b","d28"): a.text(matplotlib.dates.date2num(dates(int(max(z["max"],0))))+60,-k,b_.upper()[:1]+b_[1:],fontsize=6.6,va="center",color=SEC)
print("rows",len(L),"filled",nf); x0,x1=(matplotlib.dates.date2num(dates(int(q))) for q in (g0,g1)); a.axvspan(x0,x1,color="#f3e9d2",lw=0,zorder=0); a.text((x0+x1)/2,1.4,"weekly positions only",ha="center",va="bottom",fontsize=8,color="#7a6426"); a.xaxis_date(); a.set_xlim(matplotlib.dates.date2num(pd.Timestamp("1998-01-01")),matplotlib.dates.date2num(pd.Timestamp("2021-01-01"))); a.set_ylim(-len(L)+.3,3.6); a.set_yticks([]); a.set_ylabel(f"{len(L)} icebergs, in order of first appearance",fontsize=9); [a.spines[q].set_visible(False) for q in ("left","top","right")]; out(f,4)
# 5
C_=json.load(open(RR+"out/forces/stopgo/radar_cases.json")); K_=json.load(open(RR+"raw/radar_chips/key.json")); f=new(7.2,8.5,"Seen from space","Radar images before and after a departure recorded in the tracks (each 120 km wide)")
for rw,(n,h1,c) in enumerate(((103,"Real departure: B09i",OBS),(42,"False departure: B40","#b0476f"))):
    k=next(q for q in K_ if q["n"]==n); s=next(q for q in C_ if q["name"]==k["name"] and q["t0"]==k["t0"]); y0=.495-rw*.462; f.text(.03,y0+.408,h1,fontsize=11.5,fontweight="bold",color=c,va="center"); f.text(.38,y0+.408,"the iceberg really left" if rw==0 else "recorded as gone, but still there",fontsize=9.5,color=SEC,va="center")
    for m,(im,t) in enumerate(((s["before_img"],k["tb"]),(s["old_after"],k["ta"]))):
        e=next(q for q in im if q[0]==t); p=RR+f"raw/radar_chips/{e[1]}_{s['rest'][0]:.0f}_{s['rest'][1]:.0f}.npy"; v=np.load(p); g=np.log(np.maximum(v,1)); lo,hi=np.nanpercentile(g,[2,99.5]); a=f.add_axes([.03+m*.475,y0,.465,.465*7.2/8.5]); a.imshow(np.clip((g-lo)/(hi-lo),0,1),cmap="gray",extent=(-60,60,-60,60)); a.add_patch(Circle((0,0),20,fc="none",ec="#ffb000",lw=1.6)); a.set_xticks([]); a.set_yticks([]); d_=dates(int(t)); a.text(-57,54,f"{d_.day} {d_:%B %Y}",color="white",fontsize=10,fontweight="bold",va="center",bbox=dict(fc="black",ec="none",alpha=.6,pad=3))
        if rw==1 and m==1: a.plot([18,58],[-55,-55],color="white",lw=2); a.text(38,-51,"40 km",color="white",ha="center",fontsize=8.5,va="bottom")
    print(k["name"],dates(int(k["tb"])).date(),dates(int(k["t0"])).date(),dates(int(k["ta"])).date())
out(f,5)
# 6
f=new(7.2,6.9,"Where time stands still","median length of a stop; grey dots = icebergs pass, but no stop was recorded"); a=f.add_axes([.02,.02,.96,.87]); base(a,(-2950,3050),(-2700,2750)); ex=(-3000,3000,-2700,3000); kk=r[r.dur>=5]; m=T.iloc[::7]; al=a.hexbin(m.x,m.y,gridsize=62,extent=ex,mincnt=3,visible=False); hb=a.hexbin(kk.x,kk.y,C=kk.dur,reduce_C_function=np.median,gridsize=62,extent=ex,cmap=LC.from_list("t",["#b5d8ee","#1f77b4","#08203a"]),norm=matplotlib.colors.LogNorm(10,730),lw=.3,ec="white",zorder=5); S_=set(map(tuple,np.round(hb.get_offsets(),0))); O_=np.array([q for q in al.get_offsets() if tuple(np.round(q,0)) not in S_]); a.scatter(O_[:,0],O_[:,1],s=3.2,color="#8fa3b0",lw=0,zorder=4); print("hexes",len(S_),"one-stop hexes",int((np.array(a.hexbin(kk.x,kk.y,gridsize=62,extent=ex,mincnt=1,visible=False).get_array())==1).sum()))
ca=f.add_axes([.33,.47,.3,.018],zorder=9); cb=fig_=f.colorbar(hb,cax=ca,orientation="horizontal",ticks=[10,30,90,365,730]); cb.ax.minorticks_off(); cb.ax.set_xticklabels(["10 d","1 mo","3 mo","1 yr","2 yr"],fontsize=8.5); cb.outline.set_visible(False); ca.set_title("Median stop",fontsize=9.5,color=INK,pad=5); out(f,6); print("ok")
# check: daily tracks thinned to one position a week, classified with the weekly rule, against the daily stops
ok=n=0; s1=s2=0
for sg,v in T[T.day>13030].groupby("seg"):
    v=v.iloc[::7]; D,X,Y,O=v.day.values,v.x.values,v.y.values,v.on.values
    for i in range(len(v)):
        z=np.nan
        for u,w_ in ((D[i]+20,D[i]+45),(D[i]-45,D[i]-20)):
            k=np.flatnonzero((D>=u)&(D<=w_))
            if len(k): e=np.hypot(X[k]-X[i],Y[k]-Y[i])[np.argmin(abs(abs(D[k]-D[i])-30))]<15; z=1. if e or z==1 else 0.
        if z==z: n+=1; ok+=z==O[i]; s1+=O[i]; s2+=z
print("weekly rule agrees",round(ok/n,3),"of",n,"stuck daily",round(s1/n,3),"weekly",round(s2/n,3))
