"""Six simpler versions of fig_stuck_region.py on one sheet (real data)."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
O_="C:/Users/miche/iceberg-drift/paper/v3/out/"; m=np.array(json.load(open(O_+"month_fate.json"))["gets_stuck"]); n_=m[:,3]; k_=m[:,0]*n_; pb=lambda a,b:k_[a:b].sum()/n_[a:b].sum(); P4=[pb(0,2),pb(2,4),pb(4,5),pb(5,6)]; P2=[pb(0,4),pb(4,6)]; print("4 bands",np.round(P4,1),"2 bands",np.round(P2,1))
st=pd.read_parquet(O_+"risk_stops.parquet"); F_=pd.read_parquet("C:/Users/miche/iceberg-drift/out/forces/fixes.parquet").sort_values(["seg","day"]); F_["seg"]=F_.seg.astype(str); T=F_[dates(F_.day.values).year>=2020]
DK="#0f2f4a"; B4=["#ffffff","#e3eff5","#bfd9e6","#93bbd0"]; B2=["#ffffff","#a9cbdc"]; GR="#8b979e"; RX=(-2470,-1640); RY=(950,1610); hw=lambda c,w=4:[pe.withStroke(linewidth=w,foreground=c)]
def sm(v):
    x_,y_=(v[c].rolling(5,center=True,min_periods=1).median().rolling(9,center=True,min_periods=1).mean().values for c in ("x","y")); q=np.flatnonzero((np.diff(v.day)>10)|(np.hypot(np.diff(x_),np.diff(y_))>60))+1; return np.insert(x_,q,np.nan),np.insert(y_,q,np.nan)
TR={s:sm(v) for s,v in T.groupby("seg")}
def dots(a,c=DK,s=40,**k): a.scatter(st.x,st.y,s=s,color=c,ec="white",lw=.8,zorder=6,**k)
def lines(a,c=OBS,lw=.7,al=.7): [a.plot(x,y,color=c,lw=lw,alpha=al,zorder=4) for x,y in TR.values()]
XL=(-3150,3050); YL=(-2650,2850); fig=plt.figure(figsize=(14,10.6)); w_=.318; h_=w_*14/10.6*(YL[1]-YL[0])/(XL[1]-XL[0]); hr=G["h"]; hsm=G["hs"]
def pan(k,t,sub,lev=(1000,),bc=B2,pos=None,xl=XL,yl=YL,head=True):
    c,r=k%3,k//3; X0=.01+c*.331; Y0=.505-r*.5; a=fig.add_axes(pos or [X0,Y0,w_,h_]); s_=2 if xl==XL else 1
    if head: Y1=Y0+h_; fig.text(X0,Y1+.036,str(k+1),fontsize=19,fontweight="bold",color=OBS,va="center"); fig.text(X0+.018,Y1+.038,t,fontsize=13,fontweight="bold",color=INK,va="center"); fig.text(X0+.018,Y1+.015,sub,fontsize=9.5,color=SEC,va="center")
    a.contourf(ax_[::s_],ax_[::s_],hsm[::s_,::s_],[-9e3,*lev,9e3],colors=bc,zorder=1); a.contour(ax_[::s_],ax_[::s_],hsm[::s_,::s_],lev,colors="#5d8299",linewidths=.6,zorder=2); a.contourf(ax_,ax_,hr,[-9e3,0],colors=[LAND],zorder=3); a.contour(ax_,ax_,hr,[0],colors=COAST,linewidths=.6,zorder=3.1); a.set_xlim(*xl); a.set_ylim(*yl); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); [(q.set_visible(True),q.set_color("#c9d2d7")) for q in a.spines.values()]; return a
def two(a,y=520):
    a.text(900,y+430,"ANTARCTICA",fontsize=12,color="#8d867a",ha="center",va="center",zorder=8); a.text(900,y+190,"get stuck within a month",fontsize=10,color=INK,ha="center",va="center",zorder=8)
    for dy,c,l,p in ((-110,B2[0],"shallow water",P2[0]),(-470,B2[1],"deep water",P2[1])): a.add_patch(Rectangle((-330,y+dy-95),190,190,fc=c,ec="#5d8299",lw=.9,zorder=8)); a.text(-40,y+dy,f"{p:.0f}%",fontsize=22,fontweight="bold",color=DK,va="center",zorder=8); a.text(900,y+dy,"in "+l,fontsize=11,color=INK,va="center",zorder=8)
# 1
a=pan(0,"Shallow against deep","two zones, two numbers, dots where icebergs got stuck"); dots(a,s=24); two(a)
# 2
a=pan(1,"With the tracks behind","the same, plus the drift routes in grey"); lines(a,GR,.6,.6); dots(a,OBS,30); two(a)
# 3
a=pan(2,"Continent and zoom","where it is, and one area up close",lev=(1000,)); dots(a,s=9); zx,zy=(-2470,-1770),(980,1580); a.add_patch(Rectangle((zx[0],zy[0]),700,600,fc="none",ec=INK,lw=1.3,zorder=9)); X0=.01+2*.331; p_=[X0+w_*.43,.505+h_*.395,w_*.4,w_*.4*14/10.6*6/7]; b=pan(2,"","",pos=p_,xl=zx,yl=zy,head=False); lines(b,OBS,.8,.6); dots(b,s=26); [(q.set_color(INK),q.set_linewidth(1.2)) for q in b.spines.values()]
b.text(-2170,1475,f"{P2[0]:.0f}%",fontsize=15,fontweight="bold",color=DK,ha="center",zorder=9,path_effects=hw("white")); b.text(-1900,1470,f"{P2[1]:.0f}%",fontsize=15,fontweight="bold",color=DK,ha="center",zorder=9,path_effects=hw(B2[1])); a.text(XL[0]+6200*.63,YL[0]+5500*.325,"get stuck within a month\nwhite: shallow, blue: deep",fontsize=9.5,ha="center",va="center",color=INK,zorder=8)
# 4
a=pan(3,"Moving or stuck","thin blue = drifting, dark = stuck, 2020-2026"); lines(a,OBS,.7,.75); S_=st[st.dur>=5]; a.scatter(S_.x,S_.y,s=14+S_.dur**.8*1.1,color=DK,alpha=.8,ec="white",lw=.7,zorder=6); a.text(900,950,"ANTARCTICA",fontsize=12,color="#8d867a",ha="center",va="center",zorder=8); [(a.scatter([350],[y],s=14+d**.8*1.1,color=DK,alpha=.8,ec="white",zorder=8),a.text(620,y,l,fontsize=10,va="center",color=INK,zorder=8)) for y,d,l in ((520,30,"stuck 1 month"),(250,365,"stuck 1 year"),(-120,1500,"stuck 4 years"))]
# 5
a=pan(4,"Four depths","more detail: the chance falls step by step",lev=(400,1000,2000),bc=B4); dots(a,s=20); a.text(900,1000,"ANTARCTICA",fontsize=12,color="#8d867a",ha="center",va="center",zorder=8); a.text(900,760,"get stuck within a month",fontsize=10,color=INK,ha="center",va="center",zorder=8)
for r,(c,l,p) in enumerate(zip(B4,LB if "LB" in globals() else ["under 400 m","400–1,000 m","1,000–2,000 m","over 2,000 m"],P4)): y=480-r*290; a.add_patch(Rectangle((-250,y-85),170,170,fc=c,ec="#5d8299",lw=.9,zorder=8)); a.text(600,y,f"{p:.0f}%",fontsize=17,fontweight="bold",color=DK,ha="right",va="center",zorder=8); a.text(730,y,l,fontsize=10.5,color=INK,va="center",zorder=8)
# 6
r_=pd.read_parquet("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/stops.parquet"); allst=pd.concat([r_[["seg","x","y","dur","h"]].assign(day=r_.beg),st[["seg","x","y","dur","h","day"]]]); sg="D28/ascat"; q=allst[(allst.seg==sg)&(allst.dur>=20)].sort_values("day"); V=F_[F_.seg==sg]; print(sg,dates(int(V.day.min())).date(),dates(int(V.day.max())).date(),q.round().to_string()); a=pan(5,"One iceberg's journey","D28, 2019-2023: two stops at the start, one later, then free"); x,y=sm(V); a.plot(x,y,color=OBS,lw=2,zorder=5); a.scatter(q.x,q.y,s=70,color=DK,ec="white",lw=1.1,zorder=7); a.text(700,150,"ANTARCTICA",fontsize=12,color="#8d867a",ha="center",va="center",zorder=8)
g_=[]
for v in q.itertuples():
    if g_ and np.hypot(v.x-g_[-1][0],v.y-g_[-1][1])<100: g_[-1][2]+=v.dur; g_[-1][3]+=1
    else: g_.append([v.x,v.y,v.dur,1])
for x_,y_,d_,k_n in g_: a.text(x_-130,y_,f"stuck {d_:.0f} days"+(f" ({k_n} stops)" if k_n>1 else ""),fontsize=10,fontweight="bold",color=DK,ha="right",va="center",zorder=9)
fig.savefig(O_+"stuck_6_options.png",dpi=140); print("ok")
