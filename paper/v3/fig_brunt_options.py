"""Six options for one message: the faster the ice moves towards the shelf, the likelier the iceberg goes there. Real data."""
import sys; sys.argv=sys.argv[:1]
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import matplotlib.patheffects as pe
K=pd.read_parquet(R+"paper/v3/out/brunt_vec.parquet"); K=K[K.push.notna()].sort_values("push").reset_index(drop=True); v=K.push.values; s=K.s.values.astype(bool); B,G_="#1f77b4","#a9b1b8"; hl=[pe.withStroke(linewidth=2.2,foreground="white")]
t=pd.read_parquet(R+"paper/v2/out/tracks.parquet")[["berg","day","x","y"]]; E=pd.read_parquet(R+"paper/v3/out/nic_extra.parquet").rename(columns={"b":"berg"})[["berg","day","x","y"]]; t=pd.concat([t,E]).sort_values(["berg","day"]).drop_duplicates(["berg","day"])
lo,la=Transformer.from_crs(3031,4326,always_xy=True).transform(t.x.values*1e3,t.y.values*1e3); t["lo"],t["la"]=lo,la
K["south"]=[-(lambda g:g.la[(g.lo<=-27)&(g.lo>-60)].min())(t[(t.berg==r.berg)&(t.day>=r.day)&(t.day<=r.day+730)]) for r in K.itertuples()]
ED=[(-99,0,"away from\nthe shelf"),(0,2,"0–2"),(2,4,"2–4"),(4,99,"over 4")]; gr=[(v>a)&(v<=b) for a,b,_ in ED]; print([(n.replace("\n"," "),int(s[g].sum()),int(g.sum())) for (_,_,n),g in zip(ED,gr)])
fig=plt.figure(figsize=(14,9.4)); W=[(.045+.325*i,.555-.49*j,.275,.36) for j in (0,1) for i in range(3)]
def ax(n,tt): a=fig.add_axes(W[n]); a.set_title(f"{'ABCDEF'[n]}   {tt}",loc="left",fontsize=11,color=INK); [a.spines[p].set_visible(False) for p in ("top","right")]; return a
XL="Speed of the ice towards the shelf (km/day)"
# A one square per iceberg, stacked by speed
a=ax(0,"Every iceberg, stacked by ice speed")
for i,g in enumerate(gr):
    k=int(s[g].sum()); m=int(g.sum())
    for j in range(m): a.add_patch(plt.Rectangle((i-.33+.23*(j%3),j//3),.2,.86,color=B if j<k else G_))
    a.text(i,(m-1)//3+1.25,f"{int(100*k/m+.5)}%",ha="center",fontsize=13,fontweight="bold",color=INK)
a.set(xlim=(-.55,3.55),ylim=(0,8.2),xlabel=XL); a.set_xticks(range(4),[n for *_,n in ED]); a.set_yticks([]); a.spines["left"].set_visible(False)
# B share as bars
a=ax(1,"Share that went onto the shelf")
for i,g in enumerate(gr): a.bar(i,100,width=.62,color="#e8ecef"); q=100*s[g].mean(); a.bar(i,q,width=.62,color=B); a.text(i,q+2.5,f"{int(s[g].sum())} of {int(g.sum())}",ha="center",fontsize=11,fontweight="bold",color=INK)
a.set(ylim=(0,100),ylabel="Went onto the shelf (%)",xlabel=XL); a.set_xticks(range(4),[n for *_,n in ED])
# C ranked bars
a=ax(2,"Icebergs ranked by ice speed"); a.barh(range(len(v)),v,color=[B if q else G_ for q in s],height=.78); a.axvline(0,color=INK,lw=.7); a.set(ylim=(-.8,len(v)-.2),xlabel=XL); a.set_yticks([]); a.spines["left"].set_visible(False)
a.legend(handles=[plt.Rectangle((0,0),1,1,color=B,label="went onto the shelf"),plt.Rectangle((0,0),1,1,color=G_,label="did not")],loc="upper left",frameon=False,fontsize=9)
# D how far south each got
a=ax(3,"How far south each iceberg got"); a.axhspan(75.5,79,color="#e8f1f8",lw=0); a.scatter(v[~s],K.south[~s],s=44,color=G_,ec="white",lw=.7,zorder=3); a.scatter(v[s],K.south[s],s=52,color=B,ec="white",lw=.7,zorder=4); a.text(-6.9,77.6,"southern shelf",fontsize=10,color=B); a.set(ylim=(78.6,70.4),xlabel=XL,ylabel="Southernmost latitude (° S)"); a.axvline(0,color="#b9c6ce",lw=.8,zorder=0); a.invert_yaxis(); a.invert_yaxis()
# E the fork on the map: width = share
X,Y=(-1900,-250),(480,2050); TP=Transformer.from_crs(4326,3031,always_xy=True); w0=.0855
for i,(l,h,n) in enumerate(((-99,3.0,"under 3.0"),(3.0,99,"over 3.0"))):
    b=fig.add_axes([W[4][0]-.02+i*.152,.17,.148,.148*14/9.4*(Y[1]-Y[0])/(X[1]-X[0])]); b.set_facecolor("#e4edf4"); base(b,X,Y); g=(v>l)&(v<=h); q=s[g].mean(); b.set_title(n+" km/day",fontsize=9,color=INK)
    P=lambda L:np.array([np.array(TP.transform(x,y))/1e3 for x,y in L]); st=P([(-12,-71.6),(-20,-73),(-26.5,-74.1)]); sl=P([(-26.5,-74.1),(-33,-73.9),(-42,-73.6),(-50,-72.6)]); sh=P([(-26.5,-74.1),(-29.5,-75.6),(-34,-77.0),(-41,-77.4)])
    from scipy.interpolate import make_interp_spline as ms
    sm=lambda p:ms(np.linspace(0,1,len(p)),p,k=2)(np.linspace(0,1,60)); M=26
    b.plot(*sm(st).T,color="#5d6872",lw=M,solid_capstyle="butt",zorder=5); b.plot(*sm(sl).T,color=G_,lw=M*(1-q),solid_capstyle="round",zorder=5); b.plot(*sm(sh).T,color=B,lw=max(M*q,1),solid_capstyle="round",zorder=6); e=sh[-1]; b.text(e[0]-40,e[1]-230,f"{int(100*q+.5)}%",ha="center",fontsize=14,fontweight="bold",color=B,path_effects=hl,zorder=9)
fig.text(W[4][0],W[4][1]+W[4][3]+.012,"E   The fork: line width = share of icebergs",fontsize=11,color=INK)
# F ice arrows on the map
b=fig.add_axes([W[5][0]+.01,.05,.255,.255*14/9.4*.95]); X2,Y2=(-1130,-590),(1130,1643); b.set_facecolor("#e4edf4"); base(b,X2,Y2); p0=np.array([K.px.median(),K.py.median()])
for r in K.sort_values("s").itertuples(): b.annotate("",xy=p0+30*np.array([r.ix,r.iy]),xytext=p0,arrowprops=dict(arrowstyle="-|>,head_width=.18,head_length=.3",lw=1.7 if r.s else 1,color=B if r.s else "#7d8890",shrinkA=0,shrinkB=0),zorder=7 if r.s else 6)
b.text(-930,1165,"southern shelf",fontsize=10,color=INK,path_effects=hl,zorder=9); b.text(-650,1395,"Brunt\nIce Shelf",fontsize=9,color=INK,ha="center",path_effects=hl,zorder=9); b.plot([-1110,-1010],[1150,1150],color=INK,lw=1.6,zorder=9); b.text(-1060,1158,"100 km",ha="center",fontsize=8,color=INK,zorder=9); fig.text(W[5][0],W[5][1]+W[5][3]+.012,"F   Where the ice went in 30 days, one arrow per iceberg",fontsize=11,color=INK)
fig.savefig(D+"brunt_options.png",dpi=130,facecolor="white")
