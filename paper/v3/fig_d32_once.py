"""D32 released once, never corrected, to the end of the data (final blind model, saved paths of to_the_end). One area per year."""
PV="C:/Users/miche/iceberg-drift/paper/v3/"
exec(open(PV+"fig_to_the_end.py",encoding="utf-8").read().split("pdf=PdfPages(")[0])
r=[n for n in range(len(sg)) if sg[n].lower().startswith("d32/")]; assert len(r)==1; r=r[0]
g=TR[sg[r]]; g=g[(g.day>=d0[r])&(g.day<=d0[r]+LEN[r])]
HB=[min(Lh,key=lambda h:abs(h-365.25*q)) for q in range(1,int(LEN[r]/365.25+.02)+1)]; HB=[h for h in HB if h<LAST[r]-60]+[LAST[r]]
LG=dict(x=g.x.values.astype(float),y=g.y.values.astype(float),t=g.day.values,x0=P[r,0,0].copy(),mid=mid[r].copy(),HB=HB,cl=[P[r,1+Lh.index(h)].copy() for h in HB],md=[mid[r][1+Lh.index(h)].copy() for h in HB],d0=d0[r],len=LEN[r],miss=mm[r],go=mv_[r])

QH=[(q,min(Lh,key=lambda h:abs(h-q*365.25/4))) for q in range(1,14)]; QH=[(3*q,v,mid[r][1+Lh.index(v)].copy()) for q,v in QH if v<LAST[r]-20]+[("end",LAST[r],mid[r][1+Lh.index(LAST[r])].copy())]      # every 3 months
DKO="#b34a00"; X=(-2850,2950); Y=(-450,3000); w=TWO-.07; h=w*(Y[1]-Y[0])/(X[1]-X[0]); H_=h+.42; fig=plt.figure(figsize=(TWO,H_)); a=fig.add_axes([.005,.36/H_,w/TWO,h/H_]); base(a,X,Y); a.add_patch(plt.Rectangle((X[0],Y[0]),X[1]-X[0],Y[1]-Y[0],fc="white",ec="none",alpha=.45,zorder=.9)); a.text(800,300,"ANTARCTICA",ha="center",color=SEC,style="italic",fontsize=11)
x,y,t=LG["x"],LG["y"],LG["t"]; b=np.flatnonzero(np.diff(t)>5)+1; a.plot(x,y,color=OBS,lw=.6,ls=(0,(1,1.2)),zorder=5); a.plot(np.insert(x,b,np.nan),np.insert(y,b,np.nan),color=OBS,lw=.9,zorder=5.2); a.plot(*LG["mid"].T,color=DKO,lw=.9,zorder=6); a.plot(*LG["x0"],"o",ms=5,mfc="white",mec=OBS,mew=1.2,zorder=8)
for n,(v,c) in enumerate(zip(LG["HB"],LG["cl"])):                       # areas once a year, as before
    p0,p1=c.min(0)-300,c.max(0)+900; gx=np.linspace(p0[0],p1[0],220); gy=np.linspace(p0[1],p1[1],220); GX,GY=np.meshgrid(gx,gy); kd=gaussian_kde(c.T,.32); lv=np.percentile(kd(c.T),10); Z=kd(np.c_[GX.ravel(),GY.ravel()].T).reshape(GX.shape); a.contourf(gx,gy,Z,[lv,Z.max()*1.01],colors=[MOD],alpha=.13,zorder=.95); a.contour(gx,gy,Z,[lv],colors=[MOD],linewidths=.5,zorder=.96)
def mark(p,l,col,mk,sd):
    big=l=="end" or l%6==0; a.plot(*p,mk,ms=4.6 if big else 2.8,color=col,mec="white",mew=.5,zorder=9.1)
    if (mk,l)==("o",6): return                                              # the real iceberg is at the same place after 6 and 12 months
    if big: u=np.array([-125,20]) if (mk,l)==("D",36) else np.array([235,0]) if (mk,l)==("o",12) else p/np.hypot(*p)*sd*115; l="6 and 12" if (mk,l)==("o",12) else l; a.text(p[0]+u[0],p[1]+u[1],str(l),color=col,fontsize=8,fontweight="bold",ha="center",va="center",path_effects=HALO,zorder=9.3)
for l,v,m in QH:
    mark(m,l,DKO,"D",-1); s=np.argmin(abs(t-LG["d0"]-v)); gap=abs(t[s]-LG["d0"]-v); p=np.array([x[s],y[s]])
    if gap<=10: mark(p,l,OBS,"o",1)
    print(l,"day",v,"real day off by",gap,"miss",np.hypot(*(p-m)).round() if gap<=10 else "no data","moved real",np.hypot(*(p-LG["x0"])).round(),"simulated",np.hypot(*(m-LG["x0"])).round())
a.plot([X[0]+130,X[0]+630],[Y[0]+110]*2,color=INK,lw=1.6,zorder=12); a.text(X[0]+380,Y[0]+140,"500 km",ha="center",va="bottom",fontsize=7.5,path_effects=HALO,zorder=12)
fig.legend(handles=[Line2D([],[],color=OBS,lw=1.1,marker="o",ms=4,label="real iceberg"),Line2D([],[],color=DKO,lw=1,marker="D",ms=4,label="one simulation, the middle one"),plt.Rectangle((0,0),1,1,fc="#ffc58f",ec=MOD,label="90% of simulations, once a year"),Line2D([],[],lw=0,label="Numbers: months since the start")],loc="lower center",bbox_to_anchor=(.5,-.008),ncol=4,columnspacing=1.2,handletextpad=.5,fontsize=7.5)
save(fig,D+"d32_once")
