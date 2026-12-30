"""The four tests of the contours (direction, alignment, speed by depth, season): panels b-e of the former Figure 2."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
def seabed():                                       # fig 2: direction, alignment, speed and season
    r=pd.read_csv(OUT+"mid50_contours.csv").iloc[:5]; assert r.n.tolist()==[1562,2473,5176,3653,935]; s=pd.read_csv(OUT+"mid50_season.csv"); H_=5.2; fig=plt.figure(figsize=(TWO,H_)); X,Y=(-3800,3800),(-3650,4150); h=.488*7800/7600*TWO/H_
    p=fig.add_axes([.155,.615,.2,.2*TWO/H_],projection="polar"); roses(p,1000,2000); a2=fig.add_axes([.03,.58,.45,.35],frameon=False); a2.set_xticks([]); a2.set_yticks([]); panel(a2,"a","Direction of moves, 1–2 km depth")
    a=fig.add_axes([.585,.585,.405,.345]); a.vert=True
    for i,z in enumerate(r.itertuples()): a.plot(i+.14,z.control,"o",ms=5,mfc="white",mec=CTL,mew=1.1,zorder=5); ebar(a,i-.1,z.score,z.lo,z.hi,OBS)
    a.axhline(0,color=RULE,lw=.8,zorder=0); a.grid(axis="y"); a.set_xticks(range(5),DEP); a.set_xlabel("Water depth (km)"); a.set_ylabel("Alignment score"); a.set_ylim(-.06,.72); panel(a,"b","Alignment with the contours")
    a=fig.add_axes([.065,.085,.415,.345]); a.vert=True
    for i,z in enumerate(r.itertuples()): ebar(a,i-.1,z.along,z.alo,z.ahi,OBS); ebar(a,i+.14,-z.up,-z.uhi,-z.ulo,OBS,"s","white")
    a.axhline(0,color=RULE,lw=.8,zorder=0); a.grid(axis="y"); a.set_xticks(range(5),DEP); a.set_xlabel("Water depth (km)"); a.set_ylabel("Mean speed (km per day)"); a.set_ylim(-.5,8.4); panel(a,"c","Speed along and across the contours")
    a.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=5,mec="white",lw=1.3,label="along, westward"),Line2D([],[],marker="s",color=OBS,ms=4.5,mfc="white",lw=1.3,label="across, towards deeper water")],loc="upper right",borderaxespad=0)
    a=fig.add_axes([.585,.085,.405,.345]); a.vert=True; Q=["DJF","MAM","JJA","SON"]
    for q,(reg,mk,fc,dx,l) in enumerate((("all under 2000 m","o",None,-.17,"all"),("East 0-160E","s","white",0,"East Antarctica, 0–160° E"),("Weddell 60W-0","^","white",.17,"Weddell Sea, 60° W–0°"))):
        z=s[s.region==reg].set_index("season").loc[Q]; a.plot(np.arange(4)+dx,z.v,color=OBS,lw=.6,alpha=.45,zorder=2)
        for i,w in enumerate(z.itertuples()): ebar(a,i+dx,w.v,w.lo,w.hi,OBS,mk,fc)
    a.set_xticks(range(4),["Dec–Feb","Mar–May","Jun–Aug","Sep–Nov"]); a.grid(axis="y"); a.set_ylim(0,8.6); a.set_ylabel("Speed along contours (km per day)"); panel(a,"d","Season, water under 2 km deep")
    a.legend(handles=[Line2D([],[],marker="o",color=OBS,ms=5,mec="white",lw=1.3,label="all"),Line2D([],[],marker="s",color=OBS,ms=4.5,mfc="white",lw=1.3,label="East Antarctica"),Line2D([],[],marker="^",color=OBS,ms=5,mfc="white",lw=1.3,label="Weddell Sea")],loc="upper center",ncol=3,columnspacing=1.2,borderaxespad=0)
    fig.legend(handles=ROSE_KEY[:1]+[Line2D([],[],color=CTL,marker="o",mfc="white",mew=1.1,ms=4.5,lw=1.6,label="control: seabed elsewhere")],loc="center",bbox_to_anchor=(.255,.545),ncol=2,columnspacing=1.2,fontsize=6.5); save(fig,D+"fig_contour_tests")
seabed()
