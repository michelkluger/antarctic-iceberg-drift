"""Share of icebergs leaving the slope for the open sea (up) and entering the shelf (down) within 30 days, by ice motion across the slope. Data: slope_both_ways.py."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import re
d=pd.read_parquet(D+"leave_ice_both.parquet"); d=d[np.isfinite(d.real)].reset_index(drop=True); E=[-99,-3,-2,-1,0,1,2,3,4,99]; x=np.arange(9); fa=d.fam.values; U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]; rg=np.random.default_rng(7); W_=[c for c in d if re.match(r"w-?\d+$",c)]
def sh(y,v,i): return np.array([100*y[i][(v[i]>=a)&(v[i]<b)].mean() for a,b in zip(E[:-1],E[1:])])
al=np.arange(len(d)); v=d.real.values; ORD=[np.concatenate([g[k] for k in rg.integers(0,len(g),len(g))]) for _ in range(2000)]
fig,a=plt.subplots(figsize=(6.0,5.0)); fig.subplots_adjust(left=.135,right=.985,top=.985,bottom=.105)
for c,s in (("dep",1),("shelf",-1)):
    y=d[c].values.astype(float); r=sh(y,v,al); ci=np.nanpercentile([sh(y,v,i) for i in ORD],[2.5,97.5],axis=0); w=np.mean([sh(y,d[k].values,al) for k in W_],0); print(c,int(y.sum()),r.round(1),w.round(1),ci.round(1).tolist())
    a.fill_between(x,*(s*ci),color="#1f77b4",alpha=.15,lw=0,zorder=1); a.plot(x,s*w,color="#8b959e",lw=1.8,marker="o",ms=5,mec="white",mew=1,zorder=3,label="ice of other years, same dates" if s>0 else None); a.plot(x,s*r,color="#1f77b4",lw=2.4,marker="o",ms=7.5,mec="white",mew=1.2,zorder=5,label="ice of the same 30 days" if s>0 else None)
a.axhline(0,color=INK,lw=1.1,zorder=2); a.plot([3.5,3.5],[-22,28],color="#8b959e",lw=.9,ls=(0,(1,2)),zorder=0)
for x0,x1,t,ha in ((3.38,2.1,"towards the coast","right"),(3.62,4.9,"out to sea","left")): a.annotate("",xy=(x1,24.5),xytext=(x0,24.5),arrowprops=dict(arrowstyle="-|>,head_width=.28,head_length=.5",lw=2.2,color=INK,shrinkA=0,shrinkB=0)); a.text(x0,25.7,t,ha=ha,va="bottom",fontsize=8.8,color=INK)
h,l=a.get_legend_handles_labels(); a.legend(h[::-1],l[::-1],loc="upper left",frameon=False,fontsize=8.8,handlelength=2.4)
a.set(xlim=(-.35,8.35),ylim=(-22,38),xticks=x,xticklabels=["over 3","2–3","1–2","0–1","0–1","1–2","2–3","3–4","over 4"],yticks=[-20,-10,0,10,20,30],yticklabels=["20","10","0","10","20","30"]); a.set_xlabel("Speed of the ice (km per day)",fontsize=9.5)
a.tick_params(labelsize=9); a.spines[["top","right"]].set_visible(False)
for yy,t in ((19,"Left for the open sea\nwithin 30 days (%)"),(-11,"Entered the shelf\nwithin 30 days (%)")): a.text(-.098,yy,t,transform=a.get_yaxis_transform(),rotation=90,ha="center",va="center",fontsize=9.5,color=INK,linespacing=1.2)
save(fig,D+"both_mirror")
