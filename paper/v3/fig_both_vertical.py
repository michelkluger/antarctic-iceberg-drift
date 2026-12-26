"""Up = open sea, middle = continental slope with the ice motion, down = shelf. Bars: share of icebergs that left the slope on that side within 30 days. Data: slope_both_ways.py."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import re
d=pd.read_parquet(D+"leave_ice_both.parquet"); d=d[np.isfinite(d.real)].reset_index(drop=True); E=[-99,-3,-2,-1,0,1,2,3,99]; x=np.arange(8); fa=d.fam.values; U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]; rg=np.random.default_rng(7); W_=[c for c in d if re.match(r"w-?\d+$",c)]
def sh(y,v,i): return np.array([100*y[i][(v[i]>=a)&(v[i]<b)].mean() for a,b in zip(E[:-1],E[1:])])
al=np.arange(len(d)); v=d.real.values; ORD=[np.concatenate([g[k] for k in rg.integers(0,len(g),len(g))]) for _ in range(2000)]; mean=[v[(v>=p)&(v<q)].mean() for p,q in zip(E[:-1],E[1:])]
B=3.6; TOP=20.5; BOT=16.5; BL="#1f77b4"; fig=plt.figure(figsize=(6.4,4.9)); a=fig.add_axes([.012,.105,.976,.885])
a.axhspan(B,B+TOP,color="#cfe1eb",lw=0,zorder=0); a.axhspan(-B,B,color="#eaf1f5",lw=0,zorder=0); a.axhspan(-B-BOT,-B,color="#f6f4ef",lw=0,zorder=0)
for s in (1,-1): a.plot([-1.75,7.6],[s*B]*2,color="#7fa8c0",lw=1.1,zorder=4)
for c,s in (("dep",1),("shelf",-1)):
    y=d[c].values.astype(float); r=sh(y,v,al); lo,hi=np.nanpercentile([sh(y,v,i) for i in ORD],[2.5,97.5],axis=0); w=np.mean([sh(y,d[k].values,al) for k in W_],0); print(c,r.round(1),w.round(1))
    a.bar(x,s*r,bottom=s*B,width=.62,color=BL,lw=0,zorder=3); print("95%",lo.round(1),hi.round(1)); a.hlines(s*(B+w),x-.40,x+.40,color=INK,lw=1.4,ls=(0,(2,1.2)),zorder=6)
    for i in x: a.text(i,s*(B+max(r[i],w[i])+.45),"<1%" if r[i]<.5 else f"{r[i]:.0f}%",ha="center",va="bottom" if s>0 else "top",fontsize=10.5 if r[i]>=5 else 8.5,fontweight="bold" if r[i]>=5 else "normal",color=INK if r[i]>=5 else SEC,zorder=7)
for i,m in zip(x,mean): L=np.sign(m)*max(abs(m)*.62,.75); a.annotate("",xy=(i,L),xytext=(i,-L),arrowprops=dict(arrowstyle="-|>,head_width=.3,head_length=.5",lw=2.6,color=INK,shrinkA=0,shrinkB=0),zorder=8)
for yy,t,t2 in ((B+TOP-1.2,"OPEN SEA","icebergs that left\nfor the open sea"),(-B-BOT+4.9,"SHELF","icebergs that went\nonto the shelf")): a.text(-1.68,yy,t,fontsize=10.5,fontweight="bold",color=INK,va="top"); a.text(-1.68,yy-1.9,t2,fontsize=8.3,color=SEC,va="top",linespacing=1.25)
a.text(-1.68,2.0,"SLOPE",fontsize=10.5,fontweight="bold",color=INK,va="center"); a.text(-1.68,-.95,"motion of\nthe ice",fontsize=8.3,color=SEC,va="center",linespacing=1.2)
a.set(xlim=(-1.75,7.6),ylim=(-B-BOT,B+TOP),xticks=x,yticks=[]); a.set_xticklabels(["over 3","2–3","1–2","0–1","0–1","1–2","2–3","over 3"],fontsize=8.5,color=INK); a.tick_params(length=0,pad=4); a.spines[:].set_visible(False)
tr=a.get_xaxis_transform(); a.text(1.5,-.082,"towards the coast (km per day)",transform=tr,ha="center",va="center",fontsize=8.8,color=INK); a.text(5.5,-.082,"out to sea (km per day)",transform=tr,ha="center",va="center",fontsize=8.8,color=INK); a.plot([3.5,3.5],[-.10,0],transform=tr,color="#8b959e",lw=.9,clip_on=False)
a.hlines(-B-BOT+1.4,4.35,4.85,color=INK,lw=1.4,ls=(0,(2,1.2))); a.text(4.95,-B-BOT+1.4,"with the ice of other years",fontsize=8.3,color=INK,va="center");save(fig,D+"both_vertical")
