"""Share of icebergs that leave the continental slope within 30 days, for the open sea or for the shelf, by ice motion across the slope. Data: slope_both_ways.py."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import re,matplotlib.patheffects as pe
d=pd.read_parquet(D+"leave_ice_both.parquet"); d=d[np.isfinite(d.real)].reset_index(drop=True); E=[-99,-3,-2,-1,0,1,2,3,99]; x=np.arange(8); fa=d.fam.values; U=np.unique(fa); g=[np.flatnonzero(fa==u) for u in U]; rg=np.random.default_rng(7); W_=[c for c in d if re.match(r"w-?\d+$",c)]
def sh(y,v,i): return np.array([100*y[i][(v[i]>=a)&(v[i]<b)].mean() for a,b in zip(E[:-1],E[1:])])
al=np.arange(len(d)); hl=[pe.withStroke(linewidth=2.5,foreground="white")]; fig,a=plt.subplots(figsize=(6.4,3.9)); fig.subplots_adjust(left=.085,right=.985,top=.985,bottom=.135)
ORD=[np.concatenate([g[k] for k in rg.integers(0,len(g),len(g))]) for _ in range(2000)]
for c,col,lab,xt,yt,ha in (("shelf","#1f77b4","went onto the shelf",-.0,20.3,"left"),("dep",INK,"left for the open sea",5.72,20.3,"right")):
    y=d[c].values.astype(float); v=d.real.values; r=sh(y,v,al); ci=np.nanpercentile([sh(y,v,i) for i in ORD],[2.5,97.5],axis=0); w=np.mean([sh(y,d[k].values,al) for k in W_],0)
    a.fill_between(x,*ci,color=col,alpha=.13,lw=0,zorder=1); a.plot(x,w,color=col,lw=1.1,ls=(0,(3,2)),alpha=.75,zorder=3); a.plot(x,r,color=col,lw=2.2,marker="o",ms=7,mec="white",mew=1.2,zorder=5)
    a.text(xt,yt,lab,fontsize=9.5,fontweight="bold",color=col,ha=ha,path_effects=hl,zorder=9); print(c,int(y.sum()),"real",r.round(1),"other",w.round(1),"ci",ci.round(1).tolist())
print("n",[int(((d.real>=p)&(d.real<q)).sum()) for p,q in zip(E[:-1],E[1:])],len(U))
T=30; a.plot([3.5,3.5],[0,T],color="#8b959e",lw=.9,ls=(0,(1,2)),zorder=0)
for x0,x1,t,ha in ((3.38,2.1,"ice moving towards the coast","right"),(3.62,4.9,"ice moving out to sea","left")): a.annotate("",xy=(x1,T-3),xytext=(x0,T-3),arrowprops=dict(arrowstyle="-|>,head_width=.28,head_length=.5",lw=2.2,color=SEC,shrinkA=0,shrinkB=0)); a.text(x0,T-1.9,t,ha=ha,va="bottom",fontsize=8.5,color=SEC)
a.plot([],[],color=SEC,lw=1.1,ls=(0,(3,2)),label="ice of other years, same dates"); a.legend(loc="upper left",bbox_to_anchor=(0,.84),frameon=False,fontsize=8,handlelength=2.2)
a.set(xlim=(-.3,7.3),ylim=(0,T),xticks=x,xticklabels=["over 3","2–3","1–2","0–1","0–1","1–2","2–3","over 3"],yticks=[0,10,20,30]); a.set_xlabel("Speed of the ice across the slope (km per day)",fontsize=9); a.set_ylabel("Icebergs leaving the slope within 30 days (%)",fontsize=9); a.tick_params(labelsize=8.5); a.spines[["top","right"]].set_visible(False)
save(fig,D+"both_ways")
