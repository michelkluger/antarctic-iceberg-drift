"""Chance per day that a moving iceberg stops and that a stopped one leaves, by depth. Data: stop_counts.py."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
d=json.load(open("C:/Users/miche/iceberg-drift/paper/v3/out/stop_leave.json")); x=np.arange(6); fig=plt.figure(figsize=(5.2,3.55)); a=fig.add_axes([.115,.235,.87,.735])
for k,ls,mfc in (("stop","-",OBS),("leave",(0,(3.2,1.5)),"white")):
    r=np.array(d[k])[:,:3]; a.fill_between(x,r[:,1],r[:,2],color=OBS,alpha=.13,lw=0,zorder=2); a.plot(x,r[:,0],color=OBS,lw=2.3,ls=ls,zorder=4); a.plot(x,r[:,0],"o",ms=7.5,color=OBS,mfc=mfc,mec="white" if mfc==OBS else OBS,mew=1.3 if mfc==OBS else 1.8,zorder=5)
    for i in (0,5): v=r[i,0]; a.text(x[i]+(-.14 if i==0 else .14),v,f"{v:.0f}%" if v>=1 else f"{v:.1f}%",ha="right" if i==0 else "left",va="center",fontsize=8.5,color=INK,fontweight="bold")
a.text(1.08,7.4,"moving icebergs that stop",fontsize=8.8,fontweight="bold",color=INK,path_effects=HALO); a.text(1.1,.83,"stopped icebergs that leave",fontsize=8.8,fontweight="bold",color=INK,path_effects=HALO)
a.set_yscale("log"); a.set_ylim(.23,17); a.set_xlim(-.62,5.62); a.set_yticks([.3,1,3,10]); a.set_yticklabels(["0.3%","1%","3%","10%"]); a.minorticks_off(); a.grid(axis="y"); a.set_ylabel("Chance per day"); a.set_xticks(x); a.set_xticklabels(["under 200","200–400","400–600","600–1,000","1,000–2,000","over 2,000"])
fig.text(.55,.105,"Water depth (m)",ha="center",va="center",fontsize=8.5,color=INK)
for x_,t,h_ in ((.115,"← icebergs can touch the seabed","left"),(.985,"too deep to touch →","right")): fig.text(x_,.035,t,ha=h_,va="center",fontsize=8,color=SEC)
fig.savefig("C:/Users/miche/iceberg-drift/paper/v3/out/stop_leave_mockup.png",dpi=240); print("ok")
