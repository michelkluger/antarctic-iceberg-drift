"""Which icebergs leave the slope within 90 days, 2020 - April 2026: real, equation (SFI) and boosted trees. Data: why_leave.py question 2 (out/leave_pred.npz)."""
exec(open("C:/Users/miche/iceberg-drift/scripts/blind/trees.py",encoding="utf-8").read().split("MENU=")[0])
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from matplotlib.colors import LinearSegmentedColormap
z=np.load(R+"paper/v3/out/leave_pred.npz",allow_pickle=True); x,o,s,t=z["x0"],z["o"].astype(bool),z["sfi"],z["trees"]; lon=np.degrees(np.arctan2(x[:,0],x[:,1])); RD="#b34a00"; cm=LinearSegmentedColormap.from_list("c",["#ffffff","#ffc58f","#ff7f0e","#8a3300"]); vm=.8
REG=[("Weddell Sea,\nwest",-60,-30),("Weddell Sea,\neast",-30,0),("East Antarctica,\n0–60° E",0,60),("East Antarctica,\n60–180° E",60,180),("Ross and\nAmundsen Seas",-180,-60)]
H_=4.75; fig=plt.figure(figsize=(TWO,H_)); w0=TWO/3-.04
for n,(ti,c) in enumerate((("What really happened",None),("Equation (SFI)",s),("Boosted trees",t))):
    a=fig.add_axes([(n*(w0+.06))/TWO,(H_-.27-w0)/H_,w0/TWO,w0/H_]); base(a,(-2850,2950),(-2850,2950)); a.add_patch(plt.Rectangle((-2850,-2850),5800,5800,fc="white",ec="none",alpha=.45,zorder=.9))
    if c is None: a.scatter(*x[~o].T,s=17,fc="white",ec=OBS,lw=.8,zorder=5); a.scatter(*x[o].T,s=19,fc=OBS,ec="white",lw=.4,zorder=6)
    else: k=np.argsort(c); m_=a.scatter(*x[k].T,c=c[k],cmap=cm,vmin=0,vmax=vm,s=19,ec="#6b4a33",lw=.4,zorder=6)
    fig.text((n*(w0+.06)+.02)/TWO,(H_-.17)/H_,"abc"[n],fontweight="bold",fontsize=9); fig.text((n*(w0+.06)+.17)/TWO,(H_-.17)/H_,ti,fontsize=8.5)
    if c is None: a.legend(handles=[Line2D([],[],marker="o",lw=0,ms=4.6,mfc=OBS,mec="white",label="left the slope"),Line2D([],[],marker="o",lw=0,ms=4.2,mfc="white",mec=OBS,label="did not")],loc="center",bbox_to_anchor=(.55,.47),fontsize=7,frameon=False,handletextpad=.1)
    else:
        ca=a.inset_axes([.36,.46,.40,.035]); cb=fig.colorbar(m_,cax=ca,orientation="horizontal",ticks=[0,.4,.8]); cb.ax.set_xticklabels(["0","40","80%"],fontsize=6.3); cb.ax.tick_params(length=2,pad=1.5); cb.outline.set_linewidth(.5); a.text(.56,.53,"chance of leaving",transform=a.transAxes,ha="center",fontsize=6.6,zorder=9)
b=fig.add_axes([.075,.125,.915,.255]); bw=.25
for i_,(nm,l0,l1) in enumerate(REG):
    k=(lon>=l0)&(lon<l1); v=[o[k].mean(),s[k].mean(),t[k].mean()]; print(nm.replace("\n"," "),"n",k.sum(),"families",len(np.unique(z["fam"][k])),"real %.2f SFI %.2f trees %.2f tree forecasts %.2f"%(*v,z["treefc"][k].mean()))
    for q,(u,c) in enumerate(zip(v,(OBS,MOD,"#7a7f87"))): b.bar(i_+(q-1)*(bw+.02),100*u,bw,color=c); b.text(i_+(q-1)*(bw+.02),100*u+1.2,f"{100*u:.0f}",ha="center",va="bottom",fontsize=6.6)
assert sum(((lon>=l0)&(lon<l1)).sum() for _,l0,l1 in REG)==len(o)
b.set_xticks(range(len(REG)),[f"{nm}  ({((lon>=l0)&(lon<l1)).sum()})" for nm,l0,l1 in REG],fontsize=7); b.set_ylabel("left in 90 days, %",fontsize=7); b.tick_params(labelsize=7,length=0); b.set_ylim(0,75); b.spines[["top","right"]].set_visible(False); b.set_yticks([0,25,50,75])
fig.text(.003,.395,"d",fontweight="bold",fontsize=9); b.legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=l) for l,c in (("real",OBS),("equation (SFI)",MOD),("boosted trees","#7a7f87"))],loc="upper center",bbox_to_anchor=(.5,1.17),ncol=3,fontsize=7,frameon=False,handlelength=1)
save(fig,D+"leave_where_mockup")
