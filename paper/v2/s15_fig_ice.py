"""Figure 4 (from the mockup scripts/stopgo/fig_ice.py): iceberg motion anomaly against ice motion anomaly, dense winter ice; same days against ice of the year after."""
import sys,os; os.chdir("C:/Users/miche/iceberg-drift/paper/v2"); sys.path.insert(0,"."); out=sys.argv[1]; sys.argv=sys.argv[:1]
s=open("s4_ice.py").read(); exec(s[:s.index("def two(q)")])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family":"Segoe UI","font.size":10.5,"axes.edgecolor":"#c2c2c2","xtick.color":"#666666","ytick.color":"#666666"}); INK,SEC="#191919","#666666"; cm=LinearSegmentedColormap.from_list("b",["#cce3fd","#84b9f3","#257de0","#0e3d7e"])
fig,axs=plt.subplots(1,2,figsize=(12,5.9),sharey=True,constrained_layout=True); L=100
for a_,u,t in ((axs[0],real,"a  Ice of the same days"),(axs[1],Ua[365,0],"b  Control: ice of one year later")):
    r=vcorr(u,Va,fam,k); q=k&np.isfinite(u).all(1)&np.isfinite(Va).all(1); X,Y=u[q].ravel(),Va[q].ravel(); print(t,r,"values outside the frame",round(100*np.mean((abs(X)>L)|(abs(Y)>L)),1),"%")
    h=a_.hexbin(X,Y,gridsize=34,extent=(-L,L,-L,L),mincnt=1,cmap=cm,bins="log",linewidths=.2); h.set_clim(1,300); a_.plot([-L,L],[-L,L],"--",color=SEC,lw=1.3); a_.plot([-L,L],[-L*r["slope"],L*r["slope"]],color="#f47230",lw=3)
    a_.set_xlim(-L,L); a_.set_ylim(-L,L); a_.set_aspect("equal"); a_.set_title(t,loc="left",fontsize=12.5,color=INK); a_.set_xlabel("Ice motion anomaly, km per 10 days",color=INK)
    a_.text(-95,94,f"correlation {r['corr']:.2f} ({r['lo']:.2f} to {r['hi']:.2f})\nslope {r['slope']:.2f}",va="top",color=INK,fontsize=11,bbox=dict(fc="white",ec="none",alpha=.85))
axs[0].set_ylabel("Iceberg motion anomaly, km per 10 days",color=INK); axs[0].text(70,78,"equal motion",color=SEC,rotation=45,ha="center",va="center",bbox=dict(fc="white",ec="none",alpha=.8,pad=1)); axs[0].text(97,30,"best fit",color=INK,ha="right",va="top",bbox=dict(fc="white",ec="none",alpha=.8,pad=1))
b=fig.colorbar(h,ax=axs,shrink=.8,pad=.01); b.set_label("Values per cell (log scale)",color=INK); b.outline.set_edgecolor("#c2c2c2"); fig.savefig(out,dpi=130,facecolor="white")
