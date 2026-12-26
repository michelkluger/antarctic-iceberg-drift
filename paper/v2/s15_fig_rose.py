"""Figure 3 (from the mockup scripts/stopgo/fig_rose.py): directions of 10-day moves relative to the depth contour, moving bergs, real seabed against seabed from elsewhere."""
import sys,os; os.chdir("C:/Users/miche/iceberg-drift/paper/v2"); sys.path.insert(0,".")
s=open("s3_drift.py").read(); exec(s[:s.index('print("share-of-direction')])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Segoe UI","font.size":10}); INK,SEC="#191919","#666666"; N=24; ed=np.linspace(-np.pi,np.pi,N+1)-np.pi/N; ce=(ed[:-1]+ed[1:])/2
def share(v,B):                                   # left = along the contour with shallow water on the left (west), down = to shallow water
    x,y=-(v*B).sum(1),-(-v[:,0]*B[:,1]+v[:,1]*B[:,0]); t=(np.arctan2(y,x)+np.pi/N+np.pi)%(2*np.pi)-np.pi-np.pi/N; return np.histogram(t,ed)[0]/len(t)*100
fig,axs=plt.subplots(1,3,figsize=(12.5,5.2),subplot_kw=dict(projection="polar"),constrained_layout=True)
for a_,(lab,k) in zip(axs,(("Under 500 m",dep<500),("1,000–2,000 m",(dep>=1000)&(dep<2000)),("Over 3,500 m",dep>=3500))):
    k=k&ok&big; h=share(V[k],A[k]); c=np.mean([share(V[k&(n>.5)],B[k&(n>.5)]) for B,n in ctl],0); w=np.cos(ce)<-.85; print(lab,"n",k.sum(),"families",len(set(fam[k])),"west within about 30 deg",round(h[w].sum()),"control",round(c[w].sum()),"max",h.max().round(1))
    a_.bar(ce,h,width=2*np.pi/N*.88,color="#257de0",zorder=2); a_.plot(np.r_[ce,ce[0]],np.r_[c,c[0]],color=INK,lw=1.6,zorder=3); assert h.max()<30; a_.set_ylim(0,30); a_.set_yticks([10,20,30]); a_.set_yticklabels(["10%","20%",""],color=SEC,fontsize=8); a_.set_rlabel_position(52); a_.set_xticks([0,np.pi/2,np.pi,3*np.pi/2]); a_.set_xticklabels(["east","deeper","west","shallower"],color=SEC); a_.grid(color="#e7e7e7"); a_.spines["polar"].set_color("#c2c2c2"); a_.set_title(f"{lab}\n{k.sum():,} moves",color=INK,fontsize=12)
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#257de0",label="observed seabed"),Line2D([],[],color=INK,lw=1.6,label="control: seabed from another longitude")],loc="outside lower center",ncol=2,frameon=False)
fig.savefig(sys.argv[1],dpi=130,facecolor="white")
