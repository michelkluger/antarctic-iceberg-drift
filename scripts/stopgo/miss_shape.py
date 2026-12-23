"""Shape of the misses of v8 for moving bergs, all four windows, against a Gaussian with the same mean and spread."""
import sys, json, numpy as np
from coastal import R,past
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
if __name__=="__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Segoe UI","font.size":12,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False})
    fig,ax=plt.subplots(2,2,figsize=(12.5,8.4),facecolor="#fcfcfb")
    for i,(h,L) in enumerate(((30,300),(90,750))):
        A=[]
        for w in "ABCF":
            z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v8{'' if h==30 else '_d90'}.npz",allow_pickle=True)); P=past(z["seg"],z["day0"],z["x0"]); k=np.hypot(*P.T)>=15; e=P[k]/np.hypot(*P[k].T)[:,None]; r=z["xe"][k]-gm(z["cl"][k].astype(float)); A.append(np.c_[(r*e).sum(1),r[:,1]*e[:,0]-r[:,0]*e[:,1]])
        A=np.concatenate(A); miss=np.hypot(*A.T); print(f"{h} d n={len(A)} median miss {np.median(miss):.1f} mean {miss.mean():.1f}")
        for j,t in enumerate(("Along its path","Sideways")):
            v=A[:,j]; m,s=v.mean(),v.std(); b=ax[i,j]; ed=np.linspace(-L,L,61); wd=ed[1]-ed[0]; n=np.histogram(v,ed)[0]/len(v)*100; g=np.linspace(-L,L,601)
            b.bar(ed[:-1]+wd/2,n,wd*.86,color="#2a78d6"); b.plot(g,100*wd*np.exp(-((g-m)/s)**2/2)/s/np.sqrt(2*np.pi),color="#0b0b0b",lw=2); b.axvline(0,color="#898781",lw=1,ls=(0,(3,3)),zorder=0)
            q=np.abs(v-m)/s; print(f"  {t}: mean {m:+.1f} median {np.median(v):+.1f} sd {s:.1f} | within 0.5 sd {np.mean(q<.5):.0%} (Gaussian 38%) | over 2 sd {np.mean(q>2):.1%} (4.6%) | over 3 sd {np.mean(q>3):.1%} (0.27%) | over 4 sd {np.mean(q>4):.2%} (0.006%) | off chart {np.mean(np.abs(v)>L):.1%}")
            b.set_title(f"{h} days: {t.lower()}",loc="left",fontweight="bold",fontsize=13); b.set_yticks([]); b.set_xlim(-L,L); b.set_xlabel(("km   (left: fell short,  right: went farther than forecast)" if j==0 else "km   (to either side of its path)"),color="#52514e"); b.tick_params(colors="#52514e",length=0)
    ax[0,0].text(28,ax[0,0].get_ylim()[1]*.86,"real misses",color="#0b0b0b"); ax[0,0].add_patch(plt.Rectangle((17,ax[0,0].get_ylim()[1]*.86),8,ax[0,0].get_ylim()[1]*.04,color="#2a78d6"))
    ax[0,0].annotate("Gaussian with the\nsame spread",(75,ax[0,0].get_ylim()[1]*.27),(130,ax[0,0].get_ylim()[1]*.5),color="#0b0b0b",arrowprops=dict(arrowstyle="-",color="#898781"))
    fig.suptitle("How far our forecasts miss: moving bergs, 1992–99 and 2010–26",x=.02,ha="left",fontsize=16,fontweight="bold"); fig.tight_layout(rect=(0,0,1,.97),h_pad=2.5); fig.savefig(R+"stopgo/miss_shape.png",dpi=130)
