"""Figure: forecast error of each version against the current model, 2010-2014, moving icebergs. usage: python score_dev.py I TAGS | fig_versions.py OUT.png (reads the score_dev table)"""
import sys, re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
N={"base_typical":"Seabed and ice only","c60_typical":"+ current from the wrong place (60° off)","c180_typical":"+ current from the wrong place (180° off)","c_typical":"+ ocean current","wc_typical":"+ ocean current and wind","wc_first10":"Actual ice known for 10 days","wc_real":"Actual ice and wind known throughout"}
T={}
for l in sys.stdin:
    q=l.split()
    if len(q)>5 and q[1] in N: T[q[1]]=[tuple(map(float,m)) for m in re.findall(r"([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]",l)]
assert set(T)==set(N),set(N)-set(T)
BL,MU,INK,GR,OR="#2a78d6","#52514e","#0b0b0b","#a3a19a","#eb6834"; plt.rcParams.update({"font.family":"Segoe UI","font.size":11})
fig,ax=plt.subplots(1,2,figsize=(10.4,4.6),sharey=True,facecolor="#fcfcfb"); K=list(N); Y=[8,7,6,5,4,2.4,1.4]
for a,j,t in zip(ax,(0,2),("30 days ahead","90 days ahead")):
    a.set_facecolor("#fcfcfb"); a.axvline(0,color=MU,lw=1)
    for k,y in zip(K,Y):
        m,lo,hi=T[k][j]; c=OR if y<3 else BL if k in("c_typical","wc_typical") else GR
        a.plot([lo,hi],[y,y],color=c,lw=2,alpha=.55); a.plot(m,y,"o",color=c,ms=9); a.text(m,y+.24,f"{m:+.0f}%",ha="center",va="bottom",color=INK,fontsize=10)
    a.set_title(t,loc="left",fontsize=11,color=MU); a.set_ylim(.8,8.9); a.grid(axis="x",color="#e4e3df",lw=.8); a.set_axisbelow(True); a.tick_params(colors=MU,length=0); [v.set_visible(False) for v in a.spines.values()]
    a.set_xlabel("Forecast error against the current model (%)\n← better      worse →",color=MU)
ax[0].set_yticks(Y,[N[k] for k in K]); ax[0].text(-.02,3.2,"Not forecasts:",transform=ax[0].get_yaxis_transform(),ha="right",va="center",color=OR,fontsize=10,fontweight="bold")
fig.suptitle("The new model only works with the ocean current from the right place",x=.01,ha="left",fontsize=14,fontweight="bold",color=INK); fig.tight_layout(); fig.savefig(sys.argv[1],dpi=150)
