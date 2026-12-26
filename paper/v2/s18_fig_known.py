"""Supplement figure: numbers put into simulated tracks against the numbers the fit returns, with exact tracks and with the frozen positions of the recorded tracks (scripts/stopgo/fake_freeze.py)."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v2")
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Segoe UI","font.size":10,"axes.edgecolor":"#c2c2c2"}); INK,SEC="#191919","#666666"
V=lambda p:(lambda z:np.r_[z["c"].astype(float),np.diag(z["D"]).astype(float)])(np.load(R+f"out/forces/{p}/exp_A_A_m_cf.npz",allow_pickle=True)); T=V("stopgo"); n=pd.read_csv(OUT+"model_terms.csv").term.tolist(); assert len(n)==len(T)==37
grp=lambda s:3 if s.startswith("push D") else 2 if s.startswith("fast") else 1 if s.startswith("slow") or "shallow" in s else 0
g=np.array([grp(s) for s in n]); C=["#257de0","#00a37f","#f47230",INK]; Lb=["terms for all icebergs","shallow-water and slow-iceberg terms","fast-iceberg terms","random pushes D"]; M="osDP"
fig,axs=plt.subplots(1,2,figsize=(12,6.9),sharey=True,constrained_layout=True)
for a,(t,p) in zip(axs,(("a  Exact simulated tracks","exact"),("b  With the frozen positions of the recorded tracks","froz"))):
    F=[V(f"fake_{p}{s}") for s in (0,1)]; a.plot([-30,30],[-30,30],"--",color=SEC,lw=1.2)
    for q in range(4):
        for f in F: a.plot(T[g==q],f[g==q],M[q],color=C[q],ms=7,alpha=.7,mec="white",mew=.6,label=Lb[q] if f is F[0] else None)
    m=np.mean(F,0); print(p,"D fitted/true",[round(x[35:].mean()/T[35:].mean(),2) for x in F],"wrong sign, |true|>0.3:",[(n[i],T[i].round(2),[x[i].round(2) for x in F]) for i in range(37) if abs(T[i])>.3 and all(T[i]*x[i]<0 for x in F)],"r",[np.corrcoef(T[:35],x[:35])[0,1].round(3) for x in F],"median |error|",[np.median(abs(x-T)[:35]).round(3) for x in F]); print(pd.DataFrame(dict(n=n,T=T,a=F[0],b=F[1])).round(3).to_string() if p=="exact" else "")
    a.set_xscale("symlog",linthresh=.3); a.set_yscale("symlog",linthresh=.3); a.set_xlim(-30,30); a.set_ylim(-30,30); a.set_aspect("equal"); tk=[-10,-3,-1,-.3,0,.3,1,3,10]; a.set_xticks(tk,[f"{x:g}".replace("-","−") for x in tk]); a.set_yticks(tk,[f"{x:g}".replace("-","−") for x in tk]); a.minorticks_off(); a.grid(color="#eeeeee"); a.set_axisbelow(True); a.set_title(t,loc="left",fontsize=12,color=INK); a.set_xlabel("Value used in the simulation",color=INK)
    i=n.index("fast: down slope"); a.annotate("push down the slope,\nfast icebergs",(T[i],F[0][i]),(1.3,-6),color=INK,fontsize=9,arrowprops=dict(arrowstyle="-",color=SEC))
axs[0].set_ylabel("Value returned by the fit",color=INK); axs[0].legend(loc="upper left",frameon=False,fontsize=9); fig.savefig(sys.argv[1],dpi=130,facecolor="white")
