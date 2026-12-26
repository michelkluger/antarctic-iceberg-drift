"""Chance that a giant arriving off the Brunt Ice Shelf goes onto the southern shelf, against ice speed towards it. Logistic fit, 95% band from resampling families. Data: brunt_ice.py."""
import sys; sys.argv=sys.argv[:1]
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.optimize import minimize
K=pd.read_parquet("C:/Users/miche/iceberg-drift/paper/v3/out/brunt_vec.parquet"); K=K[K.push.notna()].reset_index(drop=True); v,s=K.push.values,K.s.values.astype(float); rg=np.random.default_rng(5)
def fit(v,s): return minimize(lambda b:np.logaddexp(0,b[0]+b[1]*v).sum()-(s*(b[0]+b[1]*v)).sum(),[-2,.5],method="L-BFGS-B",bounds=[(-15,15),(-5,5)]).x
P=lambda b,x:1/(1+np.exp(-(b[0]+b[1]*x))); b0=fit(v,s); F=K.family.unique(); ix=[np.flatnonzero(K.family==f) for f in F]; B=[]
for _ in range(2000):
    j=np.concatenate([ix[a] for a in rg.integers(0,len(F),len(F))])
    if 0<s[j].sum()<len(j): B.append(fit(v[j],s[j]))
B=np.array(B); x=np.linspace(-7.3,7.5,300); lo,hi=np.percentile([P(b,x) for b in B],[2.5,97.5],axis=0)
print("slope",b0.round(2),"95%",np.percentile(B[:,1],[2.5,97.5]).round(2),"share of resamples above 0",(B[:,1]>0).mean().round(3))
for q in (-1,0,2,4,6): k=[P(b,q) for b in B]; print(q,"km/day chance",round(100*P(b0,q)),"%",(100*np.percentile(k,[2.5,97.5])).round().tolist())
k=v>-3; b1=fit(v[k],s[k]); print("without the outlier below -3:",b1.round(2),(~k).sum(),[round(100*P(b1,q)) for q in (0,2,4,6)])
C="#1f77b4"; fig,a=plt.subplots(figsize=(5.2,3.5)); a.fill_between(x,100*lo,100*hi,color=C,alpha=.16,lw=0); a.plot(x,100*P(b0,x),color=C,lw=2)
jt=rg.uniform(-2.2,2.2,len(v)); sh=s==1; a.scatter(v[sh],104+jt[sh],s=20,color=C,ec="white",lw=.5,zorder=4,clip_on=False); a.scatter(v[~sh],-4+jt[~sh],s=20,color="#8b959e",ec="white",lw=.5,zorder=4,clip_on=False)
a.text(-7.2,104,f"went onto the shelf ({int(sh.sum())})",va="center",fontsize=7.5,color=INK); a.text(7.6,-4,f"did not ({int((~sh).sum())})",ha="right",va="center",fontsize=7.5,color=INK)
a.axvline(0,color="#b9c6ce",lw=.8,zorder=0); a.set(xlim=(-7.5,7.7),ylim=(-9,109),xlabel="Speed of the ice towards the southern shelf (km/day)",ylabel="Chance of going onto the shelf (%)"); a.set_yticks(range(0,101,25)); a.set_xticks(range(-6,8,2))
for p in ("top","right"): a.spines[p].set_visible(False)
fig.tight_layout(); save(fig,D+"brunt_prob")
