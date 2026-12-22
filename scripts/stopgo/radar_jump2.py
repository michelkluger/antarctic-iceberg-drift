"""Fresh-case test of the frozen rule (share >= 0.5). Was exploratory in radar_jump.py: does one big daily jump give away a false release? Labels from radar_labels.json."""
src=open("C:/Users/miche/iceberg-drift/scripts/stopgo/summer.py",encoding="utf-8").read(); exec(src[:src.index('print("long-stuck starts"')])
import json
from sklearn.metrics import roc_auc_score
Lb=json.load(open(R+"scripts/stopgo/radar_labels2.json"))["labels"]; K=pd.DataFrame(json.load(open(R+"raw/radar_chips2/key.json"))); K["lab"]=[Lb[str(n)] for n in K.n]; print(pd.crosstab(K.leave.map({True:"leaver",False:"stayer"}),K.lab)); K=K[K.leave&K.lab.isin(list("GMSN"))]; nmx=d.name.astype(str).values; rows=[]
for k in K.itertuples():
    j=np.flatnonzero((nmx==k.name)&(dy>=k.t0-1)&(dy<=k.t0+40)); j=j[np.argsort(dy[j])]; p,t=X[j],dy[j]; s=np.hypot(*np.diff(p,axis=0).T); g=np.diff(t); far=np.hypot(*(p-p[0]).T); q=int(np.argmax(far>25)); s=s[:q+3]; g=g[:q+3]
    rows.append(dict(fam=k.fam,name=k.name,lab=k.lab,real=k.lab in "GM",summer=k.month in(10,11,12,1,2,3),jump=s.max(),share=s.max()/max(far.max(),1),gap=int(g[s.argmax()]),after=float(np.median(np.hypot(*np.diff(p[q:],axis=0).T))) if len(p)>q+3 else np.nan))
Q=pd.DataFrame(rows); print(Q.groupby("lab")[["jump","share","gap","after"]].median().round(2)); 
for c in ("jump","share"): print(c,"tells false from real, AUC",round(roc_auc_score(~Q.real,Q[c]),2))
for th in (15,20,25,30): a=Q.jump>th; print(f"jump > {th} km in one step: false {a[~Q.real].mean():.0%} of {(~Q.real).sum()}, real {a[Q.real].mean():.0%} of {Q.real.sum()}")
def rate(q,a):
    u,i=np.unique(q.fam.astype(str),return_inverse=True); n,m=np.bincount(i,a[q.index]*1.),np.bincount(i); J=np.random.default_rng(0).integers(0,len(u),(4000,len(u))); r=n[J].sum(1)/m[J].sum(1); return f"{a[q.index].mean():.0%} [{np.percentile(r,2.5):.0%},{np.percentile(r,97.5):.0%}] of {len(q)}"
a=Q.share>=.5; c=Q[Q.lab!="N"]
print("RULE share >= 0.5: caught false (still there)",rate(c[~c.real],a),"| no berg there",rate(Q[Q.lab=="N"],a),"| real wrongly flagged",rate(Q[Q.real],a),"| clear leavers real",f"{c.real.mean():.0%}")
for s in (True,False): k=c[c.summer==s]; print("  ","Oct-Mar" if s else "Apr-Sep","real",f"{k.real.mean():.0%} of {len(k)}")
print(Q.sort_values("share")[["name","lab","share","jump","gap"]].round(2).to_string(index=False))
