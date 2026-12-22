"""Exploratory: does one big daily jump give away a false release? Labels from radar_labels.json."""
src=open("C:/Users/miche/iceberg-drift/scripts/stopgo/summer.py",encoding="utf-8").read(); exec(src[:src.index('print("long-stuck starts"')])
import json
from sklearn.metrics import roc_auc_score
Lb=json.load(open(R+"scripts/stopgo/radar_labels.json"))["labels"]; K=pd.DataFrame(json.load(open(R+"raw/radar_chips/key.json"))); K["lab"]=[Lb[str(n)] for n in K.n]; K=K[K.leave&K.lab.isin(list("GMSN"))]; nmx=d.name.astype(str).values; rows=[]
for k in K.itertuples():
    j=np.flatnonzero((nmx==k.name)&(dy>=k.t0-1)&(dy<=k.t0+40)); j=j[np.argsort(dy[j])]; p,t=X[j],dy[j]; s=np.hypot(*np.diff(p,axis=0).T); g=np.diff(t); far=np.hypot(*(p-p[0]).T); q=int(np.argmax(far>25)); s=s[:q+3]; g=g[:q+3]
    rows.append(dict(name=k.name,lab=k.lab,real=k.lab in "GM",summer=k.month in(10,11,12,1,2,3),jump=s.max(),share=s.max()/max(far.max(),1),gap=int(g[s.argmax()]),after=float(np.median(np.hypot(*np.diff(p[q:],axis=0).T))) if len(p)>q+3 else np.nan))
Q=pd.DataFrame(rows); print(Q.groupby("lab")[["jump","share","gap","after"]].median().round(2)); 
for c in ("jump","share"): print(c,"tells false from real, AUC",round(roc_auc_score(~Q.real,Q[c]),2))
for th in (15,20,25,30): a=Q.jump>th; print(f"jump > {th} km in one step: false {a[~Q.real].mean():.0%} of {(~Q.real).sum()}, real {a[Q.real].mean():.0%} of {Q.real.sum()}")
# season ratio with the share of real releases measured by radar in each half-year (families resampled together)
yy=L_&(dy>=(pd.Timestamp("2014-10-15")-pd.Timestamp("1976-01-01")).days); f_=fa; KK=Q.copy(); KK["fam"]=[FAM.reindex([s]).iloc[0] if False else n for s,n in zip(KK.name,KK.name)]
rs=(n1[yy&su]>25).mean(),(n1[yy&~su]>25).mean(); sh=[Q[(Q.summer==s)].real.mean() for s in (True,False)]; print(f"since Oct 2014, chance to leave in 30 d: Oct-Mar {rs[0]:.3f}, Apr-Sep {rs[1]:.3f}, ratio {rs[0]/rs[1]:.1f}; real share incl. wrong-place cases {sh[0]:.0%} / {sh[1]:.0%}; corrected {rs[0]*sh[0]:.3f} / {rs[1]*sh[1]:.3f}, ratio {rs[0]*sh[0]/(rs[1]*sh[1]):.1f}")
for th in (.5,.6,.7,.8,.9): a=Q.share>=th; print(f"share >= {th}: false {a[~Q.real].mean():.0%} of {(~Q.real).sum()}, real wrongly flagged {a[Q.real].mean():.0%} of {Q.real.sum()}, accuracy {(a==~Q.real).mean():.0%}")
print(Q.sort_values("share")[["name","lab","share","jump","gap"]].round(2).to_string(index=False))
