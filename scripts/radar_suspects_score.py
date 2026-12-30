"""Score the blind radar labels of radar_suspects.py by the rule in PREREG.md, 2026-12-27."""
import json, numpy as np, pandas as pd
R="C:/Users/miche/iceberg-drift/"; L=json.load(open(R+"scripts/stopgo/radar_labels3.json"))["labels"]; K=pd.DataFrame(json.load(open(R+"raw/radar_chips3/key.json"))); K["lab"]=[L[str(n)] for n in K.n]
K["dec"]=K.lab!="U"; K["wrong"]=K.dec&(K.lab!=K.rec); rng=np.random.default_rng(0)
def ci(q):
    u,i=np.unique(q.fam.astype(str),return_inverse=True); a,b=np.bincount(i,q.wrong),np.bincount(i); J=rng.integers(0,len(u),(4000,len(u))); r=a[J].sum(1)/b[J].sum(1); return f"[{np.percentile(r,2.5):.0%}, {np.percentile(r,97.5):.0%}]"
s={}
for k in ("SPIKE","steady","LEAP","frozen"):
    q=K[(K.kind==k)&K.dec]; s[k]=q.wrong.mean(); print(f"{k:7s} cases {(K.kind==k).sum()} undecided {((K.kind==k)&~K.dec).sum()} | wrong {q.wrong.sum()} of {len(q)} = {s[k]:.0%} {ci(q)} families {q.fam.nunique()} | elsewhere {(q.lab=='E').sum()}")
for k,c in (("SPIKE","steady"),("LEAP","frozen")):
    q=K[(K.kind==k)&K.dec]; print(k,"ERROR" if s[k]>=.7 and len(q)>=10 and q.fam.nunique()>=5 and s[k]-s[c]>=.2 else "SUSPECT")
D=K[K.dec]; print("by ring distance"); print(D.groupby(["kind",pd.cut(D.sep,[0,20,30,70])],observed=True).wrong.agg(["sum","count"]).T.to_string())
print("reference 12 days or fresher"); print(D[D.refday<=12].groupby("kind").wrong.agg(["sum","count"]).T.to_string())
print(K[(K.kind.isin(["steady","frozen"])&K.wrong)|(K.lab=="E")][["n","kind","seg","date","rec","lab","sep"]].round(0).to_string(index=False))
print(D[D.kind.isin(["SPIKE","LEAP"])][["n","kind","wrong","seg","date","sep"]].sort_values(["kind","wrong"]).round(0).to_string(index=False))
