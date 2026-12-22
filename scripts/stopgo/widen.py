"""Stretch factor for the 90% areas of hykg-r, learned on 2014-17, 2010-13, 1992-99, checked on the left-out window and on 2026. Rules in PREREG.md."""
import json, numpy as np
src=open("C:/Users/miche/iceberg-drift/scripts/stopgo/score_real.py",encoding="utf-8").read(); exec(src[:src.index('print("== corrected')])
def stat(z,k):                                                                   # stretch each case needs for its real position to sit on the 90% ellipse; and the ellipse's equal-area radius
    c=z["cl"][k].astype(float); m=c.mean(1); V=np.array([np.cov(a.T)+np.eye(2)*1e-3 for a in c]); I=np.linalg.inv(V); p9=np.percentile(np.einsum("nki,nij,nkj->nk",c-m[:,None],I,c-m[:,None]),90,axis=1); u=z["xe"][k]-m
    return np.sqrt(np.einsum("ni,nij,nj->n",u,I,u)/p9),np.sqrt(np.sqrt(np.linalg.det(V))*p9),c,m,z["xe"][k]
def wq(vals,q=.9):                                                               # q-quantile with every window weighted equally
    v=np.concatenate(vals); w=np.concatenate([np.full(len(a),1/len(a)) for a in vals]); o=np.argsort(v); cw=np.cumsum(w[o])/w.sum(); return max(1.0,float(v[o][np.searchsorted(cw,q)]))
def cov(r,k,f,n=4000):
    h=(r<=k)*1.; u,i=np.unique(f,return_inverse=True); a,b=np.bincount(i,h),np.bincount(i); J=np.random.default_rng(0).integers(0,len(u),(n,len(u))); q=a[J].sum(1)/b[J].sum(1); return f"{h.mean():.0%} [{np.percentile(q,2.5):.0%},{np.percentile(q,97.5):.0%}]",h.mean()
assert wq([np.arange(1,101.)])==90 and wq([np.zeros(5)])==1
N=pd.read_parquet(NW+"nic_real.parquet"); GN={s:(g.day.values,g[["x","y"]].values) for s,g in N.groupby("seg")}; RL=set(zip(N.seg[N.real],N.day[N.real])); FN=N.groupby("seg").family.first(); S0=(pd.Timestamp("2026-05-01")-pd.Timestamp("1976-01-01")).days; K={}
for d,sf,dn in ((30,"",28),(90,"_d90",91)):
    W={}
    for w in "ABC":
        z=dict(np.load(f"{S}detail_x_{w}_{w}_m_rr1{sf}.npz",allow_pickle=True)); seg,day=z["seg"].astype(str),z["day0"].astype(int); past=np.hypot(*(z["x0"]-look(G,seg,day,-30)).T); f=FAM.reindex(seg).to_numpy(object).astype(str); W[w]=(z,{"moving":past>=15,"stuck":past<15},f)
    z=dict(np.load(f"{NW}detail_x_N_N_rr1_d{dn}.npz",allow_pickle=True)); seg,day=z["seg"].astype(str),z["day0"].astype(int); keep=np.array([s in GN and t>=S0 and (s,t) in RL and (s,t+dn) in RL for s,t in zip(seg,day)]); past=np.full(len(seg),np.nan); past[keep]=np.hypot(*(z["x0"][keep]-look(GN,seg[keep],day[keep],-28)).T); fN=np.array([str(FN.get(s,s)) for s in seg]); NN=(z,{"moving":keep&(past>=15),"stuck":keep&(past<15)},fN)
    for st in ("moving","stuck"):
        T={w:stat(W[w][0],W[w][1][st]) for w in "ABC"}; k=wq([T[w][0] for w in "ABC"]); K[f"{st}{d}"]=round(k,2); out=[]; b0=[]; b1=[]
        for w in "ABC":
            kl=wq([T[q][0] for q in "ABC" if q!=w]); f=W[w][2][W[w][1][st]]; a,b=cov(T[w][0],1,f),cov(T[w][0],kl,f); b0.append(a[1]); b1.append(b[1]); out.append(f"{w} {a[0]} -> {b[0]} (k {kl:.2f}, radius {np.median(T[w][1]):.0f} -> {np.median(T[w][1])*kl:.0f} km)")
        e0,e1=np.abs(np.array(b0)-.9).mean(),np.abs(np.array(b1)-.9).mean(); r,rad,c,m,xe=stat(NN[0],NN[1][st]); fk=NN[2][NN[1][st]]
        print(f"{d}d {st}: k={k:.2f} | "+"; ".join(out)+f" | mean gap to 90% {e0:.1%} -> {e1:.1%} | rule {'PASS' if e1<e0 and max(b1)<=.96 else 'FAIL'}"); print(f"    2026 ({dn} d, n={len(r)}): {cov(r,1,fk)[0]} -> {cov(r,k,fk)[0]}, radius {np.median(rad):.0f} -> {np.median(rad)*k:.0f} km")
        if st=="moving":
            for w in "ABC": _,_,c,m,xe=T[w]; print(f"    paths stretched, energy {w}",show(cib(es(m[:,None]+k*(c-m[:,None]),xe),es(c,xe),W[w][2][W[w][1][st]])))
            _,_,c,m,xe=stat(NN[0],NN[1][st]); print("    paths stretched, energy 2026",show(cib(es(m[:,None]+k*(c-m[:,None]),xe),es(c,xe),fk)))
print(K)   # factors in use: widen.json (stuck bergs use the circle from widen_stuck.py)
