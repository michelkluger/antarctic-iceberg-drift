"""Is the slow month after a stop the keel dragging on the seabed? Rule in PREREG.md, 2026-12-23."""
import os, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); exec(open(os.path.join(HERE,"slow_state.py"),encoding="utf-8").read().split("# ---- part 1")[0])
from bathy import grid_at
G={k:v.astype(float) for k,v in np.load(os.path.join(HERE,"..","..","raw","bathy","depth_3031_10km.npz")).items()}; dep=lambda p:grid_at(np,G,"hs",p)
a=st[M.run.values]; P0=np.array([[np.interp(t[q]+i*H,t[q:en[k]],X[q:en[k],c]) for c in (0,1)] for q,i,k in zip(a,M.i.values,M.run.values)]); s=M.since.values; rel=np.isfinite(s)&ok
rest=np.full((len(M),2),np.nan)
for k in np.unique(M.run.values[rel]):
    q=st[k]; j=q-1
    while j>0 and sg[j-1]==sg[q] and on[j-1]: j-=1
    rest[M.run.values==k]=np.median(X[max(j,np.searchsorted(np.arange(q),j)):q],0)
h0=dep(P0); hr=np.where(np.isfinite(rest[:,0]),dep(np.nan_to_num(rest)),np.nan); room=h0-hr; far=np.hypot(*(P0-rest).T); B=np.digitize(s,[10,20,30,60]); e=rel&(s<60); F_=f
print(f"{e.sum()} moves 0-60 d after a release, {len(set(f[e]))} families, {M.run[e].nunique()} releases; resting depth quartiles {np.percentile(hr[e],[25,50,75]).round()} m; room over 100 m in {np.mean(room[e]>100):.0%}")
def bmean(j):
    U,i=np.unique(f[j],return_inverse=True); p,n=np.bincount(i,r[j]),np.bincount(i); J=rng.integers(0,len(U),(4000,len(U))); return "%.2f [%.2f, %.2f] (n=%d, %d fam)"%(np.exp(p.sum()/n.sum()),*np.exp(np.percentile(p[J].sum(1)/n[J].sum(1),[2.5,97.5])),len(j),len(U))
print("speed against the place's usual | room 100 m or less | more than 100 m")
for lab,k in [("0-10 d",rel&(B==0)),("10-20 d",rel&(B==1)),("20-30 d",rel&(B==2)),("30-60 d",rel&(B==3)),("60+ d",rel&(B==4))]: print(f"  {lab:8s} {bmean(np.flatnonzero(k&(room<=100)))} | {bmean(np.flatnonzero(k&(room>100)))}")
print("by room (m), days 0-30:"," | ".join(f"{lo} to {hi}: {bmean(np.flatnonzero(rel&(s<30)&(room>lo)&(room<=hi)))}" for lo,hi in ((-9999,-50),(-50,50),(50,200),(200,500),(500,9999)) if (rel&(s<30)&(room>lo)&(room<=hi)).sum()>20))
def coef(j,x,extra=()):                                                           # family bootstrap of the coefficient of x, time bins (and more) held equal
    D=np.column_stack([x[j]]+[(B[j]==q)*1. for q in range(4)]+[v[j] for v in extra]); U,i=np.unique(f[j],return_inverse=True); GG=np.zeros((len(U),D.shape[1],D.shape[1])); g=np.zeros((len(U),D.shape[1])); np.add.at(GG,i,D[:,:,None]*D[:,None]); np.add.at(g,i,D*r[j][:,None])
    J=np.random.default_rng(1).integers(0,len(U),(3000,len(U))); b=np.linalg.solve(GG[J].sum(1)+1e-6*np.eye(D.shape[1]),g[J].sum(1)[...,None])[:,0,0]; return np.linalg.solve(GG.sum(0)+1e-6*np.eye(D.shape[1]),g.sum(0))[0],b
sh=lambda c:"%+.2f [%+.2f, %+.2f]"%(c[0],*np.percentile(c[1],[2.5,97.5]))
j=np.flatnonzero(e); x=(room>100)*1.; ld=np.log(np.clip(h0,50,None)); lf=np.log(np.nan_to_num(far,nan=1.)+5)
print("effect of more than 100 m of room on log speed (0.69 = twice as fast), days 0-60:"); c1=coef(j,x); c2=coef(j,x,(lf,)); c3=coef(j,x,(lf,ld)); print("  time held equal",sh(c1),"| and distance",sh(c2),"| and depth itself",sh(c3))
prev=np.r_[np.nan,r[:-1]]; prev[M.i.values==0]=np.nan; j2=j[np.isfinite(prev[j])]; print("  and the speed of the move before (n=%d)"%len(j2),sh(coef(j2,x,(lf,ld,np.nan_to_num(prev)))))
runs=np.unique(M.run.values[e]); hk={k:hr[M.run.values==k][0] for k in runs}; od=np.array(sorted(runs,key=lambda k:hk[k])); W=[]
for q in range(20):                                                               # swapped: the resting depth of another release among the 20 nearest in depth order
    pr=np.random.default_rng(q); sw={}
    for i,k in enumerate(od): c_=[u for u in range(max(0,i-60),min(len(od),i+61)) if od[u]!=k]; sw[k]=hk[od[pr.choice(c_)]]
    y=np.zeros(len(M)); y[e]=[(h0[i]-sw[M.run.values[i]])>100 for i in np.flatnonzero(e)]; W.append((coef(j,y*1.),coef(j,y*1.,(lf,ld))))
for lab,c,q in (("time held equal",c1,0),("time, distance, depth held equal",c3,1)): m=np.mean([w[q][0] for w in W]); mb=np.mean([w[q][1] for w in W],0); print(f"  swapped resting depth, {lab}: {m:+.2f} | true minus swapped {sh((c[0]-m,c[1]-mb))}")
hv=np.flatnonzero(e&~np.isin(f,["B15","B09"])); print("  without B15, B09: time held equal",sh(coef(hv,x)),"| all held equal",sh(coef(hv,x,(lf,ld))))
print("  slope per doubling of depth, time and distance held equal",sh(tuple(np.log(2)*q for q in coef(j,ld,(lf,)))))
