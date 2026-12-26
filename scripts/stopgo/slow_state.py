"""Is "slow" a state a free berg is in, or a slow place / ordinary ups and downs? Tracks only. Rule in PREREG.md, 2026-12-23. usage: slow_state.py [power]"""
import sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from why_stops import spells,R
rng=np.random.default_rng(0); H=10
d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); d=d[pd.to_datetime(d.day,unit="D",origin="1976-01-01").dt.year<=2013].reset_index(drop=True)
on,_=spells(d); sg=d.seg.to_numpy(object); t=d.day.values.astype(float); X=d[["x","y"]].values; fam=d.family.to_numpy(object).astype(str)
new=np.r_[True,(sg[1:]!=sg[:-1])|(np.diff(t)>5)|(on[1:]!=on[:-1])]; st=np.flatnonzero(new); en=np.r_[st[1:],len(d)]; rows=[]
for q,(a,b) in enumerate(zip(st,en)):                                             # free runs, cut into 10-day moves
    if on[a] or t[b-1]-t[a]<H: continue
    rel=a>0 and sg[a-1]==sg[a] and on[a-1] and t[a]-t[a-1]<=5; stp=b<len(d) and sg[b]==sg[a] and on[b] and t[b]-t[b-1]<=5
    g=np.arange(t[a],t[b-1]+.5,H); P=np.stack([np.interp(g,t[a:b],X[a:b,c]) for c in (0,1)],1)
    for i in range(len(g)-1): rows.append((q,i,fam[a],g[i]+H/2,*(P[i]+P[i+1])/2,np.hypot(*(P[i+1]-P[i])),g[i]-t[a] if rel else np.nan,t[b-1]-g[i+1] if stp else np.nan))
M=pd.DataFrame(rows,columns="run i fam day x y km since before".split()); z=np.log(M.km.values+3); xy=M[["x","y"]].values; f=M.fam.values.astype(str)
usual=~(M.since.values<60)&~(M.before.values<30); T=cKDTree(xy); r=np.full(len(M),np.nan)
for i,nb in enumerate(T.query_ball_point(xy,200)):
    nb=np.array(nb); nb=nb[(f[nb]!=f[i])&usual[nb]]
    if len(nb)>=10 and len(set(f[nb]))>=3: w=np.exp(-((xy[nb]-xy[i])**2).sum(1)/(2*75**2)); r[i]=z[i]-(w*z[nb]).sum()/w.sum()
M["r"]=r; ok=np.isfinite(r); print(f"{len(M)} ten-day free moves, {ok.sum()} with a usual speed from other families, {len(set(f[ok]))} families, {M.run.nunique()} free runs")
# ---- part 1
rr=r.copy(); seqs=[]; last=None
run=M.run.values; brk=np.r_[True,(run[1:]!=run[:-1])|~ok[1:]|~ok[:-1]]; s0=np.flatnonzero(brk); s1=np.r_[s0[1:],len(M)]
seqs=[np.arange(a,b) for a,b in zip(s0,s1) if b-a>=4]; F=np.array([f[s[0]] for s in seqs]); print(f"part 1: {len(seqs)} unbroken pieces of 40 days or more, {sum(len(s)-2 for s in seqs)} scored moves, {len(set(F))} families")
def pack(V):                                                                      # list of series -> y (S,T), design (S,T,3), mask
    L=max(len(v) for v in V)-2; Y=np.zeros((len(V),L)); Z=np.zeros((len(V),L,3)); m=np.zeros((len(V),L),bool)
    for i,v in enumerate(V): n=len(v)-2; Y[i,:n]=v[2:]; Z[i,:n]=np.c_[np.ones(n),v[1:-1],v[:-2]]; m[i,:n]=True
    return Y,Z,m
def emis(p,Y,Z,m):
    e=np.stack([-.5*((Y-Z@p["b"][k])/p["s"][k])**2-np.log(p["s"][k])-.919 for k in (0,1)],-1); return np.where(m[...,None],e,0.)
def fb(p,Y,Z,m,back=True):
    E=emis(p,Y,Z,m); mx=E.max(-1,keepdims=True); E=np.exp(E-mx); S,L=Y.shape; al=np.zeros((S,L,2)); c=np.ones((S,L)); A=p["A"]
    for j in range(L):
        a=(p["pi"][None] if j==0 else al[:,j-1]@A)*E[:,j]; a=np.where(m[:,j,None],a,al[:,j-1] if j else a); c[:,j]=np.where(m[:,j],a.sum(1),1.); al[:,j]=a/np.where(m[:,j],c[:,j],1.)[:,None]
    ll=(np.log(c)+np.where(m,mx[...,0],0)).sum(1)
    if not back: return ll
    be=np.ones((S,L,2)); xi=np.zeros((2,2))
    for j in range(L-2,-1,-1):
        v=E[:,j+1]*be[:,j+1]/c[:,j+1,None]; g=m[:,j+1]; be[:,j]=np.where(g[:,None],v@A.T,1.); xi+=np.einsum("sa,ab,sb->ab",al[g,j],A,v[g])
    ga=al*be*m[...,None]; return ll,ga,xi
def fit(V,stay,it=150):
    Y,Z,m=pack(V); y=Y[m]; ZZ=Z[m]; b0=np.linalg.lstsq(ZZ,y,rcond=None)[0]; e=y-ZZ@b0; sd=e.std(); best=None
    for off in (.6,1.2):
        p=dict(b=np.array([b0-[off*sd,0,0],b0+[.4*sd,0,0]]),s=np.array([sd,.8*sd]),pi=np.array([.3,.7]),A=np.array([[.8,.2],[.1,.9]]) if stay else np.array([[.3,.7],[.3,.7]])); old=-np.inf
        for _ in range(it):
            ll,ga,xi=fb(p,Y,Z,m); L=ll.sum()
            for k in (0,1): g=ga[...,k][m]; W=ZZ*g[:,None]; p["b"][k]=np.linalg.solve(W.T@ZZ+1e-6*np.eye(3),W.T@y); p["s"][k]=max(np.sqrt((g*(y-ZZ@p["b"][k])**2).sum()/g.sum()),.1)
            if stay: p["pi"]=ga[:,0].sum(0)/ga[:,0].sum(); p["A"]=(xi+1e-3)/(xi+1e-3).sum(1,keepdims=True)
            else: q=ga.sum((0,1)); q=q/q.sum(); p["pi"]=q; p["A"]=np.array([q,q])
            if L-old<1e-3: break
            old=L
        if best is None or L>best[0]: best=(L,p)
    return best[1]
def heldout(V,F,folds=8):
    U=np.random.default_rng(1).permutation(np.unique(F)); G={u:i%folds for i,u in enumerate(U)}; fo=np.array([G[u] for u in F]); out=np.zeros(len(V))
    for h in range(folds):
        tr=[v for v,o in zip(V,fo) if o!=h]; te=[v for v,o in zip(V,fo) if o==h]; out[fo==h]=fb(fit(tr,True),*pack(te),back=False)-fb(fit(tr,False),*pack(te),back=False)
    return out
def boot(num,den,F,n=4000):
    U,i=np.unique(F,return_inverse=True); a,b=np.bincount(i,num),np.bincount(i,den); J=rng.integers(0,len(U),(n,len(U))); return a.sum()/b.sum(),*np.percentile(a[J].sum(1)/b[J].sum(1),[2.5,97.5])
V=[r[s] for s in seqs]; n=np.array([len(v)-2. for v in V]); gain=heldout(V,F); print("  held-out gain of 'state' over 'drawn anew', per 1000 moves: %+.1f [%+.1f, %+.1f]"%tuple(1000*q for q in boot(gain,n,F)))
hv=~np.isin(F,["B15","B09"]); print("  without B15, B09: %+.1f [%+.1f, %+.1f]"%tuple(1000*q for q in boot(gain[hv],n[hv],F[hv])))
pm=fit(V,False); sims=[]
for q in range(3):
    W=[]
    for v in V:
        w=list(v[:2])
        for _ in range(len(v)-2): k=int(rng.random()<pm["pi"][1]); w.append(float(pm["b"][k]@[1,w[-1],w[-2]]+pm["s"][k]*rng.normal()))
        W.append(np.array(w))
    gs=heldout(W,F); sims.append(gs); print("  control, tracks simulated without a state: %+.1f [%+.1f, %+.1f]"%tuple(1000*q for q in boot(gs,n,F)),flush=True)
print("  real minus control: %+.1f [%+.1f, %+.1f]"%tuple(1000*q for q in boot(gain-np.mean(sims,0),n,F)))
p=fit(V,True); lt=[p["b"][k][0]/(1-p["b"][k][1:].sum()) for k in (0,1)]; Y,Z,m=pack(V); _,ga,_=fb(p,Y,Z,m); g=ga[m]; km=np.exp(Y[m]); mk=[np.exp((g[:,k]*Y[m]).sum()/g[:,k].sum()) for k in (0,1)]; sl=int(mk[1]<mk[0])
print(f"  the two kinds: speed against the place's usual {mk[sl]:.2f} (slow) and {mk[1-sl]:.2f}, ratio {mk[sl]/mk[1-sl]:.2f}; share of moves slow {g[:,sl].mean():.0%}; average stay {H/(1-p['A'][sl,sl]):.0f} and {H/(1-p['A'][1-sl,1-sl]):.0f} days; numbers",{k:np.round(v,2).tolist() for k,v in p.items()})
if "power" in sys.argv:                                                           # would the test see a state of the fitted kind?
    for q in range(4):
        W=[]
        for v in V:
            w=list(v[:2]); k=int(rng.random()<p["pi"][1])
            for j in range(len(v)-2): k=k if j==0 else int(rng.random()<p["A"][k,1]); w.append(float(p["b"][k]@[1,w[-1],w[-2]]+p["s"][k]*rng.normal()))
            W.append(np.array(w))
        gs=heldout(W,F); print("  positive control, tracks simulated WITH the fitted state: %+.1f [%+.1f, %+.1f]"%tuple(1000*q for q in boot(gs,n,F)),"| minus real %+.1f [%+.1f, %+.1f]"%tuple(1000*q for q in boot(gs-gain,n,F)),flush=True)
    sys.exit()
# ---- part 2
def line(lab,k):
    k=k&ok; j=np.flatnonzero(k); own=r[j]; nb=np.full(len(j),np.nan); c=0
    for a,(i,q) in enumerate(zip(j,T.query_ball_point(xy[j],200))): q=np.array(q); q=q[(f[q]!=f[i])&ok[q]&usual[q]&(np.abs(M.day.values[q]-M.day.values[i])<=15)]; nb[a]=r[q].mean() if len(q) else np.nan
    e=lambda v:"%.2f [%.2f, %.2f]"%tuple(np.exp(v)); h=np.isfinite(nb); o=np.ones(len(j))
    print(f"  {lab:28s} n={len(j):5d}, {len(set(f[j])):3d} families: {e(boot(own,o,f[j]))} of the usual | with neighbours n={h.sum()}, {len(set(f[j][h]))} fam: own {e(boot(own[h],o[h],f[j][h]))}, neighbours {e(boot(nb[h],o[h],f[j][h]))}, own/neighbours {e(boot(own[h]-nb[h],o[h],f[j][h]))}" if h.sum()>20 else f"  {lab} too few")
s,b=M.since.values,M.before.values; print("part 2, speed against the place's usual (typical ratio)")
for lo,hi in ((0,10),(10,20),(20,30),(30,60),(60,120),(120,9999)): line(f"{lo}-{hi} d after a release",(s>=lo)&(s<hi))
for lo,hi in ((0,10),(10,30),(30,60),(60,120)): line(f"{lo}-{hi} d before a stop",(b>=lo)&(b<hi)&~(s<60))
line("no stop near",~(s<120)&~(b<120))
line("10-30 d after, no stop in 60 d",(s>=10)&(s<30)&~(b<60))
