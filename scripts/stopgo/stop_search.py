"""Random search over stop-and-go patterns: which setting forecasts best, honestly, and which knob matters where? Rule in PREREG.md, 2026-12-23. Reads the runs of experiments.py search=."""
import json, os, numpy as np, pandas as pd
from coastal import R,FAM,past,G,grid_at
from weak_sectors import SEC,sector
O=R+"stopgo/"; S=json.load(open(O+"search_all.json")); KN=["stop chance <600 m","stop chance >600 m","end of new stops","past-move effect","shortest stop","speed after release","slow days after release","no-stop days after release","winter/summer stop chance"]
vec=lambda s:[np.log(s["PGM"][0]),np.log(s["PGM"][1]),np.log(s["XM"]),s["PA"],s["MINSTOP"],s["RSLOW"],s["SLOWD"],s["QUIET"],np.log(s["SEAS"])]
def es(c,y):
    c=c.astype(float); n=c.shape[1]; a=np.hypot(*(c-y[:,None]).transpose(2,0,1)).mean(1); return a-np.stack([np.hypot(*(c-np.roll(c,k,1)).transpose(2,0,1)).mean(1) for k in range(1,n)],1).mean(1)/2
load=lambda i,h:np.load(f"{O}detail_x_A_A_m_ss{1 if i<60 else 2}_s{i}{'_h30' if h==30 else ''}.npz",allow_pickle=True)
def get(h):
    c=O+f"search_scores_{h}.npz"
    if not os.path.exists(c):
        E=[]; q=[]
        for i in range(len(S)): z=load(i,h); E.append(es(z["cl"],z["xe"])); q.append((np.hypot(*(z["cl"].astype(float)-z["x0"][:,None]).transpose(2,0,1))<15).mean(1))
        np.savez(c,E=np.array(E),stay=np.array(q),x0=z["x0"],xe=z["xe"],seg=z["seg"],day0=z["day0"])
    return dict(np.load(c,allow_pickle=True))
rng=np.random.default_rng(0); Z=np.array([vec(s) for s in S])
def fam(z): return np.array([str(FAM.get(s,s)) for s in z["seg"]])
def rel(E,F,i,n=4000):                                                            # % change of setting i's score against v14, family interval
    U,k=np.unique(F,return_inverse=True); a,b=np.bincount(k,E[i] if np.ndim(i)==0 else i),np.bincount(k,E[0]); J=rng.integers(0,len(U),(n,len(U))); t=100*(a[J].sum(1)/b[J].sum(1)-1); return "%+.1f%% [%+.1f, %+.1f]"%(100*(a.sum()/b.sum()-1),*np.percentile(t,[2.5,97.5]))
lo,hi=Z[2:].min(0),Z[2:].max(0); X=2*(Z-lo)/(hi-lo)-1; D=np.column_stack([np.ones(len(X)),X,X**2]+[X[:,a]*X[:,b] for a in range(9) for b in range(a)]); RI=np.eye(D.shape[1])*1.; RI[0,0]=0
H=np.linalg.solve(D[2:].T@D[2:]+RI,D[2:].T); g=np.linspace(-1,1,9)
def effect(y): c=H@y; return np.array([c[1+a]*g+c[10+a]*g**2 for a in range(9)])   # y: score per setting -> effect of each knob over its range, others averaged out (their ranges are even)
for h in (90,30):
    z=get(h); mv=np.hypot(*past(z["seg"],z["day0"],z["x0"]).T)>=15; E=z["E"][:,mv]; F=fam(z)[mv]; x0=z["x0"][mv]; pm=np.hypot(*past(z["seg"],z["day0"],z["x0"]).T)[mv]; hs=grid_at(np,G,"hs",x0); tot=E.mean(1); od=np.argsort(tot)
    print(f"\n== {h} d: {mv.sum()} moving starts, {len(set(F))} families; v14 {tot[0]:.1f}, uncut {tot[1]:.1f} ({rel(E,F,1)}); settings better than v14: {(tot<tot[0]).sum()} of {len(S)-1}")
    names=np.unique(F); d=np.zeros(E.shape[1]); n=0; pick=[]
    for r in range(10):
        f=dict(zip(rng.permutation(names),np.arange(len(names))%5)); fo=np.array([f[a] for a in F])
        for k in range(5): b=int(np.argmin(E[:,fo!=k].mean(1))); pick.append(b); d[fo==k]+=E[b,fo==k]/10
    print("  honest gain of the search (chosen on other families):",rel(E,F,d),"| picked:",{int(a):int(b) for a,b in zip(*np.unique(pick,return_counts=True))})
    hv=~np.isin(F,["B15","B09"]); print("     without B15, B09:",rel(E[:,hv],F[hv],d[hv]))
    for i in od[:6]: print(f"  {i:3d} {rel(E,F,i)} | stop x{S[i]['PGM'][0]:.2f} / x{S[i]['PGM'][1]:.2f}, end x{S[i]['XM']:.2f}, past-move {S[i]['PA']:.1f}, shortest {S[i]['MINSTOP']} d, slow {S[i]['RSLOW']:.2f} for {S[i]['SLOWD']} d, no stop {S[i]['QUIET']} d, winter/summer {S[i]['SEAS']**2:.2f}")
    fit=D[2:]@(H@tot[2:]); print(f"  smooth model explains {1-((tot[2:]-fit)**2).sum()/((tot[2:]-tot[2:].mean())**2).sum():.0%} of the spread between settings (in sample)")
    U,k=np.unique(F,return_inverse=True); A=np.stack([np.bincount(k,e) for e in E],1); N=np.bincount(k); J=rng.integers(0,len(U),(2000,len(U)))
    def eff(mask):
        A=np.stack([np.bincount(k[mask],e[mask],len(U)) for e in E],1); B=A[:,0].sum(); one=100*effect(A.sum(0)[2:]/B); bt=np.array([100*effect(A[j].sum(0)[2:]/A[j,0].sum()) for j in J[:600]]); a=one[:,-1]-one[:,0]; s=bt[...,-1]-bt[...,0]; return one,a,np.percentile(s,2.5,0),np.percentile(s,97.5,0)
    print("  effect of each knob from its lowest to its highest value, % of the score (minus = high is better); * interval clear of 0; best value on the curve")
    groups=[("all",np.ones(len(F),bool)),("<500 m",hs<500),("500-2000 m",(hs>=500)&(hs<2000)),(">2000 m",hs>=2000)]
    if h==90: mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"][mv].astype(float),"D")).month.values; se=sector(x0); groups+=[(SEC[q],se==q) for q in range(len(SEC))]+[("start Apr-Sep",np.isin(mo,range(4,10))),("start Oct-Mar",~np.isin(mo,range(4,10))),("past move <60 km",pm<60),("past move 60+ km",pm>=60)]
    for l,m in groups:
        if m.sum()<40 or len(set(F[m]))<8: print(f"  {l}: too few ({m.sum()} starts, {len(set(F[m]))} families)"); continue
        one,a,q0,q1=eff(m); print(f"  {l} (n={m.sum()}, {len(set(F[m]))} fam): "+"; ".join(f"{KN[j]} {a[j]:+.1f}{'*' if q0[j]*q1[j]>0 else ''} [{q0[j]:+.1f}, {q1[j]:+.1f}] best at {np.exp(lo[j]+(g[np.argmin(one[j])]+1)/2*(hi[j]-lo[j])) if j in (0,1,2,8) else lo[j]+(g[np.argmin(one[j])]+1)/2*(hi[j]-lo[j]):.2f}" for j in range(9)),flush=True)
