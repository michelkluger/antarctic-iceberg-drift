"""Does our definition of a stop create the slow weeks after it? Simulated bergs without any slow phase. Rule in PREREG.md, 2026-12-23."""
import numpy as np, pandas as pd
from why_stops import spells
rng=np.random.default_rng(0); TAU=3.; D=14.4; SUB=4
def track(n,U,hard):                                                             # daily positions; D as in the fit: noise 2D per day on the speed, friction 1/TAU
    v=np.zeros(2); x=np.zeros(2); out=[]; u=np.array([U,0.]); stop=0; h=1/SUB; nxt=int(rng.exponential(150)) if hard else 10**9; turn=rng.normal()*.0
    for k in range(n):
        if stop>0: stop-=1; v=np.zeros(2)
        else:
            for _ in range(SUB): v=v-(v-u)*h/TAU+np.sqrt(2*D*h)*rng.normal(size=2); x=x+v*h
            nxt-=1
            if nxt<=0: stop=int(rng.integers(20,121)); nxt=int(rng.exponential(150))
            if stop>0 and True: v=u*1.
        out.append(x+rng.normal(size=2)*1.)                                       # about 1 km of position error
    return np.array(out)
def study(U,hard,scale=1.,N=250,n=700):
    global D; keep=D; D=keep*scale**2; T=[]
    for q in range(N): p=track(n,U,hard); T.append(pd.DataFrame(dict(seg=f"s{q}",day=np.arange(n),x=p[:,0],y=p[:,1])))
    D=keep; d=pd.concat(T,ignore_index=True); X=d[["x","y"]].values; far=np.full(len(d),np.nan)
    for q in range(N): a=q*n; far[a:a+n-30]=np.hypot(*(X[a+30:a+n]-X[a:a+n-30]).T)
    d["grounded"]=far<15; on,_=spells(d); sg=d.seg.to_numpy(object); t=d.day.values; new=np.r_[True,(sg[1:]!=sg[:-1])|(on[1:]!=on[:-1])]; st=np.flatnonzero(new); en=np.r_[st[1:],len(d)]; R=[]
    for a,b in zip(st,en):
        if on[a] or b-a<11: continue
        rel=a>0 and sg[a-1]==sg[a] and on[a-1]; stp=b<len(d) and sg[b]==sg[a]
        for i,g in enumerate(range(a,b-10,10)): R.append((np.hypot(*(X[g+10]-X[g])),g-a if rel else np.nan,b-1-g-10 if stp else np.nan))
    M=np.array(R); z=np.log(M[:,0]+3); s,bf=M[:,1],M[:,2]; us=z[~(s<60)&~(bf<30)].mean(); f=lambda k:f"{np.exp(z[k].mean()-us):.2f} (n={k.sum()})" if k.sum()>=30 else f"too few ({k.sum()})"
    print(f"  drift {U} km/day, pushes x{scale}: stops {int((on[1:]&~on[:-1]).sum())}, stopped {on.mean():.0%} of days, usual 10-day move {np.exp(us)-3:.0f} km | after: 0-10 d {f(s<10)}, 10-20 d {f((s>=10)&(s<20))}, 20-30 d {f((s>=20)&(s<30))}, 30-60 d {f((s>=30)&(s<60))}, 60+ d {f(s>=60)} | before: 0-10 d {f(bf<10)}, 10-30 d {f((bf>=10)&(bf<30))}",flush=True)
for hard in (False,True):
    print("(b) real stops of 20-120 days, full speed at once afterwards" if hard else "(a) bergs that never stop")
    for U,sc in ((1,.5),(1,1),(2,.5),(2,1),(4,.5),(4,1),(6,1)): study(U,hard,sc)
