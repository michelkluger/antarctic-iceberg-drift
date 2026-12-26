"""Do v14's free bergs turn back too easily? Recorded and simulated free motion from the same starts. Rule in PREREG.md, 2026-12-23. usage: free_motion.py [WINDOW:TAG] [check]"""
import sys, numpy as np, pandas as pd
from why_stops import spells,R
from coastal import FAM,past,G,grid_at
from weak_sectors import SEC,sector
WT_=next((a for a in sys.argv[1:] if ":" in a),"A:fm").split(":"); DF=f"{R}stopgo/detail_x_{WT_[0]}_{WT_[0]}_m_{WT_[1]}"; T=66; DD=np.arange(5,36,5); rng=np.random.default_rng(0)
z=dict(np.load(DF+".npz",allow_pickle=True)); n=len(z["seg"]); K=z["cl"].shape[1]; P=np.full((T+1,n,K,2),np.nan); P[0]=z["x0"][:,None]; P[T]=z["cl"]; ix={(s,int(d)):i for i,(s,d) in enumerate(zip(z["seg"],z["day0"]))}
for h in range(1,T):
    q=np.load(f"{DF}_h{h}.npz",allow_pickle=True); P[h][[ix[(s,int(d))] for s,d in zip(q["seg"],q["day0"])]]=q["cl"]
for i in range(n):                                                                # days without a recorded position were not saved: straight line
    g=np.isfinite(P[:,i,0,0]); m=np.flatnonzero(~g); a=np.flatnonzero(g)
    if len(m): j=np.searchsorted(a,m); lo,hi=a[j-1],a[j]; u=((m-lo)/(hi-lo))[:,None,None]; P[m,i]=P[lo,i]*(1-u)+P[hi,i]*u
d=pd.read_parquet(R+"fixes.parquet").sort_values(["seg","day"]).reset_index(drop=True); on,beg=spells(d); sg=d.seg.to_numpy(object); t=d.day.values; X=d[["x","y"]].values; k=np.flatnonzero(on)
du=np.zeros(len(d)); du[k]=pd.Series(t[k]).groupby([sg[k],beg[k]]).transform("max").values-beg[k]+1; long=on&(du>=10); lo_=pd.Series(np.arange(len(d))).groupby(sg).agg(["min","max"])
Rr=np.full((n,len(DD),2),np.nan); okr=np.zeros(n,bool); daily=np.zeros(n,bool); line=np.full(n,1.); zero=np.zeros(n)
for i in range(n):                                                                # the recorded berg
    a,b=lo_.loc[z["seg"][i]]; s=slice(a,b+1); tt=t[s]; d0=int(z["day0"][i]); w=(tt>=d0-30)&(tt<=d0); w2=(tt>=d0)&(tt<=d0+35)
    if on[s][w].any() or long[s][w2].any() or np.diff(np.r_[d0,tt[w2],d0+35]).max()>5: continue
    Rr[i]=np.stack([np.interp(d0+DD,tt,X[s][:,c]) for c in (0,1)],-1); okr[i]=True; q=tt[w2]; daily[i]=len(q)>=36 and np.diff(q).max()==1; v=np.diff(X[s][w2],axis=0); line[i]=(np.hypot(*np.diff(v,axis=0).T)<.2).mean() if len(v)>2 else 1.; zero[i]=(np.hypot(*v.T)<.2).mean()
okr&=np.hypot(*past(z["seg"],z["day0"],z["x0"]).T)>=15; okr&=np.abs(P[...,0]).max((0,2))<9000
Q=P.transpose(1,2,0,3).reshape(-1,T+1,2); L=len(Q); far=np.full((L,T+1),np.nan); far[:,:T-29]=np.hypot(*(Q[:,30:]-Q[:,:-30]).transpose(2,0,1))
s_=pd.DataFrame(dict(seg=np.arange(L).repeat(T+1),day=np.tile(np.arange(T+1),L),x=Q[...,0].ravel(),y=Q[...,1].ravel())); s_["grounded"]=(far<15).ravel(); o2,b2=spells(s_); kk=np.flatnonzero(o2); du2=np.zeros(len(s_)); du2[kk]=pd.Series(s_.day.values[kk]).groupby([s_.seg.values[kk],b2[kk]]).transform("max").values-b2[kk]+1
bad=(o2&(du2>=10)).reshape(L,T+1)[:,:36].any(1).reshape(n,K)
def meas(p):                                                                      # (...,7,2) -> straightness, sum of moves, net, share of turns over 90 degrees
    s=np.diff(p,axis=-2); l=np.hypot(s[...,0],s[...,1]); net=np.hypot(*np.moveaxis(p[...,-1,:]-p[...,0,:],-1,0)); return np.stack([net/l.sum(-1),l.sum(-1),net,((s[...,1:,:]*s[...,:-1,:]).sum(-1)<0).mean(-1)],-1)
S0=P[DD].transpose(1,2,0,3); fam=np.array([str(FAM.get(s,s)) for s in z["seg"]]); mR=meas(Rr); W=~bad; use=okr&(W.sum(1)>=3)
def comp(sim,rec,k):                                                              # simulated minus recorded, mean over starts, family interval
    w=W[k][...,None]; sm=(np.where(w,sim[k],0)).sum(1)/w.sum(1); U,i=np.unique(fam[k],return_inverse=True); J=np.random.default_rng(1).integers(0,len(U),(4000,len(U))); N=np.bincount(i); o=[]
    for j,l in enumerate(("straight","sum km","net km","turns>90")): a,b=np.bincount(i,sm[:,j]),np.bincount(i,rec[k][:,j]); dl=(a-b); q=np.percentile(dl[J].sum(1)/N[J].sum(1),[2.5,97.5]); f=3 if j in (0,3) else 0; o.append(f"{l} {a.sum()/N.sum():.{f}f} vs {b.sum()/N.sum():.{f}f} ({dl.sum()/N.sum():+.{f}f} [{q[0]:+.{f}f}, {q[1]:+.{f}f}]{'*' if q[0]*q[1]>0 else ''})")
    return f"n={k.sum()}, {len(U)} fam: "+"; ".join(o)
mN=meas(S0+rng.normal(size=S0.shape)*1.5); mS=meas(S0)
print(f"{n} starts, {okr.sum()} recorded bergs free for 35 days, {use.sum()} with 3+ free simulated paths; simulated paths left out for a 10+ day stop {bad[okr].mean():.1%}")
if "check" in sys.argv:
    print(f"fix every day {daily[use].mean():.0%} of pieces; median share of exactly repeated daily moves {np.median(line[use]):.0%}, under 5% in {(line[use]<.05).mean():.0%}")
    print("  (a) a fix every day:",comp(mN,mR,use&daily)); print("  (b) and hardly any filled lines:",comp(mN,mR,use&daily&(line<.05)))
    print(f"  share of days with no move at all (under 0.2 km): mean {zero[use].mean():.0%}; in pieces with 5%+ repeats {zero[use&(line>=.05)].mean():.0%}, in the others {zero[use&(line<.05)].mean():.0%}"); print("  (d) no day without a move:",comp(mN,mR,use&daily&(zero==0))); print("  (e) 1+ days without a move:",comp(mN,mR,use&daily&(zero>0)))
    j=[0,2,4,6]; print("  (c) three 10-day moves:",comp(meas((S0+rng.normal(size=S0.shape)*1.5)[:,:,j]),meas(Rr[:,j]),use)); print("  (b)+(c):",comp(meas((S0+rng.normal(size=S0.shape)*1.5)[:,:,j]),meas(Rr[:,j]),use&daily&(line<.05))); sys.exit()
print("simulated vs recorded (minus = simulated lower), 1.5 km error added"); print("  all:",comp(mN,mR,use)); print("  no error added:",comp(mS,mR,use)); print("  without B15, B09:",comp(mN,mR,use&~np.isin(fam,["B15","B09"])))
c=np.array([int(np.flatnonzero(W[i])[0]) if W[i].any() else 0 for i in range(n)]); W0=W.copy(); rc=mS[np.arange(n),c]; W[np.arange(n),c]=False; k2=use&(W.sum(1)>=2); print("  CONTROL, a simulated path as the recorded berg:",comp(mS,rc,k2)); W=W0
mo=(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"].astype(float),"D")).month.values; se=sector(z["x0"]); hs=grid_at(np,G,"hs",z["x0"]); su=np.isin(mo,[12,1,2])
for l,m in [("Dec-Feb",su),("Mar-May",np.isin(mo,[3,4,5])),("Jun-Aug",np.isin(mo,[6,7,8])),("Sep-Nov",np.isin(mo,[9,10,11]))]+[(SEC[q],se==q) for q in range(len(SEC))]+[("under 2000 m (main)",hs<2000),("Dec-Feb, south of 60S",su&(se!=4)),("<500 m",hs<500),("500-2000 m",(hs>=500)&(hs<2000)),(">2000 m",hs>=2000)]:
    k=use&m; print(f"  {l}:",comp(mN,mR,k) if k.sum()>=30 and len(set(fam[k]))>=6 else f"too few ({k.sum()} starts, {len(set(fam[k]))} families)",flush=True)
