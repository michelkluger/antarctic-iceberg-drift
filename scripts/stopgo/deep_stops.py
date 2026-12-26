"""Do bergs crawl after stops in water too deep to touch bottom? Follow-up to keel_drag.py, PREREG.md 2026-12-23."""
import os, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); exec(open(os.path.join(HERE,"keel_drag.py"),encoding="utf-8").read().split('print("speed against the place')[0])
import sys; sys.path.insert(0,os.path.join(HERE,".."))
from seaice import Ice
from scipy.ndimage import minimum_filter
yy,xx=np.mgrid[-2:3,-2:3]; disk=yy**2+xx**2<=4; Lm=[]
for n in ("depth_3031_10km.npz","depth_3031_10km_ibcso.npz"):
    g=np.load(os.path.join(HERE,"..","..","raw","bathy",n))["h"].astype(float); g=minimum_filter(np.nan_to_num(g,nan=1e4),footprint=disk); Lm.append(g)
def low(p): i=np.clip(np.round((p[:,0]+5000)/10).astype(int),0,1000); j=np.clip(np.round((p[:,1]+5000)/10).astype(int),0,1000); return np.array([g[j,i] for g in Lm])
ice=Ice(os.path.join(HERE,"..","..","raw"))
A=[]                                                                             # every stop (spell): place, length, wander, ice, season
i=0; n=len(d); beg=_
while i<n:
    if not on[i]: i+=1; continue
    j=i
    while j+1<n and on[j+1] and sg[j+1]==sg[i] and beg[j+1]==beg[i]: j+=1
    c=np.median(X[i:j+1],0); A.append((i,j,*c,t[j]-t[i]+1,np.percentile(np.hypot(*(X[i:j+1]-c).T),90),t[i])); i=j+1
A=np.array(A); lo=low(A[:,2:4]); deepS=(lo>600).all(0); shal=(lo<400).all(0); mon=(pd.Timestamp("1976-01-01")+pd.to_timedelta(A[:,6],"D")).month.values; ic=ice.at(A[:,2],A[:,3],A[:,6]); fa=fam[A[:,0].astype(int)]
print(f"{len(A)} stops to 2013: too deep to touch {deepS.sum()} ({deepS.mean():.0%}, {len(set(fa[deepS]))} families), shallow {shal.sum()} ({shal.mean():.0%}), in between {np.mean(~deepS&~shal):.0%}; share of all stopped days in too-deep water {A[deepS,4].sum()/A[:,4].sum():.0%}")
for lab,k in (("too deep",deepS),("shallow",shal)): print(f"  {lab:9s} length: median {np.median(A[k,4]):.0f} d, over 90 d {np.mean(A[k,4]>90):.0%} | wander (90% radius) median {np.median(A[k,5]):.1f} km | began Apr-Sep {np.mean(np.isin(mon[k],range(4,10))):.0%} | ice cover at the start, median {np.nanmedian(ic[k]):.2f}, over 0.8 in {np.nanmean(ic[k]>.8):.0%}, no ice (under 0.15) {np.nanmean(ic[k]<.15):.0%}")
mf=(pd.Timestamp("1976-01-01")+pd.to_timedelta(M.day.values,"D")).month.values; print(f"  for comparison, free moves: Apr-Sep {np.mean(np.isin(mf,range(4,10))):.0%}, ice over 0.8 in {np.nanmean(ice.at(M.x.values,M.y.values,M.day.values)>.8):.0%}")
lr=np.where(np.isfinite(rest[:,0]),low(np.nan_to_num(rest)),np.nan); dR=(lr>600).all(0); sR=(lr<400).all(0); iR=np.full(len(M),np.nan); w=np.flatnonzero(rel); iR[w]=ice.at(M.x.values[w],M.y.values[w],M.day.values[w])
print("speed after the stop against the place's usual | stop too deep to touch | shallow stop")
for lab,k in [("0-10 d",rel&(B==0)),("10-20 d",rel&(B==1)),("20-30 d",rel&(B==2)),("30-60 d",rel&(B==3)),("60-120 d",rel&(s>=60)&(s<120))]: print(f"  {lab:8s} {bmean(np.flatnonzero(k&dR))} | {bmean(np.flatnonzero(k&sR))}")
print("  0-20 d, too deep, ice over 0.8:",bmean(np.flatnonzero(rel&(s<20)&dR&(iR>.8))),"| ice under 0.8:",bmean(np.flatnonzero(rel&(s<20)&dR&(iR<=.8))))
