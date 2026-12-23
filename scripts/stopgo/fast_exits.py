"""Exploratory: who fills the entry table, how long do stops of fast bergs last, and do entry and exit rates add up to the real stopped share? Training years."""
from fast_entries import *
print("\n---- fast_exits")
end=pd.DataFrame(dict(s=s,b=beg,t=t,i=np.arange(len(t))))[on].groupby(["s","b"],sort=False).agg(a=("t","min"),z=("t","max"),i=("i","min")); last=pd.Series(t).groupby(s).max(); cens=end.z.values>=last.reindex(end.index.get_level_values(0)).values; dur=(end.z-end.a).values+1; i0=end.i.values
def km(k,T): S=1.; dd,c=dur[k],cens[k]; return np.prod([1-((dd==u)&~c).sum()/max((dd>=u).sum(),1) for u in range(1,T+1)])
for w,(a0,a1) in {"A":(0,2013),"C, F":(2000,2017)}.items():
    tr=(d.yr>=a0).values&(d.yr<=a1).values; sh=h<600
    print(f"fit {w}: entries per 1000 free days in water under 600 m (free days) by distance moved in the past 30 days")
    for lo,hi in ((0,15),(15,30),(30,60),(60,120),(120,1e9)):
        k=free&tr&sh&(pm>=lo)&(pm<hi); e=tr[i0]&(h[i0]<600)&(pm[i0]>=lo)&(pm[i0]<hi); print(f"   {lo}-{hi:.0f} km: {1000*ent[k].mean():.0f} ({k.sum()}) | stops {e.sum()}: still going after 30/60/90/180 days {'/'.join(f'{km(e,T):.0%}' for T in (30,60,90,180))}")
    st=np.flatnonzero(tr&(h<500)&(pm>60)&(t%10==0)&~on); g=d.grounded.values.astype(bool)
    for q in (0,15,30,45,60): j=np.array([row.get((s[i],int(t[i])+q),-1) for i in st]); j60=np.array([row.get((s[i],int(t[i])+q+30),-1) for i in st]); k=(j>=0)&(j60>=0); print(f"   fast start, day {q}: in a stop {on[j[k]].mean():.0%}, moves under 15 km in the next 30 days {(np.hypot(*(X[j60[k]]-X[j[k]]).T)<15).mean():.0%}, still under 500 m {(h[j[k]]<500).mean():.0%} (n={k.sum()})")
