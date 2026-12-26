"""How many 'moving' starts have no 30-day history, and what do they do to v14 against trees and to the ceiling test?"""
import numpy as np, pandas as pd
from coastal import R,FAM,past
from missmap import es
rng=np.random.default_rng(0)
def pc(a,b,f):
    u,i=np.unique(f,return_inverse=True); a,b=np.bincount(i,a),np.bincount(i,b); J=rng.integers(0,len(u),(4000,len(u))); q=np.percentile(100*(a[J].sum(1)/b[J].sum(1)-1),[2.5,97.5]); return f"{100*(a.sum()/b.sum()-1):+.1f}% [{q[0]:+.1f}, {q[1]:+.1f}]"
for h,s in ((30,""),(90,"_d90")):
    A=[]
    for w in "ABCF":
        z=np.load(f"{R}stopgo/detail_x_{w}_{w}_m_v14{s}.npz",allow_pickle=True); k=~z["gpast"].astype(bool); p=np.hypot(*past(z["seg"],z["day0"],z["x0"]).T); no=k&~np.isfinite(p); lo=k&np.isfinite(p)&(p<15); y=z["xe"].astype(float); e=es(z["cl"].astype(float),y); st=np.hypot(*(y-z["x0"]).T); f=FAM.reindex(z["seg"]).to_numpy(object).astype(str)
        print(h,"d",w,"moving",k.sum(),"no history",no.sum(),f"({no.sum()/k.sum():.0%})","moved under 15",lo.sum(),"| mean move, no history",st[no].mean().round(0) if no.any() else "-","others",st[k&~no].mean().round(0)); A.append((e[k],st[k],f[k],no[k],np.isin((pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"][k].astype(float),"D")).month.values,[12,1,2])))
    e,st,f,no,su=[np.concatenate(q) for q in zip(*A)]; print(h,"d v14 against stays put: all",pc(e,st,f),"| with history",pc(e[~no],st[~no],f[~no]),"| summer with history",pc(e[~no&su],st[~no&su],f[~no&su]),"| no history share",round(no.mean(),3))
