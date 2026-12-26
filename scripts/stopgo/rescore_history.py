"""v18 against v14 on moving bergs WITH a 30-day history only (starts without one were counted as moving)."""
import numpy as np
from coastal import R,FAM,past
from missmap import es
from no_history import pc
for s in ("","_d90"):
    A=[]
    for w in "ABCF":
        a,b=[np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{v}{s}.npz",allow_pickle=True) for v in ("v18","v14")]; assert (a["day0"]==b["day0"]).all() and (a["seg"]==b["seg"]).all()
        p=np.hypot(*past(b["seg"],b["day0"],b["x0"]).T); k=np.isfinite(p)&(p>=15); y=b["xe"][k].astype(float); A.append((es(a["cl"][k].astype(float),y),es(b["cl"][k].astype(float),y),FAM.reindex(b["seg"][k]).to_numpy(object).astype(str)))
    print("HIST","90 d" if s else "30 d","n",sum(len(q[0]) for q in A),"all",pc(*[np.concatenate(q) for q in zip(*A)]),"|"," ".join(f"{w} {pc(*q)}" for w,q in zip("ABCF",A)))
