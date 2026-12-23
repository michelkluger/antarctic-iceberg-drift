"""Shortfall along the past path by depth on training starts (2000-2009) against the test windows. See PREREG.md, 2026-12-23 (deep_short)."""
import numpy as np
import lean_check as L
from coastal import R,FAM,past,G,grid_at
def load(V,wins):
    o=[];F=[]
    for w in wins:
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{V}.npz",allow_pickle=True)); P=past(z["seg"],z["day0"],z["x0"]); s=np.hypot(*P.T); k=s>=15; e=P[k]/s[k][:,None]; c=z["cl"][k].astype(float); al=lambda q:(q*e).sum(1); x=z["x0"][k]
        o.append(np.c_[al(z["xe"][k]-x),al(c.mean(1)-x),al(L.gm(c)-x),s[k],grid_at(np,G,"hs",x),x]); F.append(FAM.reindex(z["seg"][k]).to_numpy(object).astype(str))
    return np.concatenate(o),np.concatenate(F)
for V,W in (("cal0.5","A"),("cal0.5","B"),("cal0.5","C"),("v13_d90","ABCF")):
    D,f=load(V,W); print(f"\n== {V} {W}, 90 days"); hs=D[:,4]; r=np.hypot(D[:,5],D[:,6])
    for a,b in ((0,500),(500,2000),(2000,3500),(3500,9999)): L.row(f"depth {a}-{b} m",D,f,(hs>=a)&(hs<b))
    for lab,k in (("deep, within 3000 km",r<3000),("deep, beyond 3000 km",r>=3000),("deep, Weddell side x<0",D[:,5]<0),("deep, east side x>0",D[:,5]>=0)):
        k=k&(hs>=3500)
        if k.sum()>30: L.row(lab,D,f,k)
