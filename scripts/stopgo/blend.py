
"""Drift map = berg-only map, with the current-anchored map blended in where drifters measured the current. usage: blend.py WIN"""
import sys, numpy as np
from scipy.ndimage import gaussian_filter
O="C:/Users/miche/iceberg-drift/out/forces/stopgo/"; W=sys.argv[1]; g=np.arange(-5000.,5001.,10.); P=np.stack(np.meshgrid(g,g),-1).reshape(-1,2)
b,c=[np.load(f"{O}exp_{W}_{W}_{t}.npz") for t in ("b1","c1")]; CF,S=b["CF"],b["SIG"]; K=len(CF); d=c["c"][:2*K]-b["c"][:2*K]
U=np.load(f"{O}GM_{W}.npz")["U"]; w=gaussian_filter((np.hypot(U[...,0],U[...,1])>0)*1.0,10.0); w[np.hypot(U[...,0],U[...,1])==0]*=0.5   # fades out within ~100 km of the measured area
out=np.zeros((len(P),2)); i=np.flatnonzero(w.ravel()>1e-3)
for a in range(0,len(i),20000):
    j=i[a:a+20000]; phi=np.exp(-((P[j,0,None]-CF[:,0])**2+(P[j,1,None]-CF[:,1])**2)/(2*S**2)); out[j]=np.c_[phi@d[:K],phi@d[K:]]
DF=(out.reshape(1001,1001,2)+c["DF0"])*w[...,None]; assert np.isfinite(DF).all()
np.savez(f"{O}exp_{W}_{W}_hy.npz",c=b["c"],CF=CF,SIG=S,DF0=DF); print(W,"share of grid using the current map",round(float((w>.5).mean()),2))
