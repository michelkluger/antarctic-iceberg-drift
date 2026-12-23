"""Drift map on clean days: ridge solve of the saved Gram matrix without and with the drifter current, then blend (variants.py + blend.py in one). usage: map_clean.py WIN"""
import sys, numpy as np
from scipy.ndimage import gaussian_filter
W=sys.argv[1]; F="C:/Users/miche/iceberg-drift/out/forces/"; g=np.load(f"{F}cleanmap/GM_{W}.npz"); G,M,OFF,NT,D0,CF,S,U=g["G"],g["M"],int(g["OFF"]),int(g["NT"]),int(g["D0"]),g["CF"],g["SIG"],g["U"]; K=len(CF); base=np.median(np.diag(G)[:OFF]); pen=np.zeros(NT); pen[:OFF]=base; C={}
for cur in (0,1):
    k=np.ones(NT,bool)
    if not cur: k[D0:D0+4]=False
    i=np.flatnonzero(k); c=np.zeros(NT); c[i]=np.linalg.solve(G[np.ix_(i,i)]+np.diag(pen[i]),M[i]); C[cur]=c
DF0=U@C[1][D0:D0+4].reshape(2,2).T; d=(C[1]-C[0])[:2*K]; a=np.arange(-5000.,5001.,10.); P=np.stack(np.meshgrid(a,a),-1).reshape(-1,2); on=np.hypot(U[...,0],U[...,1])>0
w=gaussian_filter(on*1.0,10.0); w[~on]*=0.5; out=np.zeros((len(P),2)); i=np.flatnonzero(w.ravel()>1e-3); Sb=np.broadcast_to(S,(K,))
for q in range(0,len(i),20000):
    j=i[q:q+20000]; phi=np.exp(-((P[j,0,None]-CF[:,0])**2+(P[j,1,None]-CF[:,1])**2)/(2*Sb**2)); out[j]=np.c_[phi@d[:K],phi@d[K:]]
DF=(out.reshape(1001,1001,2)+DF0)*w[...,None]; assert np.isfinite(DF).all(); np.savez(f"{F}stopgo/exp_{W}_{W}_hycf.npz",c=C[0],CF=CF,SIG=S,DF0=DF)
o=np.load(f"{F}stopgo/exp_{W}_{W}_b1.npz"); print(W,"bumps",K,"rms",np.sqrt((C[0][:2*K]**2).mean()).round(3),"old",len(o["CF"]),np.sqrt((o["c"][:2*len(o["CF"])]**2).mean()).round(3),flush=True)
