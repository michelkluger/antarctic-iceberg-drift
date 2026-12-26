"""Drift maps of one fold from its Gram matrix: bm = bergs only, hm = with the drifter current blended in where measured (same recipe as variants.py + blend.py). usage: mapfit.py WIN [dir]"""
import sys, numpy as np
from scipy.ndimage import gaussian_filter
W=sys.argv[1]; F="C:/Users/miche/iceberg-drift/out/forces/"; O=F+(sys.argv[2] if len(sys.argv)>2 else "blind")+"/"; g=np.load(f"{O}GM_{W}.npz"); G,M,OFF,NT,D0,CF,SIG,U=g["G"],g["M"],int(g["OFF"]),int(g["NT"]),int(g["D0"]),g["CF"],g["SIG"],g["U"]; K=len(CF)
def solve(cur):
    k=np.ones(NT,bool); k[D0:D0+4]=cur; i=np.flatnonzero(k); p=np.zeros(NT); p[:OFF]=np.median(np.diag(G)[:OFF]); c=np.zeros(NT); c[i]=np.linalg.solve(G[np.ix_(i,i)]+np.diag(p[i]),M[i]); return c
b,c=solve(False),solve(True); on=np.hypot(U[...,0],U[...,1])>0; w=gaussian_filter(on*1.0,10.0); w[~on]*=0.5; a=np.arange(-5000.,5001.,10.); P=np.stack(np.meshgrid(a,a),-1).reshape(-1,2); d=(c-b)[:2*K]; out=np.zeros((len(P),2)); i=np.flatnonzero(w.ravel()>1e-3); S=np.broadcast_to(SIG,(K,))
for s in range(0,len(i),20000):
    j=i[s:s+20000]; phi=np.exp(-((P[j,0,None]-CF[:,0])**2+(P[j,1,None]-CF[:,1])**2)/(2*S**2)); out[j]=np.c_[phi@d[:K],phi@d[K:]]
DF=(out.reshape(1001,1001,2)+U@c[D0:D0+4].reshape(2,2).T)*w[...,None]; assert np.isfinite(DF).all()
np.savez(f"{O}exp_{W}_{W}_bm.npz",c=b,CF=CF,SIG=SIG); np.savez(f"{O}exp_{W}_{W}_hm.npz",c=b,CF=CF,SIG=SIG,DF0=DF); print(W,"maps,",K,"bumps")
if W=="I":          # self-check: same training years as the old window B
    o=np.load(F+"stopgo/exp_B_B_hy.npz"); same=len(o["CF"])==K and np.allclose(o["CF"],CF); print("against B_hy: same bumps",same,"| largest coefficient change",np.abs(o["c"][:2*K]-b[:2*K]).max().round(4) if same else "-","rms",np.sqrt((b[:2*K]**2).mean()).round(3),"| current part",np.abs(o["DF0"]-DF).max().round(4),"rms",np.sqrt((DF**2).mean()).round(4))
