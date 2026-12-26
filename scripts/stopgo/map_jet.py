"""Drift map with the East Antarctic slope current: ridge solve without and with the drifter current, blended as in map_clean.py. usage: map_jet.py WIN. Self-check: leaving the jet out must give back the present map (hy)."""
import sys, numpy as np
sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts")
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from bathy import grid_at
W=sys.argv[1]; F="C:/Users/miche/iceberg-drift/out/forces/"; g=np.load(f"{F}jetmap/GM_{W}.npz"); G,M,OFF,NT,D0,CF,S,U=g["G"],g["M"],int(g["OFF"]),int(g["NT"]),int(g["D0"]),g["CF"],g["SIG"],g["U"]; K=len(CF); J=np.arange(OFF-40,OFF); dg=np.diag(G)
old=np.load(f"{F}jetmap/old/GM_{W}.npz"); M=M.copy(); M[OFF:OFF+8]=old["M"][OFF-40:OFF-32]   # the friction moments of the present map's fit: same days and Gram matrix, but the two runs differ by up to 2% there
def solve(cur,jet):
    k=np.ones(NT,bool); k[D0:D0+4]=cur; k[J]=jet; pen=np.zeros(NT); b=np.r_[:OFF-40]; pen[b]=np.median(dg[b]); pen[J]=np.median(dg[J]); i=np.flatnonzero(k); c=np.zeros(NT); c[i]=np.linalg.solve(G[np.ix_(i,i)]+np.diag(pen[i]),M[i]); return c
o=np.load(f"{F}stopgo/exp_{W}_{W}_hy.npz"); n=solve(False,False); same=len(o["CF"])==K and np.allclose(o["CF"],CF); print(W,"without jet vs present map: same bumps",same,"| largest coefficient change",np.abs(n[:2*K]-o["c"][:2*K]).max().round(4) if same else "-","| rms",np.sqrt((n[:2*K]**2).mean()).round(3))
C=[solve(False,True),solve(True,True)]; a=np.arange(-5000.,5001.,10.); P=np.stack(np.meshgrid(a,a),-1).reshape(-1,2)
gr={k:v.astype(float) for k,v in np.load("C:/Users/miche/iceberg-drift/raw/bathy/depth_3031_10km.npz").items()}; T=np.load(f"{F}jetmap/jetgrid.npz")
q=np.log(np.clip(grid_at(np,gr,"hs",P),1,None)); w1=np.exp(-(np.arctan2(P[:,0],P[:,1])[:,None]-np.linspace(0,np.pi,8))**2/(2*.35**2)); z1=np.exp(-(q[:,None]-np.log([300,500,900,1600,2800]))**2/(2*.35**2)); B=(w1[:,:,None]*z1[:,None]).reshape(len(P),40)
jet=[np.stack([(B@c[J])*T[k].ravel() for k in "xy"],-1).reshape(1001,1001,2) for c in C]
DF0=U@C[1][D0:D0+4].reshape(2,2).T; d=(C[1]-C[0])[:2*K]; on=np.hypot(U[...,0],U[...,1])>0
w=gaussian_filter(on*1.0,10.0); w[~on]*=0.5; out=np.zeros((len(P),2)); i=np.flatnonzero(w.ravel()>1e-3); Sb=np.broadcast_to(S,(K,))
for s in range(0,len(i),20000):
    j=i[s:s+20000]; phi=np.exp(-((P[j,0,None]-CF[:,0])**2+(P[j,1,None]-CF[:,1])**2)/(2*Sb**2)); out[j]=np.c_[phi@d[:K],phi@d[K:]]
DF=(out.reshape(1001,1001,2)+DF0+jet[1]-jet[0])*w[...,None]+jet[0]; assert np.isfinite(DF).all(); np.savez(f"{F}stopgo/exp_{W}_{W}_hyj.npz",c=C[0],CF=CF,SIG=S,DF0=DF)
sp=np.hypot(*jet[0].reshape(-1,2).T); h=np.exp(q); m=(P[:,0]>0)&(sp>0); print(W,"jet push by depth (rms):",{f"{l}-{u}":round(float(np.sqrt((sp[m&(h>=l)&(h<u)]**2).mean())),3) for l,u in ((350,500),(500,1000),(1000,2000),(2000,3500))},"D0 check",D0,OFF,flush=True)
