
"""Ridge variants of the stage-1 map from saved Gram matrices. usage: variants.py WIN tag:cur:lam ..."""
import sys, numpy as np
W=sys.argv[1]; O="C:/Users/miche/iceberg-drift/out/forces/stopgo/"; g=np.load(f"{O}GM_{W}.npz"); G,M,OFF,NT,D0,CF,SIG,U,xy=g["G"],g["M"],int(g["OFF"]),int(g["NT"]),int(g["D0"]),g["CF"],g["SIG"],g["U"],g["xy"]; K=len(CF)
base=np.median(np.diag(G)[:OFF])
z=np.load("C:/Users/miche/iceberg-drift/out/forces/"+f"exp_{W}_{W}_ae_fine100.npz",allow_pickle=True); print("saved base bumps same centres:",len(z["CF"])==K and np.allclose(z["CF"],CF))
for a in sys.argv[2:]:
    tag,cur,lam=a.split(":"); cur,lam=int(cur),float(lam); keep=np.ones(NT,bool)
    if not cur: keep[D0:D0+4]=False
    i=np.flatnonzero(keep); pen=np.zeros(NT); pen[:OFF]=lam*base; c=np.zeros(NT); c[i]=np.linalg.solve(G[np.ix_(i,i)]+np.diag(pen[i]),M[i])
    A=c[D0:D0+4].reshape(2,2); Gam=c[OFF:OFF+4].reshape(2,2); ex={}
    if cur: ex["DF0"]=U@A.T; S=-np.linalg.solve(Gam,A); print(W,tag,"berg speed per unit current (2x2)",S.round(2).tolist(),"size",round(float(np.sqrt(abs(np.linalg.det(S)))),2),"turn deg",round(float(np.degrees(np.arctan2(S[1,0]-S[0,1],S[0,0]+S[1,1]))),0))
    np.savez(f"{O}exp_{W}_{W}_{tag}.npz",c=c,CF=CF,SIG=SIG,**ex); q=np.sqrt((c[:2*K]**2).mean()); o=np.sqrt((z["c"][:2*K]**2).mean()); print(W,tag,"bump coef rms",q.round(3),"saved base",o.round(3), "diff to saved", np.abs(c[:2*K]-z["c"][:2*K]).max().round(4) if tag=="b1" else "",flush=True)
