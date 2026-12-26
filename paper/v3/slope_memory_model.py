"""Memory of departures across and along the slope: real icebergs against the final blind model. Rule in stopgo/PREREG.md."""
import re,numpy as np,pandas as pd
R="C:/Users/miche/iceberg-drift/"; B=R+"out/forces/blind_test/detail_x_G_G_m_paths_d90"; HS=[10,20,30,60,90]; rg=np.random.default_rng(6)
Z={h:np.load(B+("" if h==90 else f"_h{h}")+".npz",allow_pickle=True) for h in HS}; key=lambda z:list(zip(z["seg"].astype(str),z["day0"].astype(int))); D_={h:{k:i for i,k in enumerate(key(Z[h]))} for h in HS}
K=[k for k in D_[90] if all(k in D_[h] for h in HS)]; ix={h:np.array([D_[h][k] for k in K]) for h in HS}; C={h:Z[h]["cl"][ix[h]].astype(float) for h in HS}; E={h:Z[h]["xe"][ix[h]].astype(float) for h in HS}; x0=Z[90]["x0"][ix[90]].astype(float); mv=Z[90]["gpast"][ix[90]].astype(int)==0
assert all(np.allclose(Z[h]["x0"][ix[h]],x0,atol=.5) for h in HS); m=np.arange(0,C[10].shape[1]); print("starts with all horizons",len(K),"paths",len(m),"| same path numbering: corr of member departures day 20 and 30",np.corrcoef((C[20]-C[20].mean(1,keepdims=True)).ravel(),(C[30]-C[30].mean(1,keepdims=True)).ravel())[0,1].round(2),"shuffled",np.corrcoef((C[20]-C[20].mean(1,keepdims=True)).ravel(),(C[30]-C[30].mean(1,keepdims=True))[:,::-1].ravel())[0,1].round(2))
h_=np.abs(np.load(R+"raw/bathy/depth_3031_10km.npz")["hs"].astype(float)); gy,gx=np.gradient(h_,10.); ij=lambda p:tuple(np.clip(np.round((p[...,k]+5000)/10).astype(int),0,h_.shape[0]-1) for k in (1,0))
def comp(p,v): i=ij(p); n=np.stack([gx[i],gy[i]],-1); n/=np.maximum(np.hypot(n[...,0],n[...,1]),1e-9)[...,None]; return (v*n).sum(-1),v[...,0]*n[...,1]-v[...,1]*n[...,0]
dep=h_[ij(x0)]; g0=np.hypot(gx[ij(x0)],gy[ij(x0)]); s=mv&(dep>=500)&(dep<2000)&(g0>=2)&np.isfinite(np.sum([E[h] for h in HS],0)).all(1); s&=np.hypot(*(E[90]-x0).T)<1500; J=np.flatnonzero(s); fam=np.array([re.match(r"[a-z]+\d+",K[i][0].lower())[0] for i in J]); U_=np.unique(fam); gr=[np.flatnonzero(fam==u) for u in U_]; print("slope starts",len(J),"families",len(U_))
M={h:C[h].mean(1) for h in HS}
def two(p0,a,b,c):          # change days 0-10 in the frame of the start; days 20-30 in the frame at day 20
    return comp(p0,a),comp(b,c)
r10,r20,r30=[E[h][J]-M[h][J] for h in (10,20,30)]; RA,RB=two(x0[J],r10,E[20][J],r30-r20)
q10,q20,q30=[C[h][J]-M[h][J][:,None] for h in (10,20,30)]; SA,SB=two(np.repeat(x0[J][:,None],C[10].shape[1],1),q10,C[20][J],q30-q20)
def st(q): return np.array([(RA[k][q]*RB[k][q]).sum()/(RA[k][q]**2).sum() for k in (0,1)]+[(SA[k][q]*SB[k][q]).sum()/(SA[k][q]**2).sum() for k in (0,1)])
r=st(np.arange(len(J))); b=np.array([st(np.concatenate([gr[k] for k in rg.integers(0,len(gr),len(gr))])) for _ in range(4000)]); c=lambda v:"[%.2f, %.2f]"%tuple(np.percentile(v,[2.5,97.5]))
for n_,k in (("ACROSS",0),("ALONG ",1)): print(n_,f"real {r[k]:.2f} {c(b[:,k])} | simulated {r[k+2]:.2f} {c(b[:,k+2])} | simulated minus real {r[k+2]-r[k]:.2f} {c(b[:,k+2]-b[:,k])}")
print("spread of departures from the model mean, rms km: real / simulated")
for h in (10,30,90):
    a_,l_=comp(x0[J],E[h][J]-M[h][J]); u_,w_=comp(np.repeat(x0[J][:,None],C[h].shape[1],1),C[h][J]-M[h][J][:,None]); q=lambda v:np.sqrt((v**2).mean()); bb=[(lambda i:q(u_[i])/q(a_[i]))(np.concatenate([gr[k] for k in rg.integers(0,len(gr),len(gr))])) for _ in range(2000)]
    print(f"  day {h}: across {q(a_):.0f} / {q(u_):.0f} ratio {c(bb)}   along {q(l_):.0f} / {q(w_):.0f} | median size across {np.median(abs(a_)):.0f} / {np.median(abs(u_)):.0f}")
