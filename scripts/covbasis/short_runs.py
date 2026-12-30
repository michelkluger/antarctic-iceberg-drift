"""Do short track pieces, or their first days, bias the linear fit? Rule in stopgo/PREREG.md, 2026-12-28. usage: short_runs.py"""
from sym import *
z=np.load(R+"out/forces/cov/fit_J_wc.npz"); keep=np.nonzero(z["c"])[0]
F={**load_fields(train_end=2014,want="wc"),"f":sinlat}; X,M,t,d=data(1992,2014,"out/forces/blind/fixes.parquet"); B=force_basis("wc")[[int(i) for i in keep]]
start=M&~np.vstack([np.zeros((1,M.shape[1]),bool),M[:-1]]); pos=np.zeros(M.shape,int); left=np.zeros(M.shape,int)
for i in range(len(M)): pos[i]=np.where(M[i],(pos[i-1]+1 if i else 1),0)          # 1 = first day of the piece
for i in range(len(M)-1,-1,-1): left[i]=np.where(M[i],(left[i+1]+1 if i+1<len(M) else 1),0)
n=np.where(M,pos+left-1,0); assert (n[M]>=1).all() and start.sum()==(pos==1).sum(); say("pieces",start.sum())
S={"all":M,"len30":M&(n>=30),"len100":M&(n>=100),"nofirst10":M&(pos>10),"nolast10":M&(left>10)}; res={}
for k,m in S.items():
    coll=TrajectoryCollection.from_arrays(X=X,t=t.astype(float),mask=m,extras_global={q:function_extra(F[q]) for q in F},time_origin=0)
    inf=UnderdampedLangevinInference(coll,max_memory_gb=2); inf.compute_diffusion_constant(); inf.infer_force_linear(B,preset="model-free"); inf.compute_force_error()
    res[k]=np.asarray(inf.force_coefficients,float).ravel(),np.asarray(inf.force_coefficients_stderr,float).ravel(); say(k,"positions",m.sum())
ca,sa=res["all"]; lab=[str(l) for l in z["labels"][keep]]; print("CHECK max change against fit_J_wc, in bars",np.abs((ca-z["c"][keep])/sa).max().round(3))
Q={k:(c-ca)/np.sqrt(np.maximum(s**2-sa**2,1e-30)) for k,(c,s) in res.items() if k!="all"}
print("MOVED over 2 bars",{k:int((np.abs(q)>2).sum()) for k,q in Q.items()},"of",len(lab))
for i,l in enumerate(lab): print(f"TERM {l:34s} {ca[i]:8.3g}+-{sa[i]:.2g} "+" ".join(f"{k} {res[k][0][i]:.3g} ({q[i]:+.1f})" for k,q in Q.items()))
