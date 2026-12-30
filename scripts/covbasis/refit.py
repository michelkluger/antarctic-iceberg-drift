"""Simulate the recorded tracks from a fitted covariate force and refit it. Rule in stopgo/PREREG.md, 2026-12-27. usage: refit.py FIT.npz OUT.npz SEED [NOISE_KM=2.6]"""
from sim_force import *
p,out,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]); sig=float(sys.argv[4]) if len(sys.argv)>4 else 2.6; z=np.load(p); extra=str(z["extra"]); end=int(z["end"]); f,D=load(p+":real"); rng=np.random.default_rng(seed)
X,M,t,d=data(1992,end,"out/forces/blind/fixes.parquet"); T,N=M.shape; S=np.full((T,N),-1); X0=X.copy(); lane={}
row={(round(a,6),round(b,6),int(q)):s for a,b,q,s in zip(d.x,d.y,d.day,pd.factorize(d.seg)[0])}
for i,j in zip(*np.nonzero(M)): S[i,j]=row[round(X[i,j,0],6),round(X[i,j,1],6),int(t[i])]
x=np.zeros((N,2)); v=np.zeros((N,2)); cur=np.full(N,-1); age=np.zeros(N); gone=np.zeros(N,bool); n=20; dt=1/n; L=np.linalg.cholesky(2*(D+D.T)/2*dt); far=0
for i in range(T):
    old=M[i]&(S[i]==cur)&(age>=100); cur[old]=-1; M[i,old]=False      # every 100 days: one day off, then restart at the recorded position, so the paths visit the same places
    new=M[i]&(S[i]!=cur)
    for j in np.nonzero(new)[0]:
        k=np.nonzero((S[:,j]==S[i,j])&(np.arange(T)>=i))[0]; age[j]=0; gone[j]=False; x[j]=X0[i,j]; v[j]=(X0[k[1],j]-X0[i,j])/(k[1]-i) if len(k)>1 else 0; cur[j]=S[i,j]
    lost=M[i]&gone; far+=lost.sum(); M[i,lost]=False; X[i,M[i]]=x[M[i]]
    for q in range(n): v=v+f(x,v,t[i]+q*dt+np.zeros(N))*dt+rng.normal(size=(N,2))@L.T; x=x+v*dt
    age+=1; b=~np.isfinite(x).all(1)|(np.abs(x).max(1)>4900)|~np.isfinite(v).all(1); gone|=b; x[b]=0; v[b]=0
    if i%1000==0: say("day",i,"of",T)
say("simulated, days dropped because the path left the grid:",far,"of",int(M.sum())); assert far<.01*M.sum(); X[M]+=rng.normal(0,sig,(M.sum(),2)); F={**load_fields("real",end,extra),"f":sinlat}
B=force_basis(extra); coll=TrajectoryCollection.from_arrays(X=X,t=t.astype(float),mask=M,extras_global={k:function_extra(g) for k,g in F.items()},time_origin=0)
inf=UnderdampedLangevinInference(coll,max_memory_gb=2); inf.compute_diffusion_constant(); inf.infer_force_linear(B,preset="model-free"); inf.compute_force_error(); full=np.asarray(inf.force_coefficients,float).ravel(); se=np.asarray(inf.force_coefficients_stderr,float).ravel()
inf.sparsify_force(criterion="PASTIS",p=0.05,method="beam"); s=np.asarray(inf.force_support,int); c=np.zeros(B.n_features); c[s]=np.asarray(inf.force_coefficients,float).ravel()
np.savez(out,true=z["c"],full=full,se=se,c=c,labels=z["labels"],D=np.asarray(inf.report_dict()["diffusion_average"],float)); say("D true",D.round(1).tolist(),"refit",np.asarray(inf.report_dict()["diffusion_average"]).round(1).tolist())
for i in np.nonzero(z["c"])[0]: print(f"TRUE {z['labels'][i]:40s} {z['c'][i]:9.4g} refit {full[i]:9.4g} +- {se[i]:.2g} ratio {full[i]/z['c'][i]:.2f} kept {int(c[i]!=0)}")
print("false terms kept:",[str(z["labels"][i]) for i in s if z["c"][i]==0])
