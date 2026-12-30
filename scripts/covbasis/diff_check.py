"""Where is the linear state-dependent D not positive, and how much does it vary? usage: diff_check.py OUT.npz [END=2014] [all|place|speed] [errors = suspect positions of track_errors.csv masked]"""
from sym import *
end=int(sys.argv[2]) if len(sys.argv)>2 else 2014
F={**load_fields(train_end=end,want="wc"),"f":sinlat}; X,M,t,d=data(1992,end,"out/forces/blind/fixes.parquet",fresh=sys.argv[4] if len(sys.argv)>4 else False)
coll=TrajectoryCollection.from_arrays(X=X,t=t.astype(float),mask=M,extras_global={k:function_extra(f) for k,f in F.items()},time_origin=0)
B,Q=force_basis("wc"),diff_basis(); part=sys.argv[3] if len(sys.argv)>3 else "all"
if part!="all": Q=Q[{"place":[0,1,2,3,4],"speed":[0,5]}[part]]
inf=UnderdampedLangevinInference(coll,max_memory_gb=2); inf.compute_diffusion_constant(); D0=np.asarray(inf.report_dict()["diffusion_average"],float).reshape(2,2)
inf.infer_force_linear(B,preset="model-free"); inf.infer_diffusion_linear(Q); inf.compute_diffusion_error()
full=np.asarray(inf.diffusion_coefficients,float).ravel(); se=np.asarray(inf.diffusion_coefficients_stderr,float).ravel(); inf.sparsify_diffusion(criterion="PASTIS",p=0.05); s=np.asarray(inf.diffusion_support,int); kept=np.zeros(len(full)); kept[s]=np.asarray(inf.diffusion_coefficients,float).ravel()
d=d.sort_values(["seg","day"]).reset_index(drop=True); g=d.groupby("seg"); ok=((g.day.shift(-1)-d.day)==1)&((d.day-g.day.shift(1))==1); v=np.c_[g.x.shift(-1)-g.x.shift(1),g.y.shift(-1)-g.y.shift(1)]/2; d=d[ok]; v=v[ok.values]; x=d[["x","y"]].values
one=lambda x,v,t: (Q(x[None],v=v[None],extras={**F,"time":t})[0],F["ice_cover"](x,t),F["coast"](x),F["depth"](x)); fn=jax.jit(jax.vmap(one)); out=[fn(jnp.asarray(x[i:i+4000]),jnp.asarray(v[i:i+4000]),jnp.asarray(d.day.values[i:i+4000],float)) for i in range(0,len(x),4000)]
q,ice,co,dep=[np.concatenate([np.asarray(o[k],float).reshape((len(o[0]),)+np.shape(o[k])[1:]) for o in out]) for k in range(4)]; q=q.reshape(len(x),2,2,-1); assert q.shape[-1]==len(full)
np.savez(sys.argv[1],end=end,part=part,full=full,se=se,kept=kept,D0=D0,labels=np.array(Q.labels),x=x,v=v,day=d.day.values,ice=ice,coast=co,depth=dep)
print("D constant",D0.round(2).tolist()); [print(f"TERM {l:40s} {a:9.4g} +- {b:.2g}  PASTIS {c:.4g}") for l,a,b,c in zip(Q.labels,full,se,kept)]
sp=np.hypot(*v.T); pc=lambda a: np.percentile(a,[0,1,5,25,50,75,95,99,100]).round(2).tolist()
for n,c in (("full",full),("PASTIS",kept)):
    e=np.linalg.eigvalsh(np.einsum("nijk,k->nij",q,c)); bad=e[:,0]<=0; print("==",n,"points",len(e),"smallest eigenvalue <=0:",int(bad.sum()),f"{100*bad.mean():.2f}%","both <=0:",int((e[:,1]<=0).sum()),"tracks touched",d.seg[bad].nunique(),"of",d.seg.nunique())
    print("  percentiles 0,1,5,25,50,75,95,99,100"); print("  small eig",pc(e[:,0])); print("  large eig",pc(e[:,1])); print("  mean D",pc(e.mean(1))); print("  anisotropy large/small, positive points",pc(e[~bad,1]/e[~bad,0]))
    for lab,m in (("ice>0.8",ice>.8),("ice<0.15",ice<.15),("ice 0.15-0.8",(ice>=.15)&(ice<=.8)),("speed<1",sp<1),("speed 1-5",(sp>=1)&(sp<5)),("speed 5-15",(sp>=5)&(sp<15)),("speed>15",sp>=15)): print(f"  {lab:14s} n {m.sum():6d} bad {100*bad[m].mean():6.2f}%  mean D median {np.median(e[m].mean(1)):.2f}")
    if bad.any(): print("  bad points: ice, coast, depth, speed medians",[round(float(np.median(a[bad])),3) for a in (ice,co,dep,sp)],"all",[round(float(np.median(a)),3) for a in (ice,co,dep,sp)])
