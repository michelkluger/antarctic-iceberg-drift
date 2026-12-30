"""How much of the v v^T noise does the tracking-error scan remove when there are no errors? Rule in stopgo/PREREG.md, 2026-12-29 05:45."""
import os,sys; os.environ["JAX_ENABLE_X64"]="1"; sys.argv=[sys.argv[0]]
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+"/..")
exec(open(H+"/mult_check.py",encoding="utf-8").read().split('print("true:')[0])
from track_errors import scan
R_=[]
for seed in range(31,36):
    r=np.random.default_rng(seed); X=paths(G,S2,B2,200,200,r,.02); X=X+r.normal(0,2.6,X.shape); keep=np.ones(X.shape[:2],bool); n={}
    for i,x in enumerate(X):
        for kind,a,b in scan(x,np.arange(200),131.):
            n[kind]=n.get(kind,0)+1
            if kind in ("SPIKE","LEAP"): keep[i,a:b+1]=False
            else: keep[i,b+1]=False
    row=[]
    for m in (np.ones_like(keep),keep):
        inf=UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=X.transpose(1,0,2),t=np.arange(200.),mask=m.T,time_origin=0),max_memory_gb=2)
        inf.compute_diffusion_constant(); inf.infer_force_linear(v_,preset="model-free"); inf.infer_diffusion_linear(Q); row+=list(np.ravel(inf.diffusion_coefficients).astype(float))
    R_.append(row); print(seed,"events",n,"positions removed",f"{100*(~keep).mean():.2f}%","s2, b2 before",np.round(row[:2],4),"after",np.round(row[2:],4),flush=True)
m=np.mean(R_,0); print("mean",m.round(4),"SHARE f of b2 surviving",round(m[3]/m[1],2))
