"""Half the paths from the current model, half from a covariate version. Rule in stopgo/PREREG.md, 2026-12-27. usage: pool.py FOLD version ..."""
import sys, os
exec(open(os.path.dirname(os.path.abspath(__file__))+"/score_val.py").read().split("M={")[0])
W=sys.argv[1]; REG=[(-180,-120),(-120,-60),(-60,-30),(-30,0),(0,60),(60,120),(120,180)]
def raw(f): return {h:np.load(f"{f}{x}.npz",allow_pickle=True) for h,x in ((30,"_h30"),(90,""))}
cur=f"{R}blind/detail_x_{W}_{W}_m_9a7fa2b9"; A,Ez=raw(cur),ev(cur)
for n in sys.argv[2:]:
    f=f"{O}detail_x_{W}_{W}_m_dev_{n}_typical"; Bz,E2=raw(f),ev(f); gain=[]
    for h in (30,90):
        a,b,y=A[h]["cl"].astype(float),Bz[h]["cl"].astype(float),A[h]["xe"].astype(float); assert a.shape==b.shape and (A[h]["seg"]==Bz[h]["seg"]).all()
        e=es(np.concatenate([a[:,::2],b[:,1::2]],1),y); o=Ez[h]; k=(o.ok&o.mv).values
        for t,q in (("pool",e),("alone",E2[h].e.values)):
            for m,s in (("moving",k),("stuck",(o.ok&~o.mv).values)):
                p=o.e.values[s]; lo,hi=boot(p,q[s],o.fam.values[s]); d=100*(q[s].mean()/p.mean()-1); print(f"{n:6s} {t:5s} {h}d {m:6s} {p.mean():6.1f} -> {q[s].mean():6.1f} km {d:+5.1f}% [{lo:+.1f}, {hi:+.1f}]")
        x0=A[h]["x0"]; lon=np.degrees(np.arctan2(x0[:,0],x0[:,1])); T=(E2[h].e.values-o.e.values)[k].sum()
        print(f"   where, {n} alone {h}d:"," | ".join(f"{l}..{r}: n{s.sum()} fam{o.fam[s].nunique()} {100*(E2[h].e.values[s].mean()/o.e.values[s].mean()-1):+.0f}%" for l,r in REG if (s:=k&(lon>=l)&(lon<r)).sum()>4))
