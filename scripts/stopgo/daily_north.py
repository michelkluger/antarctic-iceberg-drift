"""Do day-to-day currents move bergs north of 60S, and would they lower v14's miss there? Rule in PREREG.md, 2026-12-23."""
import os
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"daily_currents.py"),encoding="utf-8").read().split("Q={(w,h)")[0]
assert s.count("_m_hykg")==1; exec(s.replace("_m_hykg","_m_v14"))
RN=3340; rng=np.random.default_rng(0); q95=lambda b:f"[{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}]"
# part 1
b=fx[~fx.grounded].copy(); b["seg"]=b.seg.astype(str); b=b[(b.day>=D0)&(b.day<=day[-1]-10)]; j=fx[["seg","day","x","y"]].copy(); j["seg"]=j.seg.astype(str); j["day"]-=10
m=b[["seg","day","x","y","family"]].merge(j,on=["seg","day"],suffixes=("","2")); P,E,t=m[["x","y"]].values,m[["x2","y2"]].values,m.day.values.astype(float); V=E-P; g=m.family.astype(str).values; no=np.hypot(*P.T)>RN
A={s:sum(anom(P+V*(k+.5)/10,t+k+s) for k in range(10)) for s in (0,365,-365)}
print("PART 1: 10-day moves along the real path, slope on the current anomaly")
for lab,k0 in (("north of 60S",no),("south of 60S",~no)):
    for s in (0,365,-365):
        k=k0&np.isfinite(A[0]).all(1)&np.isfinite(A[s]).all(1); u,i=np.unique(g[k],return_inverse=True); J=rng.integers(0,len(u),(4000,len(u))); r={}
        W=V[k]-V[k].mean(0)
        for c in {0,s}: n=np.bincount(i,(A[c][k]*W).sum(1)); d=np.bincount(i,(A[c][k]**2).sum(1)); r[c]=(n.sum()/d.sum(),n[J].sum(1)/d[J].sum(1),np.corrcoef(A[c][k].ravel(),W.ravel())[0,1])
        print(f"  {lab} | {'real year' if s==0 else f'{s:+d} days'}: n {k.sum()}, families {len(u)}, slope {r[s][0]:+.2f} {q95(r[s][1])}, corr {r[s][2]:+.2f}"+("" if s==0 else f" | real minus this {r[0][0]-r[s][0]:+.2f} {q95(r[0][1]-r[s][1])}"),flush=True)
# part 2
def pc(e,b0,f,n=4000):                                                            # % energy change, pooled and with families counted equally
    u,i=np.unique(f,return_inverse=True); a,c=np.bincount(i,e),np.bincount(i,b0); J=rng.integers(0,len(u),(n,len(u))); r=a/c; return f"{100*a.sum()/c.sum():+.2f}% {q95(100*a[J].sum(1)/c[J].sum(1))}, families equal {100*r.mean():+.2f}% {q95(100*r[J].mean(1))}"
B_=(0,.25,.5,.75,1)
print("PART 2: v14 shifted by b x the anomaly along its own line, moving bergs, north of 60S at the start")
for h in (30,90):
    D={}
    for w in "AB":
        q=load(w,h); k=np.hypot(*q["x0"].T)>RN; q={a:v[k] for a,v in q.items()}; b0=en(q["c"],q["sp"],q["y"]); e={}
        for s in (0,365,-365):
            for bb in B_: S=path(q,h,bb,shift=s); e[s,bb]=np.where(np.isfinite(S[:,0]),en(q["c"]+bb*np.nan_to_num(S)[:,None],q["sp"],q["y"])-b0,np.nan)
        S0=path(q,h,0); D[w]=dict(e=e,b0=b0,f=q["fam"],S=S0,r=q["y"]-q["g"])
    pick={}
    for w,o in ("AB","BA"):
        k=~np.isin(D[o]["f"],D[w]["f"])&np.isfinite(D[o]["e"][0,1]); pick[w]=min(B_,key=lambda b:np.nansum(D[o]["e"][0,b][k])) if k.any() else 0
        print(f"  {h} d window {w}: n {len(D[w]['b0'])}, families {len(set(D[w]['f']))}; b learned on {o} without shared families ({k.sum()} forecasts, {len(set(D[o]['f'][k]))} families) = {pick[w]}; by b in hindsight "+", ".join(f"{b}: {100*np.nansum(D[w]['e'][0,b])/D[w]['b0'][np.isfinite(D[w]['e'][0,b])].sum():+.1f}%" for b in B_))
    f=np.concatenate([D[w]["f"] for w in "AB"]); b0=np.concatenate([D[w]["b0"] for w in "AB"]); S=np.concatenate([D[w]["S"] for w in "AB"]); r=np.concatenate([D[w]["r"] for w in "AB"]); ok=np.isfinite(S[:,0]); print(f"  {h} d summed anomaly {np.hypot(*S[ok].T).mean():.0f} km, miss per km of anomaly {slope(S[ok],r[ok],f[ok])}")
    for lab,bw in (("learned b",pick),("b 0.5, information",dict(A=.5,B=.5))):
        X={s:np.concatenate([D[w]["e"][s,bw[w]] for w in "AB"]) for s in (0,365,-365)}; k=np.isfinite(X[0]); print(f"  {h} d {lab}: real {pc(X[0][k],b0[k],f[k])}"); k&=~np.isin(f,["B15","B09"]); print(f"      without B15, B09: {pc(X[0][k],b0[k],f[k])}")
        for s in (365,-365): k=np.isfinite(X[0])&np.isfinite(X[s]); print(f"      {s:+d} days (n {k.sum()}): wrong year {pc(X[s][k],b0[k],f[k])} | real minus wrong {pc((X[0]-X[s])[k],b0[k],f[k])}",flush=True)
