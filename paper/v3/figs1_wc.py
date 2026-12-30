"""Supplement Figure S1: coefficients of the covariate equation put into simulated tracks and recovered (refit_wc_0/1.npz of covbasis/refit.py)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R="C:/Users/miche/iceberg-drift/"; z=[np.load(R+f"out/forces/cov/refit_wc_{k}.npz",allow_pickle=True) for k in (0,1)]
t=z[0]["true"]; assert np.allclose(t,z[1]["true"]); i=np.nonzero(t)[0]; r=np.array([a["full"][i]/t[i] for a in z]); kept=np.array([a["c"][i]!=0 for a in z]); lab=[str(l) for l in z[0]["labels"][i]]
import sys; sys.stdout.reconfigure(encoding="utf-8")
for n,a in enumerate(lab): print(n,a,round(float(t[i][n]),4),r[:,n].round(2),kept[:,n])
print("within 20% in both",int((abs(r-1)<=.2).all(0).sum()),"kept",kept.sum(1),"false",[int(((a["c"]!=0)&(t==0)).sum()) for a in z],"D",[a["D"].round(1).tolist() for a in z])
import json,os
if not os.path.exists(R+"paper/v3/figs1_names.json"): raise SystemExit
nm=json.load(open(R+"paper/v3/figs1_names.json",encoding="utf-8")); assert len(nm)==len(i); o=np.argsort(abs(r-1).max(0))[::-1]
plt.rcParams.update({"font.family":"Arial","font.size":9}); f,a=plt.subplots(figsize=(6.5,5.4)); a.axvspan(.8,1.2,color="#e8eef2",lw=0); a.axvline(1,color="#1d2429",lw=.8); a.axvline(0,color="#c3cacf",lw=.8)
for k,(c,m) in enumerate((("#ff7f0e","o"),("#1f77b4","s"))):
    y=np.arange(len(i))+(.14 if k==0 else -.14); a.scatter(r[k][o],y,s=30,color=c,marker=m,edgecolor="white",lw=.6,zorder=3,label=f"set {k+1}")
a.set_yticks(range(len(i)),[nm[j] for j in o]); a.set_xlabel("Recovered value divided by the true value"); a.legend(frameon=False,loc="lower right"); a.spines[["top","right","left"]].set_visible(False); a.tick_params(axis="y",length=0); a.grid(axis="x",color="#e6e8ea",lw=.6); a.set_axisbelow(True)
f.tight_layout(); f.savefig(R+"paper/v3/out/figs1_wc.png",dpi=300)
