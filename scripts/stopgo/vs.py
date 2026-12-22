"""Compare model versions with a base on windows A, B, C, F at 30 and 90 days, moving bergs. usage: vs.py BASE NAME... (names without the window letter, e.g. m_hykg m_ic)"""
import sys, os, numpy as np
from missmap import R,es,gm
from missmap90 import boot,en,md,rm,fam
P=lambda w,n,s: f"{R}stopgo/detail_x_{w}_{w}_{n}{s}.npz"; b=sys.argv[1]; MO={}
for n in sys.argv[2:]:
    for d,s in ((30,""),(90,"_d90")):
        E,M,St,cov=[],[],[],[]
        for w in "ABCF":
            if not (os.path.exists(P(w,n,s)) and os.path.exists(P(w,b,s))): continue
            z,q=(dict(np.load(P(w,v,s),allow_pickle=True)) for v in (b,n)); assert np.allclose(z["x0"],q["x0"]); k=~z["gpast"].astype(bool); y=z["xe"]
            if (w,d) not in MO: c=z["cl"].astype(float); MO[w,d]=(es(c,y),np.hypot(*(y-gm(c)).T))
            c=q["cl"].astype(float); e0,m0=MO[w,d]; e1,m1=es(c,y),np.hypot(*(y-gm(c)).T); f=fam(z,np.ones(len(k),bool)); E.append((e0[k],e1[k],f[k])); M.append((m0[k],m1[k],f[k])); St.append((e0[~k],e1[~k],f[~k])); cov.append((z["d2"][k]<=4.605).mean()); cov.append((q["d2"][k]<=4.605).mean())
            print(f"{n} {d} d {w}: moving energy % {boot(E[-1:],en)} | median {np.median(m0[k]):.1f} -> {np.median(m1[k]):.1f} km | rms % {boot(M[-1:],rm)} | in 90% area {cov[-2]:.0%} -> {cov[-1]:.0%}",flush=True)
        if len(E)>1: print(f"{n} {d} d POOLED {len(E)} windows: moving energy % {boot(E,en)} | median km {boot(M,md)} | rms % {boot(M,rm)} | stuck energy % {boot(St,en)}",flush=True)
