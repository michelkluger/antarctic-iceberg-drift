"""Take the fitting errors found with fake bergs out of v14's force numbers. usage: fix_numbers.py write | check. Rule in PREREG.md, 2026-12-23."""
import sys, numpy as np
from coastal import R
O=R+"stopgo/"; g=lambda p:dict(np.load(p,allow_pickle=True)); T=g(O+"exp_A_A_m_cf.npz"); f=[g(f"{R}fake_froz{k}/exp_A_A_m_cf.npz") for k in (0,1)]; NF=int(T["NF"]); G=slice(NF,NF+4)
fl=lambda q,k:q[k].astype(float); mem=lambda c:(-1/np.real(np.linalg.eigvals(c[G].reshape(2,2)))).mean(); key=lambda q:np.array([np.diag(fl(q,"D")).mean(),mem(fl(q,"c")),fl(q,"c")[0]])
if sys.argv[1]=="write":
    dc=fl(T,"c")-np.mean([fl(q,"c") for q in f],0); dD=fl(T,"D")-np.mean([fl(q,"D") for q in f],0); u=[str(x) for x in T["units"]]; print("units",len(u),"numbers",len(dc),"NF",NF)
    for v in ("cc","cs"):
        for w in "ABC":
            e=g(f"{O}exp_{w}_{w}_m_cf.npz"); c=fl(e,"c"); m=np.ones(len(c),bool)
            if v=="cs": m[:]=False; m[0]=True; m[G]=True
            e["c"]=c+np.where(m,dc,0); e["D"]=fl(e,"D")+dD; k=key(e); n=len(c); base=e["c"][G].reshape(2,2)
            off=[i for i,x in enumerate(u) if "friction correction" in x]; print(v,w,f"D {k[0]:.1f} memory {k[1]:.2f} d map {k[2]:.3f}; largest change {np.abs(np.where(m,dc,0)).max():.2f}")
            for o in ([w] if w!="C" else ["C","F"]): np.savez(f"{O}exp_{o}_{w}_m_{v}fit.npz",**e)
else:
    t=key(T); print("measured on real tracks: D %.1f memory %.2f map %.3f"%tuple(t))
    for l,tag in (("v14",""),("cc","_cc"),("cs","_cs")):
        k=np.mean([key(g(f"{R}fake_froz{tag}{i}/exp_A_A_m_cf.npz")) for i in (0,1)],0); d=100*(k/t-1); print(f"{l:4s} frozen and refitted: D {k[0]:.1f} ({d[0]:+.0f}%) memory {k[1]:.2f} ({d[1]:+.0f}%) map {k[2]:.3f} ({d[2]:+.0f}%) -> {'PASS' if np.abs(d).max()<=5 else 'fail'}")
