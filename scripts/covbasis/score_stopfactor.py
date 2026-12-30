"""Tuned stop factors against factors of 1, fold I (2010-2014). Rule in stopgo/PREREG.md, 2026-12-27."""
import os
exec(open(os.path.dirname(os.path.abspath(__file__))+"/score_val.py").read().split("M={")[0])
M={n:ev(f"{O}detail_x_I_I_m_dev_wc_{n}") for n in ("typical","sf-rerun","sf-final","sf-one")}
for h in (30,90): print(h,"d: largest score difference, rerun against the saved run:",np.abs(M["typical"][h].e-M["sf-rerun"][h].e).max())
for a,b in (("sf-final","sf-one"),("sf-rerun","sf-one"),("sf-rerun","sf-final")):
    for mv in (True,False):
        for h in (30,90):
            x,y=M[a][h],M[b][h]; assert (x.seg.values==y.seg.values).all() and (x.day.values==y.day.values).all(); k=(x.ok&(x.mv==mv)).values; p,q=x.e.values[k],y.e.values[k]; lo,hi=boot(p,q,x.fam.values[k])
            print(f"{b} against {a} {h} d {'moving' if mv else 'stuck '} n={k.sum()} fam={x.fam[k].nunique()}: {p.mean():.1f} -> {q.mean():.1f} km {100*(q.mean()/p.mean()-1):+.1f}% [{lo:+.1f}, {hi:+.1f}]")
