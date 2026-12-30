"""Forecasts with state-dependent noise D(x,v) against constant noise, 2010-2019, same starts and draws. Rule in stopgo/PREREG.md, 2026-12-29. score_mult.py [short] = 3, 7, 14 and 30 days"""
import os,sys
exec(open(os.path.dirname(os.path.abspath(__file__))+"/score_val.py",encoding="utf-8").read().replace('((30,"_h30"),(90,""))',"HZ").split("M={")[0])
SH="short" in sys.argv; HZ=((3,"_h3"),(7,"_h7"),(14,"_h14"),(30,"")) if SH else ((30,"_h30"),(90,"")); HS=[h for h,_ in HZ]; T0="m_mults_" if SH else "m_mult_"
K=[k for k in "ABCSPVHE" if all(os.path.exists(f"{O}detail_x_{w}_{T0}{k}.npz") for w in "IJ")]
M={(w,k):ev(f"{O}detail_x_{w}_{T0}{k}") for w in "IJ" for k in K}
P={k:{h:pd.concat([M[w,k][h].assign(w=w) for w in "IJ"],ignore_index=True) for h in HS} for k in K}
for mv in (True,False):
    print("\nMOVING" if mv else "\nSTUCK")
    for h in HS:
        for k in K: q=P[k][h]; q=q[q.ok&(q.mv==mv)]; print(f"  {h} d {k} n={len(q)} energy {q.e.mean():6.2f}  miss median {q.miss.median():6.1f} average {q.miss.mean():6.1f}  in 90% area {100*q.in90.mean():.0f}%  moved real/simulated {q.move.mean():.0f}/{q.sim.mean():.0f} km  blown up {int(q.dead.sum())}")
def cmp(a,b,mv=True):
    ok=True
    for h in HS:
        x,y=P[a][h],P[b][h]; assert (x.seg.values==y.seg.values).all() and (x.day.values==y.day.values).all(); k=(x.ok&(x.mv==mv)).values; r=[]
        for m in (k,k&(x.w=="I").values,k&(x.w=="J").values): p,q=x.e.values[m],y.e.values[m]; lo,hi=boot(p,q,x.fam.values[m]); r.append((100*(q.mean()/p.mean()-1),lo,hi))
        ok&=r[0][2]<0 and r[1][0]<0 and r[2][0]<0
        print(f"  {b} against {a} {h} d {'moving' if mv else 'stuck '} n={k.sum()} fam={x.fam[k].nunique()}: "+"   ".join(f"{t} {c:+.1f}% [{lo:+.1f}, {hi:+.1f}]" for t,(c,lo,hi) in zip(("both","2010-14","2015-19"),r)),flush=True)
    return ok
print("\nENERGY SCORE, negative = better"); T={(a,b):cmp(a,b) for a,b in (("B","C"),("S","C"),("A","C"),("A","B"),("A","S"),("A","P"),("A","V"),("P","C"),("V","C")) if a in K and b in K}
print("stuck"); [cmp(a,"C",False) for a in "BA"]
if "H" in K: print("held days taken out of the training tracks"); print("RULE HELD DAYS:","IMPROVES" if cmp("B","H") else "no clear improvement (or worse: see the interval)"); cmp("B","H",False)
if "E" in K: print("D(x,v) fitted without suspect positions"); e=[cmp(a,"E") for a in "BAC"]; print("RULE CLEAN D:","IMPROVES" if e[0] else "no clear improvement (or worse)","| HELPS OVER PLAIN NOISE" if e[1] else "| no clear help over plain noise"); cmp("B","E",False)
print("RULE:","IMPROVES" if T["B","C"] and T["S","C"] else "no clear improvement on the current model (or worse: see the interval)","| HELPS OVER PLAIN NOISE" if T["A","C"] else "| no clear help over plain noise")
