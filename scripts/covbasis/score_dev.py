"""Development round on fold I (2010-2014): every version against base and against the current model. Rule in stopgo/PREREG.md, 2026-12-27. usage: score_dev.py [FOLD=I] tag_mode ..."""
import sys, os
exec(open(os.path.dirname(os.path.abspath(__file__))+"/score_val.py").read().split("M={")[0])
W=sys.argv[1]; names=sys.argv[2:]; M={"current":ev(f"{R}blind/detail_x_{W}_{W}_m_9a7fa2b9"),**{n:ev(f"{O}detail_x_{W}_{W}_m_dev_{n}") for n in names}}
def cmp(a,b,h,mv=True,sel=None):
    x,y=M[a][h],M[b][h]; assert (x.seg.values==y.seg.values).all() and (x.day.values==y.day.values).all(); k=(x.ok&(x.mv==mv)).values
    p,q=x.e.values[k],y.e.values[k]; lo,hi=boot(p,q,x.fam.values[k]); return p.mean(),q.mean(),100*(q.mean()/p.mean()-1),lo,hi
o=[]
for n in names:
    r=dict(version=n)
    for h in (30,90):
        _,q,d,lo,hi=cmp("current",n,h); r[f"{h}d km"]=round(q,1); r[f"{h}d vs current %"]=f"{d:+.1f} [{lo:+.1f},{hi:+.1f}]"; r.setdefault("mean %",0); r["mean %"]+=d/2
        _,_,d,lo,hi=cmp(names[0],n,h); r[f"{h}d vs {names[0]} %"]=f"{d:+.1f} [{lo:+.1f},{hi:+.1f}]"
    r["stuck 30/90 %"]="/".join(f"{cmp('current',n,h,False)[2]:+.1f}" for h in (30,90)); r["dead"]=int(M[n][90].dead.sum()); o.append(r)
print("current model",{h:round(cmp("current","current",h)[0],1) for h in (30,90)},"n",{h:int((M["current"][h].ok&M["current"][h].mv).sum()) for h in (30,90)}); print(pd.DataFrame(o).round(1).to_string())
