"""Second try for stuck bergs: 90% circle around the start, radius max(90% of path distances, R0). R0 learned on two windows, checked on the third and on 2026. See PREREG.md."""
src=open("C:/Users/miche/iceberg-drift/scripts/stopgo/widen.py",encoding="utf-8").read(); exec(src[:src.index("    for st in (\"moving\",\"stuck\"):")].replace("for d,sf,dn in","ALL={}\nfor d,sf,dn in")+"    ALL[d]=(W,NN)\n")
def prep(z,k): return np.hypot(*(z["xe"][k]-z["x0"][k]).T),np.percentile(np.hypot(*(z["cl"][k].astype(float)-z["x0"][k][:,None]).transpose(2,0,1)),90,axis=1)
def need(P): return wq([np.where(y<=r,0,y) for y,r in P])                         # smallest R0 that makes the circles hold 90%
def wq(vals,q=.9): v=np.concatenate(vals); w=np.concatenate([np.full(len(a),1/len(a)) for a in vals]); o=np.argsort(v); return float(v[o][np.searchsorted(np.cumsum(w[o])/w.sum(),q)])
for d,(W,NN) in ALL.items():
    P={w:prep(W[w][0],W[w][1]["stuck"]) for w in "ABC"}; R0=need(P.values()); o=[]; b0=[]; b1=[]
    for w in "ABC":
        r=need([P[q] for q in "ABC" if q!=w]); f=W[w][2][W[w][1]["stuck"]]; y,c=P[w]; a,b=cov(y-c,0,f),cov(y-np.maximum(c,r),0,f); b0.append(a[1]); b1.append(b[1]); o.append(f"{w} {a[0]} -> {b[0]} (R0 {r:.0f})")
    y,c=prep(NN[0],NN[1]["stuck"]); fk=NN[2][NN[1]["stuck"]]; e0,e1=[np.abs(np.array(q)-.9).mean() for q in (b0,b1)]
    print(f"{d}d stuck circle: R0={R0:.0f} km | "+"; ".join(o)+f" | mean gap {e0:.1%} -> {e1:.1%} | rule {'PASS' if e1<e0 and max(b1)<=.96 else 'FAIL'} | 2026: {cov(y-c,0,fk)[0]} -> {cov(y-np.maximum(c,R0),0,fk)[0]}, median radius {np.median(np.maximum(c,R0)):.0f} km")
