"""Write the reduced versions k7 and ks of v14's force numbers (see knobs.py and PREREG.md, 2026-12-23)."""
import numpy as np
from coastal import R
Z={w:np.load(f"{R}stopgo/GMV_{w}.npz",allow_pickle=True) for w in "ABC"}; z=Z["A"]; n=len(z["c"]); OFF=int(z["OFF"]); I=np.eye(n)
units={str(a):[int(i) for i in str(s).split(",")] for a,s in zip(z["units"],z["idx"])}; units["friction (all bergs, any depth)"]=list(range(OFF,OFF+4)); assert sorted(sum(units.values(),[]))==list(range(n))
def one(ix): t=np.zeros((n,1)); t[[ix[0],ix[3]],0]=1; return t
def solve(w,T): G,M=Z[w]["G"],Z[w]["M"]; a=np.linalg.solve(T.T@G@T,T.T@M); return T@a,float(a@(T.T@M))
Q={w:solve(w,I)[1] for w in "ABC"}
def cost(st): T=np.hstack([b for b in st.values() if b is not None]); return max(100*(1-solve(w,T)[1]/Q[w]) for w in "ABC"),T
full={k:I[:,ix] for k,ix in units.items()}
drop7=[k for k in full if cost({**full,k:None})[0]<1]; k7={k:(None if k in drop7 else one(units[k]) if len(units[k])==4 else b) for k,b in full.items()}
st=dict(full)
while True:
    mv=[]
    for k,b in st.items():
        if b is None: continue
        mv.append((cost({**st,k:None})[0],k,None,"drop"))
        if b.shape[1]==4: mv.append((cost({**st,k:one(units[k])})[0],k,one(units[k]),"one number"))
    c,k,b,how=min(mv,key=lambda q:q[0])
    if c>=1: print(f"stop: the next cheapest ({how}: {k}) would bring the total to {c:.2f}%"); break
    st[k]=b; print(f"{how:10s} {k:34s} total cost {c:.2f}%  numbers left {sum(x.shape[1] for x in st.values() if x is not None)}")
for nm,s in (("k7",k7),("ks",st)):
    c,T=cost(s); print(f"\n{nm}: {T.shape[1]} numbers, cost {c:.2f}%; dropped {[k for k,b in s.items() if b is None]}")
    for w in "ABC":
        e=dict(np.load(f"{R}stopgo/exp_{w}_{w}_m_cf.npz",allow_pickle=True)); e["c"]=solve(w,T)[0]; print("  ",w,{k:np.round(e["c"][units[k]],2).tolist() for k,b in s.items() if b is not None})
        for o in ([w] if w!="C" else ["C","F"]): np.savez(f"{R}stopgo/exp_{o}_{w}_m_{nm}fit.npz",**e)
