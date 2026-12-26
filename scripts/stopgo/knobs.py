"""Which of v14's 35 fitted force numbers overlap or can go? From the solved system (experiments.py dumpg). Rule in PREREG.md, 2026-12-23."""
import numpy as np
from coastal import R
Z={w:np.load(f"{R}stopgo/GMV_{w}.npz",allow_pickle=True) for w in "ABC"}; U=["average drift map (one factor)"]+[]; z=Z["A"]; OFF=int(z["OFF"])
units=[(str(n),[int(i) for i in str(s).split(",")]) for n,s in zip(z["units"],z["idx"])]; have=set(sum((i for _,i in units),[])); miss=[i for i in range(len(z["c"])) if i not in have]
if miss: units.append(("friction (all bergs, any depth)" if miss==list(range(OFF,OFF+4)) else "unnamed",miss))
assert sorted(sum((i for _,i in units),[]))==list(range(len(z["c"])))
def solve(G,M,T):                                                                # keep only the columns of T (n x k): the best numbers and what they explain
    g=T.T@G@T; m=T.T@M; a=np.linalg.solve(g,m); return a,float(a@m)
S={}
for w in "ABC":
    G,M=Z[w]["G"],Z[w]["M"]; asy=np.abs(G-G.T).max()/np.abs(np.diag(G)).max(); c=np.linalg.solve(G,M); old=np.load(f"{R}stopgo/exp_{w}_{w}_m_cf.npz",allow_pickle=True)["c"]
    d=np.sqrt(np.diag(G)); C=G/np.outer(d,d); S[w]=(G,M,c,float(c@M),C); print(f"fit {w}: solve against saved fit {np.abs(c-old).max():.1e}, asymmetry of the matrix {asy:.1e}, condition number (scaled) {np.linalg.cond((C+C.T)/2):.0f}")
n=len(c); I=np.eye(n)
print("\ncost = loss in % of what all terms explain together, after re-solving the rest; overlap = share of the group's signal the others can copy")
print(f"{'group':36s} n | overlap A/B/C | cost of dropping A/B/C | numbers in A, B, C")
for name,ix in units:
    ov,co,cf=[],[],[]
    for w in "ABC":
        G,M,c,Q,_=S[w]; Gs=(G+G.T)/2; o=[i for i in range(n) if i not in ix]; Sch=Gs[np.ix_(ix,ix)]-Gs[np.ix_(ix,o)]@np.linalg.solve(Gs[np.ix_(o,o)],Gs[np.ix_(o,ix)]); a=c[ix]; ov.append(1-(a@Sch@a)/(a@Gs[np.ix_(ix,ix)]@a)); co.append(100*(Q-solve(G,M,I[:,o])[1])/Q); cf.append(np.round(a,2).tolist())
    print(f"{name:36s} {len(ix)} | "+" / ".join(f"{100*v:3.0f}%" for v in ov)+" | "+" / ".join(f"{v:6.2f}%" for v in co)+" | "+"  ".join(map(str,cf))+("   <- candidate" if max(co)<1 else ""))
print("\none number instead of a 2x2 matrix (same in all directions, no turning); in brackets: with turning allowed, two numbers")
cand=[]
for name,ix in units:
    if len(ix)!=4: continue
    co,c2=[],[]
    for w in "ABC":
        G,M,c,Q,_=S[w]; o=[i for i in range(n) if i not in ix]; t=np.zeros((n,1)); t[[ix[0],ix[3]],0]=1; r=np.zeros((n,1)); r[ix[1],0]=-1; r[ix[2],0]=1; co.append(100*(Q-solve(G,M,np.c_[I[:,o],t])[1])/Q); c2.append(100*(Q-solve(G,M,np.c_[I[:,o],t,r])[1])/Q)
    print(f"{name:36s} | "+" / ".join(f"{v:.2f}%" for v in co)+"  ("+" / ".join(f"{v:.2f}%" for v in c2)+")"+("   <- candidate" if max(co)<1 else "")); 
print("\nstrongest pairs of single terms (|correlation| over 0.7 in all three fits):")
lab=[None]*n
for name,ix in units:
    for k,i in enumerate(ix): lab[i]=f"{name} #{k+1}"
for i in range(n):
    for j in range(i):
        v=[S[w][4][i,j] for w in "ABC"]
        if min(abs(np.array(v)))>.7: print("  ",lab[j],"~",lab[i]," ".join(f"{q:+.2f}" for q in v))
def reduce(T,lab): print(f"{lab}: {T.shape[1]} numbers | cost "+" / ".join(f"{100*(S[w][3]-solve(S[w][0],S[w][1],T)[1])/S[w][3]:.2f}%" for w in "ABC"))
drop=[ix for name,ix in units if max(100*(S[w][3]-solve(S[w][0],S[w][1],I[:,[i for i in range(n) if i not in ix]])[1])/S[w][3] for w in "ABC")<1]
D=sum(drop,[]); cols=[i for i in range(n) if i not in D]; reduce(I[:,cols],"\nall droppable groups gone together")
T=[]
for name,ix in units:
    if ix in drop: continue
    if len(ix)==4: t=np.zeros((n,1)); t[[ix[0],ix[3]],0]=1; T.append(t)
    else: T.append(I[:,ix])
reduce(np.hstack(T),"and every remaining matrix one number")
print("total explained, by fit:",{w:round(S[w][3],3) for w in "ABC"})
