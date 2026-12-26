"""Would a cheaper screen have given the same verdict? Replays finished experiments on part of their saved forecasts. See PREREG.md, 2026-12-23. usage: small_sample.py [years|smart]"""
import os, sys, numpy as np, pandas as pd
from coastal import R,FAM
from missmap import es
rng=np.random.default_rng(0); PAIRS=[p for p in (("v14","v10"),("v14","v8"),("v14","v14c"),("v15","v14"),("v16","v14"),("v17","v14"),("ks","v14"),("v9","v8"),("v10","v9"),("v8","v5"),("v13","v10")) if all(os.path.exists(f"{R}stopgo/detail_x_{w}_{w}_m_{m}{d}.npz") for m in p for w in "ABCF" for d in ("","_d90"))]
C={}
def load(m,d):
    if (m,d) not in C:
        o=[]
        for w in "ABCF":
            z=np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{m}{d}.npz",allow_pickle=True); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); y=z["xe"][k]
            o.append((FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),np.full(k.sum(),w),z["day0"][k].astype(float),es(c,y),es(c[:,:100],y),z["x0"][k]))
        C[m,d]=[np.concatenate(q) for q in zip(*o)]
    return C[m,d]
def ci(a,b,f):
    u,i=np.unique(f,return_inverse=True); p,s=np.bincount(i,b-a),np.bincount(i,a); J=rng.integers(0,len(u),(1500,len(u))); q=100*p[J].sum(1)/s[J].sum(1); return 100*p.sum()/s.sum(),*np.percentile(q,[2.5,97.5])
sh=lambda v:"%+5.1f [%+5.1f,%+5.1f]"%v
print("change of energy in % (minus = new is better)")
if "smart" in sys.argv:
    big=[("v14","v10"),("v14","v8"),("v14","v14c"),("v15","v14"),("ks","v14")]; f,w,t=load("v14","_d90")[:3]; yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(t,"D")).year.values; Y=np.unique(yr); W={y:w[yr==y][0] for y in Y}; assert all(len(set(w[yr==y]))==1 for y in Y); N4=len(f)/4
    def grow(score):
        s=[]
        while (yr[np.isin(yr,s)].size<.95*N4) or len({W[y] for y in s})<4:
            left=[y for y in Y if y not in s and (W[y] not in {W[q] for q in s} or len({W[q] for q in s})==4)]; s.append(max(left,key=lambda y:score(s,y)))
        return sorted(int(y) for y in s)
    smart=grow(lambda s,y:len(set(f[yr==y])-set(f[np.isin(yr,s)]))/(yr==y).sum()); rnd=[grow(lambda s,y:rng.random()) for _ in range(20)]
    key=np.char.add(f,w); od=np.lexsort((t,key)); r=np.empty(len(f),int); _,ix=np.unique(key[od],return_index=True); st=np.zeros(len(f),int); st[ix]=1; r[od]=np.arange(len(f))-ix[np.cumsum(st)-1]
    print("smart years",smart); G=[("smart years",[np.isin(yr,smart)]),("random years",[np.isin(yr,s) for s in rnd]),("every 4th start",[r%4==s for s in range(4)])]
    for lab,gs in G:
        wd,off,hit,opp=[],[],0,0
        for n,o in PAIRS:
            a,b=load(o,"_d90"),load(n,"_d90"); full=ci(a[3],b[3],f)
            for g in gs:
                v=ci(a[3][g],b[3][g],f[g]); wd.append((v[2]-v[1])/(full[2]-full[1])); off.append(abs(v[0]-full[0]))
                if (n,o) in big: hit+=(v[1]>0 or v[2]<0) and v[0]*full[0]>0; opp+=v[0]*full[0]<0
                if lab=="smart years": print(f"   {n} vs {o}: full {sh(full)} smart {sh(v)}")
        print(f"{lab:16s}: forecasts {np.mean([g.sum() for g in gs]):.0f} of {len(f)}, families {np.mean([len(set(f[g])) for g in gs]):.0f} (max {max(len(set(f[g])) for g in gs)}) of {len(set(f))}; interval x{np.mean(wd):.2f}; distance from full {np.mean(off):.2f}; big clear changes {hit}/{len(big)*len(gs)}, wrong sign {opp}",flush=True)
    sys.exit()
if "years" in sys.argv:
    big={("v14","v10"),("v14","v8"),("v14","v14c"),("v15","v14"),("ks","v14")}
    for d,l in (("","30 d"),("_d90","90 d")):
        T={}
        for n,o in PAIRS:
            N,O=load(n,d),load(o,d); f,w,t=O[:3]; full=ci(O[3],N[3],f); yr=(pd.Timestamp("1976-01-01")+pd.to_timedelta(t,"D")).year.values
            key=np.char.add(f,w); od=np.lexsort((t,key)); r=np.empty(len(f),int); _,ix=np.unique(key[od],return_index=True); st=np.zeros(len(f),int); st[ix]=1; r[od]=np.arange(len(f))-ix[np.cumsum(st)-1]
            line=f"{l} {n:4s} vs {o:4s} full {sh(full)}"
            for q in (2,4):
                for lab,g in (("starts",r%q),("years",yr%q)):
                    v=[ci(O[3][g==s],N[3][g==s],f[g==s]) for s in range(q)]; e=T.setdefault((q,lab),dict(wd=[],off=[],hit=0,tot=0,opp=0,fam=[],n=[]))
                    e["wd"]+=[(a[2]-a[1])/(full[2]-full[1]) for a in v]; e["off"]+=[abs(a[0]-full[0]) for a in v]; e["fam"]+=[len(set(f[g==s])) for s in range(q)]; e["n"]+=[int((g==s).sum()) for s in range(q)]
                    if (n,o) in big and (full[1]>0 or full[2]<0): e["tot"]+=q; e["hit"]+=sum((a[1]>0 or a[2]<0) and a[0]*full[0]>0 for a in v); e["opp"]+=sum(a[0]*full[0]<0 for a in v)
                    line+=f" | 1/{q} {lab} {min(a[0] for a in v):+.1f} to {max(a[0] for a in v):+.1f}"
            print(line,flush=True)
        for (q,lab),e in T.items(): print(f"  == {l}, 1/{q} of the {lab:6s}: families {np.mean(e['fam']):.0f} of {len(set(f))}, forecasts {np.mean(e['n']):.0f} of {len(f)}; interval x{np.mean(e['wd']):.2f}; typical distance from the full estimate {np.mean(e['off']):.2f} points; big clear changes found {e['hit']}/{e['tot']}, wrong sign {e['opp']}",flush=True)
    sys.exit()
for d,l in (("","30 d"),("_d90","90 d")):
    for n,o in PAIRS:
        N,O=load(n,d),load(o,d); assert len(N[0])==len(O[0]) and np.allclose(N[5],O[5]); f,w,t=O[:3]; full=ci(O[3],N[3],f)
        key=np.char.add(f,w); od=np.lexsort((t,key)); r=np.empty(len(f),int); _,ix=np.unique(key[od],return_index=True); st=np.zeros(len(f),int); st[ix]=1; r[od]=np.arange(len(f))-ix[np.cumsum(st)-1]
        th={q:[ci(O[3][r%q==s],N[3][r%q==s],f[r%q==s]) for s in range(q)] for q in (2,4,8)}
        print(f"{l} {n:4s} vs {o:4s} full {sh(full)} | 100 paths {sh(ci(O[4],N[4],f))} | "+" | ".join(f"1/{q} of starts: {min(v[0] for v in th[q]):+.1f} to {max(v[0] for v in th[q]):+.1f}, width x{np.mean([v[2]-v[1] for v in th[q]])/(full[2]-full[1]):.1f}, clear {sum(v[1]>0 or v[2]<0 for v in th[q])}/{q}" for q in th)+" | single windows "+" ".join(f"{x}{ci(O[3][w==x],N[3][w==x],f[w==x])[0]:+.1f}" for x in "ABCF"),flush=True)
