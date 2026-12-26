"""Blind choice of the model terms on data to 2019. Rule in stopgo/PREREG.md, 'Blind rebuild'. usage: choose.py [base]   (base: only the start model, as a smoke test). Finished runs are reused, so it can be restarted."""
import os, sys, json, subprocess, hashlib, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
R="C:/Users/miche/iceberg-drift/"; O=R+"out/forces/blind/"; PYX="C:/Users/miche/.venvs/iceberg-sfi/Scripts/python"
fx=pd.read_parquet(O+"fixes.parquet"); assert (pd.Timestamp("1976-01-01")+pd.Timedelta(days=int(fx.day.max()))).year<=2019, "later data in the selection folder"
ROW={(s,int(d)):i for i,(s,d) in enumerate(zip(fx.seg,fx.day))}; XY=fx[["x","y"]].values
BASE="basis=fixed ground groundv allends starts=past twostate h30 v4 memtau=10 batch jax bch=100 hdur relseason relreal=0 fixfrom=@_bm".split()
tag=lambda fl: hashlib.sha1(" ".join(fl).encode()).hexdigest()[:8]
def run(w,name,fl):
    f=f"{O}detail_x_{w}_{w}_m_{name}.npz"
    if os.path.exists(f): return True
    with open(f"{O}logs/{w}_m_{name}.log","w") as h: r=subprocess.run([PYX,"-u","experiments_blind.py","../out/forces/blind",f"{w}_m_{name}",f"win={w}",*[x.replace("@",w) for x in fl]],cwd=R+"scripts",stdout=h,stderr=subprocess.STDOUT)
    return r.returncode==0 and os.path.exists(f)
def es(c,y):
    a=np.hypot(*(c-y[:,None]).transpose(2,0,1)).mean(1); s=np.zeros(len(c)); g=np.random.default_rng(1)
    for _ in range(20): p=g.permutation(c.shape[1]); q=np.roll(p,1); s+=np.hypot(*(c[:,p]-c[:,q]).transpose(2,0,1)).mean(1)
    return a-s/40
def ev(w,name):                          # energy per start: {(h, moving): values}
    o={}
    for h,x in ((30,"_h30"),(90,"")):
        z=np.load(f"{O}detail_x_{w}_{w}_m_{name}{x}.npz",allow_pickle=True); e=es(z["cl"].astype(float),z["xe"].astype(float)); j=[next((ROW[s,int(d)-30-q] for q in (0,1,2) if (s,int(d)-30-q) in ROW),-1) for s,d in zip(z["seg"],z["day0"])]; j=np.array(j); m=np.hypot(*(z["x0"]-XY[j]).T)
        for mv in (True,False): o[h,mv]=e[(j>=0)&((m>=15)==mv)]
    return o
def both(f): 
    with ThreadPoolExecutor(2) as p: return list(p.map(f,"IJ"))
def package(w,fl,fit,t):                 # start states and stop multipliers, all measured on 2000-2009 training starts, then start states for the scored years
    q=[x for x in fl if x not in ("stops","pastmove")]+["stops","pastmove",f"reuse={w}_m_{fit}"]; T="testyr=2000-2009"
    for v in "01":
        if not run(w,f"{t}p0t{v}",q+[T,"days=30","np=100","step=30",f"p0set={v}"]): return None
    for g in ("1","0.5","0.2"):
        if not run(w,f"{t}cal{g}",q+[T,"days=90","hz=60","np=100","step=30",f"p0cal={t}p0t",f"pgm={g},{g}"]): return None
    r=subprocess.run(["uv","run","--no-project","--python","3.13","--with","pandas","--with","pyarrow","--with","scipy","--with","numpy","--with","pyproj","python","-W","ignore","cal.py",O,w,t],cwd=R+"scripts/blind",capture_output=True,text=True)
    if r.returncode: print(r.stderr[-800:]); return None
    pg=r.stdout.split()[-1]; print("  calibrated",w,pg,r.stderr.strip().replace("\n"," | "),flush=True)
    for v in "01":
        if not run(w,f"{t}p0x{v}",q+["days=30","np=100","step=30",f"pgm={pg}",f"p0set={v}"]): return None
    return [f"pgm={pg}",f"p0cal={t}p0x"]
SCORE=["days=90","hz=30","np=100","step=30"]
def test(fl,fit,extra):                  # run both folds; returns name or None
    n=tag(fl); 
    def one(w):
        a=[*fl,*extra.get(w,[]),*SCORE]+([f"reuse={w}_m_{fit}"] if fit else []); a=[x for x in a if x!="jax"] if "drag" in a else a
        return run(w,n,a)
    ok=both(one); return n if all(ok) else None
def compare(a,b):                        # % change new b against old a
    A,B=[[ev(w,n) for w in "IJ"] for n in (a,b)]; pc=lambda x,y:100*(y.mean()/x.mean()-1); r={}
    for k in ("mv","st"): 
        m=k=="mv"; r[k]=[pc(np.concatenate([q[h,m] for q in A]),np.concatenate([q[h,m] for q in B])) for h in (30,90)]
    km=lambda m: float(np.mean([np.concatenate([q[h,m] for q in B]).mean()-np.concatenate([q[h,m] for q in A]).mean() for h in (30,90)])); r["km"]=[km(True),km(False)]; r["fold"]=[np.mean([pc(A[i][h,True],B[i][h,True]) for h in (30,90)]) for i in (0,1)]; r["gain"]=float(np.mean(r["mv"])); r["ok"]=bool(r["gain"]<=-.3 and max(r["fold"])<=.5 and r["km"][1]<=-r["km"][0]); return r
fl,ex=list(BASE),{}; cur=test(fl,None,ex)
if not cur: print("FAIL base"); sys.exit(1)
fit=cur; q=[ev(w,cur) for w in "IJ"]; print("start model",cur,{f"{h}d {'moving' if m else 'stuck'}":[(len(v[h,m]),round(float(v[h,m].mean()),1)) for v in q] for h in (30,90) for m in (True,False)},flush=True)
if "base" in sys.argv: sys.exit()
#            name, [variants], needs, refit?
MENU=[("isobath",[["isobath"]],None,1),("isobath seasons",[["sisobath"]],"isobath",1),("shallow friction",[["shalfric"]],None,1),("speed classes",[["mobcls"]],None,1),("sea-ice drift",[["iced"]],None,1),("quadratic drag",[["drag"]],None,1),("clean days",[["cleanfree"]],None,1),("drifter current in map",[["fixfrom=@_hm"]],None,1),("map strength by depth",[["deepseas=shalone"],["deepseas=shal"],["deepseas=deep"]],None,1),("East seasons",[["eastseas=east"]],"sisobath",1),("stop rules",[["stops","pastmove"]],None,2),("slow month",[["relslow=0.5"]],None,0),("offshore pushes",[["kick=2"]],None,0),("weak pushes across slope",[["aniso=0.64,1.16,0.64,1.16"]],None,0)]
LOG=[]
for nm,vs,need,refit in MENU:
    if need and need not in fl: print(f"{nm}: skipped, needs {need}",flush=True); LOG.append(dict(step=nm,result="skipped")); continue
    best=None
    for v in vs:
        new=[x for x in fl if not (v[0].startswith("fixfrom") and x.startswith("fixfrom"))]+v; e2=ex
        if refit==2:
            t=tag(new); r=both(lambda w: package(w,fl,fit,t)); 
            if any(x is None for x in r): print(f"{nm} {v}: could not run",flush=True); LOG.append(dict(step=nm,v=v,result="could not run")); continue
            e2=dict(zip("IJ",r))
        n=test(new,None if refit==1 else fit,e2)
        if not n: print(f"{nm} {v}: could not run",flush=True); LOG.append(dict(step=nm,v=v,result="could not run")); continue
        c=compare(cur,n); print(f"{nm} {v}: moving 30 d {c['mv'][0]:+.2f}% 90 d {c['mv'][1]:+.2f}% | folds I {c['fold'][0]:+.2f} J {c['fold'][1]:+.2f} | stuck {c['st'][0]:+.2f} {c['st'][1]:+.2f}, km {c['km'][0]:+.2f} / {c['km'][1]:+.2f} -> {'passes' if c['ok'] else 'no'}",flush=True); LOG.append(dict(step=nm,v=v,**c))
        if c["ok"] and (best is None or c["gain"]<best[0]): best=(c["gain"],n,new,e2,v)
    if best: _,cur,fl,ex,v=best; fit=cur if refit==1 else fit; print(f"  KEPT {nm} {v}",flush=True); LOG.append(dict(step=nm,kept=v))
json.dump(dict(flags=fl,extra=ex,name=cur,fit=fit,log=LOG),open(O+"chosen.json","w"),indent=1); print("CHOSEN"," ".join(fl)); print("CHOOSEDONE")
