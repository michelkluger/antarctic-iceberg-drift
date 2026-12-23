"""Where and when is the model weakest? Moving bergs, all four windows, saved clouds, exploratory. Adds "weak" to the force map's misses.json. usage: weak_map.py MODEL misses.json"""
import sys, json, numpy as np, pandas as pd
from coastal import R,FAM,past
from miss_shape import gm
from missmap import es
V,OUT=sys.argv[1:3]; rng=np.random.default_rng(0)
SEC=["Weddell","East Antarctica","Ross","Amundsen-Bellingshausen","North of 60S"]
def sector(x):                                                                  # 0..4; longitude from polar stereographic km
    lon=np.degrees(np.arctan2(x[:,0],x[:,1])); s=np.select([(lon>=-60)&(lon<0),(lon>=0)&(lon<160),(lon>=160)|(lon<-130)],[0,1,2],3); return np.where(np.hypot(*x.T)>3340,4,s)
assert list(sector(np.array([[-500,1500.],[1500,500],[-100,-1500],[-1500,-300],[0,3500]])))==[0,1,2,3,4]
def med(v,f,fn=np.median,n=1000):                                              # value and family-block 95% interval
    u=np.unique(f); ix=[np.flatnonzero(f==k) for k in u]; b=[fn(v[np.concatenate([ix[i] for i in rng.integers(0,len(u),len(u))])]) for _ in range(n)]; return fn(v),*np.percentile(b,[2.5,97.5])
W={}; C=400
for h,s in ((30,""),(90,"_d90")):
    o=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{V}{s}.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); c=z["cl"][k].astype(float); x,y=z["x0"][k],z["xe"][k]; g=gm(c); d=np.hypot(*(c-g[:,None]).transpose(2,0,1)); e=np.hypot(*(y-g).T)
        o.append([np.full(len(x),w),FAM.reindex(z["seg"][k]).to_numpy(object).astype(str),x,y,g,(pd.Timestamp("1976-01-01")+pd.to_timedelta(z["day0"][k].astype(float),"D")).month.values,np.hypot(*past(z["seg"],z["day0"],z["x0"])[k].T),es(c,y),es(x[:,None]+rng.normal(0,.01,(len(x),20,2)),y),e<=np.percentile(d,90,axis=1)])
    w,f,x,y,g,mo,pm,E,E0,i9=[np.concatenate(q) for q in zip(*o)]; e=np.hypot(*(y-g).T); mv=np.hypot(*(y-x).T); sc=sector(x); q=((mo%12)//3); SN=["Dec-Feb","Mar-May","Jun-Aug","Sep-Nov"]
    ln=lambda k:"n %4d fam %3d | median %s | average %s | real move %4.0f | miss/move %.2f | score vs stays put %+3.0f%% | 90%% area holds %.0f%%"%(k.sum(),len(set(f[k])),"%.0f [%.0f, %.0f]"%med(e[k],f[k]),"%.0f [%.0f, %.0f]"%med(e[k],f[k],np.mean),mv[k].mean(),e[k].mean()/mv[k].mean(),100*(E[k].sum()/E0[k].sum()-1),100*i9[k].mean())
    print(f"\n== {h} days, n {len(e)}"); print("ALL",ln(e>=0))
    for i,a in enumerate(SEC): print(f"{a:24s}",ln(sc==i))
    for i,a in enumerate(SN): print(f"{a:24s}",ln(q==i))
    print("by month:"); 
    for a in range(1,13): print(f"  {a:2d}",ln(mo==a))
    print("sector x season (n, families, median, average, vs stays put):")
    for i,a in enumerate(SEC): print(f"  {a:24s}"," | ".join(f"{SN[j]} {((sc==i)&(q==j)).sum()},{len(set(f[(sc==i)&(q==j)]))}: {np.median(e[(sc==i)&(q==j)]):.0f}, {e[(sc==i)&(q==j)].mean():.0f}, {100*(E[(sc==i)&(q==j)].sum()/E0[(sc==i)&(q==j)].sum()-1):+.0f}%" for j in range(4)))
    G=lambda k:100*(1-E[k].sum()/E0[k].sum())                                   # gain in energy score over "stays put", %
    fg=np.unique(f); fi=np.searchsorted(fg,f); J=rng.integers(0,len(fg),(3000,len(fg)))
    def gb(k): a,b=np.bincount(fi[k],E[k],len(fg)),np.bincount(fi[k],E0[k],len(fg)); return 100*(1-a[J].sum(1)/np.maximum(b[J].sum(1),1e-9))
    pj=J[:1000]; ixf=[np.flatnonzero(fi==i) for i in range(len(fg))]
    def md(k):                                                                  # median here minus median elsewhere, same resampled families
        r=[]
        for j in pj: q_=np.concatenate([ixf[i] for i in j]); r.append(np.median(e[q_][k[q_]])-np.median(e[q_][~k[q_]]) if k[q_].any() else np.nan)
        return np.nanpercentile(r,[2.5,97.5])
    print("here minus everywhere else: median miss, gain over stays put; gain by window")
    for a,k in [(SEC[i],sc==i) for i in range(5)]+[(SN[i],q==i) for i in range(4)]+[("South of 60S only: "+SN[i],None) for i in range(4)]:
        if k is None: i=SN.index(a.split(": ")[1]); s_=sc<4; k1=s_&(q==i); k0=s_&(q!=i); d=gb(k1)-gb(k0); print(f"  {a:34s} gain {G(k1)-G(k0):+.0f} pts [{np.percentile(d,2.5):+.0f}, {np.percentile(d,97.5):+.0f}]"); continue
        d=gb(k)-gb(~k); print(f"  {a:34s} median {np.median(e[k])-np.median(e[~k]):+.0f} km [%+.0f, %+.0f] | gain {G(k)-G(~k):+.0f} pts [{np.percentile(d,2.5):+.0f}, {np.percentile(d,97.5):+.0f}] | "%tuple(md(k))+" ".join(f"{v}: {G(k&(w==v)):.0f} vs {G(~k&(w==v)):.0f}" for v in "ABCF"))
    ce=pd.DataFrame(dict(a=np.floor(x[:,0]/C),b=np.floor(x[:,1]/C),f=f,i=range(len(e)))).groupby(["a","b"]); cells=[[int((a+.5)*C),int((b+.5)*C),len(g_),g_.f.nunique()]+([round(float(np.median(e[g_.i]))),round(float(G(g_.i.values)))] if g_.f.nunique()>=5 else []) for (a,b),g_ in ce]
    cel=lambda k:[int(k.sum()),len(set(f[k])),round(float(np.median(e[k]))),round(float(G(k)))]
    mon=[]
    for a in range(1,13): k=mo==a; v=med(e[k],f[k]); mon.append([round(float(t),1) for t in v]+[round(float(G(k)),1)]+[round(float(t),1) for t in np.percentile(gb(k),[2.5,97.5])])
    W[h]=dict(cells=cells,mon=mon,all=cel(e>=0),sec=[cel(sc==i) for i in range(5)],sea=[cel(q==j) for j in range(4)],grid=[[cel((sc==i)&(q==j)) for j in range(4)] for i in range(5)]); print("cells",len(cells),"shown",sum(len(c_)>4 for c_ in cells)); print("weakest cells, km:",sorted([c_ for c_ in cells if len(c_)>4],key=lambda c_:-c_[4])[:6]); print("weakest cells, gain:",sorted([c_ for c_ in cells if len(c_)>4],key=lambda c_:c_[5])[:8])
M=json.load(open(OUT,encoding="utf-8")); M["weak"]=W; json.dump(M,open(OUT,"w",encoding="utf-8"),separators=(",",":"),ensure_ascii=False)
