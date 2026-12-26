"""Does the blind model need the seabed push? Full model, push set to 0 (OFF), refitted without it (REFIT). Rule in scripts/stopgo/PREREG.md, 2026-12-24."""
import re
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
from scipy.interpolate import RegularGridInterpolator as RGI
P_=B+"blind_test/detail_x_G_G_m_"; VS={"with":"paths_d90","refit":"pathsref_d90","off":"pathsoff_d90"}; HS=list(range(10,100,10))
ld=lambda v,h: np.load(P_+VS[v]+("" if h==90 else f"_h{h}")+".npz",allow_pickle=True)
key=lambda y: list(zip(y["seg"].astype(str),y["day0"].astype(int))); ref=ld("with",90); K=key(ref); x0,xe=ref["x0"].astype(float),ref["xe"].astype(float)
MED={}; CLO={}
for v in VS:
    for h in HS: y=ld(v,h); q=y["cl"].astype(float); MED[v,h]=dict(zip(key(y),np.median(q,1))); CLO[v,h]=dict(zip(key(y),q))
    assert key(ld(v,90))==K
nm=f.seg.astype(str).str.split("#").str[0].str.lower(); HAVE=set(zip(nm,f.day.astype(int))); TRK={k:g.sort_values("day").drop_duplicates("day") for k,g in f.groupby(nm)}
fam=np.array([re.sub(r"[a-z]+$","",s.split("/")[0].lower()) for s,_ in K]); past=np.array([(s.lower(),d-30) in HAVE for s,d in K]); mv=ref["gpast"].astype(int)==0
dep=RGI((ax_,ax_),G["hs"],bounds_error=False,fill_value=np.nan)(x0[:,::-1])
use=mv&past&(dep>=500)&(dep<=3500); go=np.hypot(*(xe-x0).T); print("starts",use.sum(),"families",len(set(fam[use])),"| depth at start, median",np.nanmedian(dep[use]).round())
def boot(v,fa,n=4000,rng=np.random.default_rng(0)):
    u,i=np.unique(fa,return_inverse=True); s=np.bincount(i,v); c=np.bincount(i); w=rng.integers(0,len(u),(n,len(u))); return np.percentile(s[w].sum(1)/c[w].sum(1),[2.5,97.5])
miss={v:np.array([np.hypot(*(MED[v,90][k]-e_)) for k,e_ in zip(K,xe)]) for v in VS}; prog={v:np.array([(MED[v,90][k]-a)@(e_-a)/max((e_-a)@(e_-a),1e-9) for k,a,e_ in zip(K,x0,xe)]) for v in VS}
far=use&(go>50)
for v in VS: print(f"{v:6s} miss of the median end: median {np.median(miss[v][use]):.0f} mean {miss[v][use].mean():.0f} km | progress along the real move: median {np.median(prog[v][far]):.2f} | distance moved by the median, median {np.median([np.hypot(*(MED[v,90][K[i]]-x0[i])) for i in np.flatnonzero(use)]):.0f} of real {np.median(go[use]):.0f} km")
ok=[]
for v in ("off","refit"): d=(miss["with"]-miss[v])[use]; lo,hi=boot(d,fam[use]); ok.append(hi<0); print(f"with minus {v}: {d.mean():+.1f} km [{lo:+.1f}, {hi:+.1f}], better in {(d<0).mean():.0%} of starts")
print("RULE:","PASS" if all(ok) else "FAIL")
if "fig" in pick:
    seg_="D28/ascat"; X,Y=(-2750,3000),(250,2750); w=TRK[seg_.lower()]; d28=sorted(d for s,d in K if s==seg_); ch=[]
    for d in d28:
        if not ch or d>=ch[-1]+90: ch.append(d)
    print("D28 stretches",len(ch),[f"{dates(d):%b %Y}" for d in ch])
    asp=(Y[1]-Y[0])/(X[1]-X[0]); h_=TWO*.992*asp; H_=h_*2+.95; fig=plt.figure(figsize=(TWO,H_)); xy=w[["x","y"]].values.astype(float); br=np.flatnonzero(np.diff(w.day)>5)+1
    for r,(vs,t) in enumerate(((("with",),"With the seabed push"),(("off","refit"),"Without the seabed push"))):
        a=fig.add_axes([.004,1-(h_+.27+r*(h_+.29))/H_,.992,h_/H_]); base(a,X,Y); panel(a,"ab"[r],t); g_=[np.insert(xy[:,k],br,np.nan) for k in (0,1)]; a.plot(*g_,color="white",lw=5.2,zorder=3); a.plot(*g_,color="#8ab8d8",lw=3.6,zorder=3.2)
        for v in vs:
            for d in ch:
                k=(seg_,d); q=np.array([x0[K.index(k)]]+[MED[v,h][k] for h in HS if k in MED[v,h]]); c_=MOD if v!="off" else INK; a.plot(q[:,0],q[:,1],color=c_,lw=1.9,ls="-" if v!="off" else (0,(3,1.2)),zorder=6); a.plot(*q[0],"o",ms=4.2,mfc="white",mec=c_,mew=1.2,zorder=7); a.annotate("",q[-1],q[-2],arrowprops=dict(arrowstyle="-|>",color=c_,lw=1.6,shrinkA=0,shrinkB=0,mutation_scale=9),zorder=7)
    fig.legend(handles=[Line2D([],[],color="#8ab8d8",lw=3.6,label="real track of D28"),Line2D([],[],color=MOD,lw=1.9,marker="o",mfc="white",ms=4.2,label="median of 300 simulations, 90 days (b: refitted)"),Line2D([],[],color=INK,lw=1.9,ls=(0,(3,1.2)),label="push switched off, not refitted")],loc="lower center",ncol=3,borderaxespad=.1,columnspacing=1.4)
    save(fig,D+"seabed_off")
