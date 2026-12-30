"""Figure: iceberg speed along the continental slope against the GLORYS current, by longitude, training years 1992-2009. usage: fig_slope.py OUT.png"""
from fields_basis import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f=current_field(2009); X,M,t,d=data(1992,2009,"out/forces/blind/fixes.parquet"); d=d.sort_values(["seg","day"])
s=(d.seg.values[5:]==d.seg.values[:-5])&(d.day.values[5:]-d.day.values[:-5]==5); a,b=d.iloc[:-5][s],d.iloc[5:][s]; P=(a[["x","y"]].values+b[["x","y"]].values)/2; V=(b[["x","y"]].values-a[["x","y"]].values)/5
c=np.asarray(jax.vmap(f)(jnp.asarray(P),jnp.asarray(a.day.values.astype(float)))); z=np.load(R+"raw/bathy/depth_3031_10km.npz"); i=((P+5000)/10).astype(int).clip(0,1000); h,gx,gy=[z[k][i[:,1],i[:,0]] for k in ("hs","gx","gy")]
g=np.c_[gx,gy]; e=g/np.hypot(*g.T)[:,None].clip(1e-9); w=-np.c_[e[:,1],-e[:,0]]; k=(h>400)&(h<2500)&(np.hypot(*P.T)<3300)      # w: along the contours, positive westward round the coast
D=pd.DataFrame(dict(lon=np.degrees(np.arctan2(P[:,0],P[:,1])),fam=a.family.values,berg=(V*w).sum(1),cur=(c*w).sum(1)))[k]; D["bin"]=np.floor(D.lon/30)*30+15; rng=np.random.default_rng(0); r=[]
for l,q in D.groupby("bin"):
    if q.fam.nunique()<5: print("left out, fewer than 5 families:",l,len(q)); continue
    n=q.groupby("fam").agg(n=("berg","size"),b=("berg","sum")); W=rng.multinomial(len(n),np.ones(len(n))/len(n),2000); m=(W@n.b.values)/(W@n.n.values); r.append((l,q.berg.mean(),*np.percentile(m,[2.5,97.5]),q.cur.mean(),q.fam.nunique()))
r=pd.DataFrame(r,columns=["lon","berg","lo","hi","cur","fam"]); print(r.round(2).to_string(),"corr",round(np.corrcoef(r.berg,r.cur)[0,1],2))
BL,AQ,INK,MU="#2a78d6","#1baf7a","#0b0b0b","#52514e"; plt.rcParams.update({"font.family":"Segoe UI","font.size":11}); fig,ax=plt.subplots(figsize=(8.6,4.6),facecolor="#fcfcfb"); ax.set_facecolor("#fcfcfb")
ax.fill_between(r.lon,r.lo,r.hi,color=BL,alpha=.15,lw=0); ax.plot(r.lon,r.berg,"-o",color=BL,lw=2,ms=7,label="Icebergs (band: 95% range over families)"); ax.plot(r.lon,r.cur,"-s",color=AQ,lw=2,ms=7,label="Ocean current, 0-250 m")
ax.axhline(0,color=MU,lw=.8); ax.set_xticks(range(-180,181,60),["180°","120°W","60°W","0°","60°E","120°E","180°"]); ax.set_ylabel("Speed along the slope, westward (km/day)",color=MU); ax.grid(axis="y",color="#e4e3df",lw=.8); ax.tick_params(colors=MU,length=0); [v.set_visible(False) for v in ax.spines.values()]
ax.set_title("Icebergs are fastest where the current is fastest",loc="left",color=INK,fontsize=14,fontweight="bold"); ax.legend(frameon=False,loc="upper left",labelcolor=MU); fig.tight_layout(); fig.savefig(sys.argv[1],dpi=160)
