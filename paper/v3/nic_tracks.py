"""Positions that are in the BYU/NIC database but not in our track set: icebergs or periods seen only by the US National Ice Center or left out. -> out/nic_extra.parquet"""
import glob,os,re,numpy as np,pandas as pd
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; T=Transformer.from_crs(4326,3031,always_xy=True); D0=pd.Timestamp("1976-01-01"); t=pd.read_parquet(R+"paper/v2/out/tracks.parquet"); H={b:np.sort(g.day.values) for b,g in t.groupby("berg")}; o=[]
for f in sorted(glob.glob(R+"raw/byu_consolidated/updated7_consol/*.csv")):
    m=re.match(r"^([a-d])(\d+)([a-z]*)\.csv$",os.path.basename(f).lower())
    if not m: continue
    b=f"{m[1]}{int(m[2]):02d}{m[3]}"; d=pd.read_csv(f); d.columns=[c.strip().lower() for c in d.columns]; day=(pd.to_datetime(d.date.astype(str),format="%Y%j",errors="coerce")-D0).dt.days
    for s in [c[:-2] for c in d.columns if c.endswith("_1") and not c.startswith("size") and c[:-2]+"_2" in d]:
        la,lo=pd.to_numeric(d[s+"_1"],errors="coerce"),pd.to_numeric(d[s+"_2"],errors="coerce"); k=la.between(-85,-40)&lo.between(-180,360)&day.notna()&~((la==0)&(lo==0)); q=pd.DataFrame(dict(b=b,day=day[k],lat=la[k],lon=(lo[k]+180)%360-180,src=s)); q=q[(q.lat.diff().abs()>1e-9)|(q.lon.diff().abs()>1e-9)|(q.day.diff()>6)|(q.index==q.index.min())]; o.append(q)
o=pd.concat(o).sort_values(["b","day"]); o["p"]=(o.src!="nic").astype(int); o=o.sort_values(["b","day","p"],ascending=[True,True,False]).drop_duplicates(["b","day"]); new=np.array([b not in H or np.abs(H[b]-d).min()>20 for b,d in zip(o.b,o.day)]); o=o[new].copy(); o["x"],o["y"]=np.array(T.transform(o.lon.values,o.lat.values))/1e3; keep=[]
for b,g in o.groupby("b"):      # drop single positions that jump out and back faster than 60 km a day
    p=g[["x","y"]].values; u=g.day.values.astype(float); v=np.hypot(*np.diff(p,axis=0).T)/np.maximum(np.diff(u),1) if len(g)>1 else np.array([]); bad=np.zeros(len(g),bool); bad[1:-1]=(v[:-1]>60)&(v[1:]>60) if len(g)>2 else bad[1:-1]; keep.append(g[~bad])
o=pd.concat(keep); o[["b","day","x","y","lat","lon","src"]].to_parquet(R+"paper/v3/out/nic_extra.parquet"); w=o[o.lon.between(-60,0)&(o.lat<-62)]; print("extra positions",len(o),"icebergs",o.b.nunique(),"of them in the Weddell Sea",w.b.nunique()); q=w.groupby("b").agg(n=("day","size"),a=("day","min"),z=("day","max"),l0=("lon","first"),l1=("lon","last")); q["a"],q["z"]=[(D0+pd.to_timedelta(q[c],"D")).dt.strftime("%b %Y") for c in "az"]; print(q[q.n>=10].round(0).to_string())
