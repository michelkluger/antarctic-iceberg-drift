"""Force map chart: every model version scored on the same 30-day starts, 2010-13 and 2014-17 (key prog of docs/forces/misses.json)."""
import glob, os, re, sys, json, time, numpy as np, pandas as pd
O="C:/Users/miche/iceberg-drift/out/forces/"
def gm(c,it=40):
    m=c.mean(1)
    for _ in range(it): q=1/np.maximum(np.hypot(*(c-m[:,None]).transpose(2,0,1)),1e-6); m=(c*q[...,None]).sum(1)/q.sum(1)[:,None]
    return m
key=lambda z: pd.MultiIndex.from_arrays([z["seg"].astype(str),z["day0"].astype(int)]); ref={}
for w in "AB": z=dict(np.load(f"{O}stopgo/detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True)); k=~z["gpast"].astype(bool); ref[w]=(key(z)[k],z["xe"][k],z["x0"][k])
def err(f):
    e=[]
    for w in "AB":
        z=np.load(f(w),allow_pickle=True); j=key(z).get_indexer(ref[w][0]); assert (j>=0).all() and np.abs(z["xe"][j]-ref[w][1]).max()<1; e.append(np.hypot(*(ref[w][1]-gm(z["cl"][j].astype(float))).T))
    return round(float(np.median(np.concatenate(e))),1)
rows=[]; skip=re.compile(r"_tp|_lead7|_ncep_past$|_era5_past$|_s0_|_s1_|_s2_|_x64|_shuf|_mc_|_ho_")   # real future wind, repeats of the same settings, seeds
for p in glob.glob(O+"detail_x_A_A_*_past*.npz"):
    r=os.path.basename(p)[len("detail_x_A_A_"):-4]
    if r in ("full_ncep_past","full_era5_past") or r.endswith("_gm") or skip.search(p) or re.search(r"_d\d+",r): continue
    try: rows.append((os.path.getmtime(p),r,err(lambda w: f"{O}detail_x_{w}_{w}_{r}.npz")))
    except (AssertionError,FileNotFoundError,KeyError) as ex: print("skip",r,type(ex).__name__)
rows.sort(); rows=[(r,e,time.strftime("%d %b",time.localtime(t))) for t,r,e in rows]+[(r,err(lambda w: f"{O}stopgo/detail_x_{w}_{w}_m_{r}.npz"),"22 Dec") for r in ("sg","c1","hy","hyg","hyk","hykg")]
b=1e9
for r,e,d in rows: print(d,r,e,"RECORD" if e<b else ""); b=min(b,e)
s=np.median(np.concatenate([np.hypot(*(y-x).T) for _,y,x in ref.values()])); t=err(lambda w: O+("detail_x_B_mc_treesplushistcloud_past.npz" if w=="B" else "detail_x_A_mc_treesplushist_past.npz"))
m=[]
for w in "AB":
    a=np.load(f"{O}stopgo/detail_x_{w}_{w}_m_hykg.npz",allow_pickle=True); q=np.load(O+("detail_x_B_mc_treesplushistcloud_past.npz" if w=="B" else "detail_x_A_mc_treesplushist_past.npz"),allow_pickle=True); i,j=[key(z).get_indexer(ref[w][0]) for z in (a,q)]; m.append(np.hypot(*(ref[w][1]-gm(np.concatenate([a["cl"][i][:,::2],q["cl"][j][:,::2]],1).astype(float))).T))
print("stay",s,"trees",t,"mix",np.median(np.concatenate(m)),"n",sum(len(v[1]) for v in ref.values()))
json.dump(dict(rows=rows,stay=round(float(s),1),trees=t,mix=round(float(np.median(np.concatenate(m))),1)),open(sys.argv[1],"w"))
