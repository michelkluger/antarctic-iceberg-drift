"""Which stuck-berg releases (and stayers, as controls) have a Sentinel-1 radar image before and after? Writes out/forces/stopgo/radar_cases.json."""
import json, time, urllib.request
src=open("C:/Users/miche/iceberg-drift/scripts/stopgo/summer.py",encoding="utf-8").read(); exec(src[:src.index('print("long-stuck starts"')])   # same definitions of stuck, long-stuck and leaving
from concurrent.futures import ThreadPoolExecutor
INV=Transformer.from_crs(3031,4326,always_xy=True); D0=pd.Timestamp("1976-01-01"); day=lambda t:(t-D0).days; S1=day(pd.Timestamp("2014-10-15")); sgx=d.seg.astype(str).values; nmx=d.name.astype(str).values
ends={s:g.index.values for s,g in d.groupby(sgx)}; print("last fix",D0+pd.Timedelta(days=int(dy.max())))
def events(mask,gap=60):
    last={}; out=[]
    for i in np.flatnonzero(mask&(dy>=S1)):
        if dy[i]-last.get(nmx[i],-999)>gap: out.append(i)
        last[nmx[i]]=dy[i]
    return out
def case(i,leave):
    j=ends[sgx[i]]; j=j[(j>=i)&(dy[j]<=dy[i]+75)]; r=np.hypot(*(X[j]-X[i]).T)
    if leave:
        far=j[r>25]; f0=far[0]; near=j[(r<=5)&(j<f0)]; t0=dy[near[-1]] if len(near) else dy[i]; aft=[(int(dy[q]),X[q].round(1).tolist()) for q in j if dy[q]>=dy[f0] and dy[q]<=dy[f0]+30 and np.hypot(*(X[q]-X[i]))>25]
    else: t0=dy[i]; aft=[(int(dy[q]),X[q].round(1).tolist()) for q in j if dy[i]+15<=dy[q]<=dy[i]+45]
    return dict(name=nmx[i],leave=leave,rest=X[i].round(1).tolist(),t0=int(t0),after=aft,since=int(since[i]),month=int(mon[i]),year=int(year[i]),fam=fa[i])
def stac(xy,a,b):
    lo,la=INV.transform(xy[0]*1000,xy[1]*1000); q=dict(collections=["sentinel-1-grd"],intersects=dict(type="Point",coordinates=[lo,la]),datetime=f"{(D0+pd.Timedelta(days=a)).date()}T00:00:00Z/{(D0+pd.Timedelta(days=b)).date()}T23:59:59Z",limit=100)
    for k in range(7):
        try:
            r=urllib.request.Request("https://planetarycomputer.microsoft.com/api/stac/v1/search",json.dumps(q).encode(),{"Content-Type":"application/json"}); F=json.load(urllib.request.urlopen(r,timeout=60))["features"]; return sorted((day(pd.Timestamp(f["properties"]["datetime"]).tz_localize(None)),f["id"],[a_ for a_ in f["assets"] if a_ in("hh","vv")][:1]) for f in F)
        except Exception as e: err=e; time.sleep(3*2**k)
    print("fail",err); return []
def fill(c):
    if not c["after"]: return c
    b=stac(c["rest"],c["t0"]-25,c["t0"]); c["before_img"]=b[::-1][:5]; ad=dict(c["after"]); a0,a1=min(ad),max(ad)
    A=[q for q in stac(c["rest"],a0,a1) if q[0] in ad]; c["old_after"]=A[:5]                    # old place, once BYU says it has gone
    return c
lv=[case(i,True) for i in events(go)]; inn=L_&(n1<5)&(d60<5); sv=events(inn,gap=180); r=np.random.default_rng(0); sv=[case(i,False) for i in r.permutation(sv)[:max(40,len(lv))]]
s_=ok&(past<15)&(since<90)&(n1>25); lvs=[case(i,True) for i in events(s_)]; r.shuffle(lvs); print("long-stuck leavers since Oct 2014",len(lv),"| short-stuck leavers",len(lvs),"| stayers",len(sv))
for c in lvs: c["short"]=True
with ThreadPoolExecutor(2) as ex: allc=list(ex.map(fill,lv+sv))
for lab,k in (("long-stuck leavers",[c for c in allc if c["leave"] and not c.get("short")]),("short-stuck leavers (sample)",[c for c in allc if c.get("short")]),("stayers",[c for c in allc if not c["leave"]])):
    f=lambda q:sum(bool(c.get(q)) for c in k); full=[c for c in k if c.get("before_img") and c.get("old_after")]; print(lab,len(k),"before",f("before_img"),"old place after",f("old_after"),"| before+old after",len(full),"bergs",len({c["fam"] for c in full}),"Oct-Mar",sum(c["month"] in(10,11,12,1,2,3) for c in full))
json.dump(allc,open(R+"out/forces/stopgo/radar_cases.json","w"))
