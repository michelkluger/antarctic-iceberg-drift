"""Every BYU position with its measured/filled-in flag, all sensors, for track_errors.py."""
import pandas as pd,numpy as np,glob,os,re
R="C:/Users/miche/iceberg-drift/raw/byu_consolidated/updated7_consol/"; rows=[]; bad=[]; cols={}
for f in sorted(glob.glob(R+"*.csv")):
    q=pd.read_csv(f); q.columns=[c.strip() for c in q.columns]; cols[tuple(re.sub(r"_\d","",c) for c in q.columns)]=cols.get(tuple(re.sub(r"_\d","",c) for c in q.columns),0)+1
    dc=[c for c in q.columns if c.lower()=="date"][0]; nm=os.path.basename(f)[:-4].upper()
    for s in sorted({re.sub(r"_\d$","",c) for c in q.columns if re.search(r"_\d$",c)}):
        k=[f"{s}_{j}" for j in (1,2,3)]
        if not all(c in q for c in k): bad.append((nm,s,[c for c in q if c.startswith(s)])); continue
        w=q[[dc]+k].copy(); w.columns=["date","lat","lon","flag"]; w["name"]=nm; w["sensor"]=s; rows.append(w)
a=pd.concat(rows); 
for c in ("lat","lon","flag"): a[c]=pd.to_numeric(a[c],errors="coerce")
a=a.dropna(subset=["lat","lon"]); a=a[~((a.lat==0)&(a.lon==0))]; print(len(a)); print(pd.crosstab(a.sensor,a.flag.fillna(-9)).to_string())
s=a.date.astype(int).astype(str); s=s.where(s.str.len()==7,"19"+s)      # 132 rows have two-digit years
a["day"]=(pd.to_datetime(s,format="%Y%j")-pd.Timestamp("1976-01-01")).dt.days; a.to_pickle("C:/Users/miche/iceberg-drift/out/forces/raw_sources.pkl")
