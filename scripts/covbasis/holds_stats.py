import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/scripts/covbasis")
from fields_basis import *
d=data(1992,2014,"out/forces/blind/fixes.parquet")[3].sort_values(["seg","day"]).reset_index(drop=True); print(list(d.columns),len(d))
g=d.groupby("seg"); dd=g.day.diff(); st=np.hypot(g.x.diff(),g.y.diff()); d["st"]=st; ok=dd==1; d["src"]=d.seg.str.split("/").str[-1]; d["yr"]=(pd.Timestamp("1976-01-01")+pd.to_timedelta(d.day,"D")).dt.year if d.day.max()>12000 else (pd.Timestamp("1976-01-01")+pd.to_timedelta(d.day,"D")).dt.year
z=(st==0); print("daily steps",int(ok.sum()),"exactly zero",round(100*z[ok].mean(),1),"%  below 0.01 km",round(100*(st[ok]<.01).mean(),1),"%")
f30=np.hypot(g.x.shift(-15)-g.x.shift(15),g.y.shift(-15)-g.y.shift(15)); mv=(g.day.shift(-15)-g.day.shift(15)==30)&(f30>=60); print("bergs moving 60 km or more over the 30 days around:",int((ok&mv).sum()),"steps, exactly zero",round(100*z[ok&mv].mean(),1),"%")
print(pd.DataFrame(dict(n=ok.groupby(d.src).sum(),zero=z[ok].groupby(d.src[ok]).mean().round(3),n_mv=(ok&mv).groupby(d.src).sum(),zero_mv=z[ok&mv].groupby(d.src[ok&mv]).mean().round(3),med_nonzero=st[ok&mv&~z].groupby(d.src[ok&mv&~z]).median().round(2))).to_string())
print(pd.DataFrame(dict(n_mv=(ok&mv).groupby(d.yr).sum(),zero_mv=z[ok&mv].groupby(d.yr[ok&mv]).mean().round(3))).T.to_string())
run=(~(z&ok)).cumsum(); L=z[ok&mv].groupby([run[ok&mv]]).sum(); L=L[L>0]; print("length of holds, moving bergs (days repeated): ",L.value_counts(normalize=True).sort_index().head(10).round(3).to_dict())
nz=ok&mv&~z; after=z.shift(1,fill_value=False)&nz; print("median step after a hold",st[after].median().round(2),"after a moving day",st[nz&~z.shift(1,fill_value=False)].median().round(2))
s=st[nz].round(2); print("most common nonzero step lengths",s.value_counts().head(12).to_dict())
for q in ("B09a/ers","A22a/qscat","B15d/qscat"): k=d.seg==q; e=d[k&(d.day>={"B09a/ers":7940,"A22a/qscat":10640,"B15d/qscat":10700}[q])].head(24); print(q,[(int(a),round(b,1),round(c,1)) for a,b,c in zip(e.day,e.x,e.y)])
d.to_pickle("C:/Users/miche/AppData/Local/Temp/claude/s/066424380641/scratchpad/holds.pkl")
