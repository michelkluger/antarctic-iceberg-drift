import numpy as np,pandas as pd,cv2,importlib.util,sys
sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3"); R="C:/Users/miche/iceberg-drift/"; rg=np.random.default_rng(2); s=pd.read_parquet(R+"raw/s1/giants_new/spin.parquet")
def boot(q,f): I=[np.flatnonzero(q.family.values==k) for k in q.family.unique()]; v=[f(q.iloc[np.concatenate([I[a] for a in rg.integers(0,len(I),len(I))])]) for _ in range(2000)]; return f"{f(q):.2f} [{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}] n {len(q)} families {len(I)}"
sp=np.hypot(s.bx,s.by); m=lambda q:q.rate.mean(); print("CHECK still giants (<0.3 km/day): mean turn",boot(s[sp<.3],m),"median size",abs(s.rate[sp<.3]).median()); print("moving >1",boot(s[sp>1],m)); f=s.groupby("family").rate.mean(); print("families turning anticlockwise on average",(f>0).sum(),"of",len(f),"| 2015-20",boot(s[s.yr<=2020],m),"| 2021-25",boot(s[s.yr>2020],m))
lon=np.degrees(np.arctan2(s.px,s.py)); 
for n,k in (("Weddell 65W-0",(lon>-65)&(lon<=0)),("East 0-160E",(lon>0)&(lon<160)),("Ross, Amundsen, Bellingshausen",(lon>=160)|(lon<=-65))): print("  ",n,boot(s[k],m))

t=s[(abs(s.an)>=12)].sort_values("sc",ascending=False).head(4); im=[]
for r in t.itertuples():
    q=np.load(R+f"raw/s1/{r.dir}/chips/{r.n}.npz"); L=[]
    for k,c in (("a","c0"),("b","c1")):
        d=cv2.copyMakeBorder(q[k].astype(np.float32),150,150,150,150,cv2.BORDER_CONSTANT); x,y=int(q[c][0])+150,int(q[c][1])+150; h=int(r.ln/.4*.7+8); L.append(cv2.resize((np.clip((d[y-h:y+h,x-h:x+h]+2)/4.5,0,1)*255).astype(np.uint8),(260,260)))
    p=np.concatenate(L,1); cv2.putText(p,f"{r.seg[:5]} {r.an:+.0f} deg in {r.dt:.1f} d",(4,16),0,.5,255,1); im.append(p)
cv2.imwrite("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/spin.png",np.concatenate([np.concatenate(im[:2],1),np.concatenate(im[2:],1)]))
ch=[]
for d in ("giants","giants_new"): z=pd.read_parquet(R+f"raw/s1/{d}/pace.parquet"); z["dir"]=d; ch.append(z)
z=pd.concat(ch,ignore_index=True); D0=pd.Timestamp("1976-01-01"); z["date"]=D0+pd.to_timedelta(z.t0,"D"); g=z.groupby(z.seg.str.split("/").str[0]).agg(n=("t0","size"),a=("date","min"),b=("date","max")); g=g[(g.n>=8)&((g.b-g.a).dt.days>700)].sort_values("n",ascending=False); print(g.head(12).to_string())
for b in g.index[:9]: h=z[z.seg.str.startswith(b+"/")].sort_values("t0"); print(b,[(f"{q.date:%y-%m}",round(q.area),round(q.ln)) for q in h.itertuples()][::max(1,len(h)//10)])
