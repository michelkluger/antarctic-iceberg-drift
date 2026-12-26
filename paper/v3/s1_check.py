"""The three tests of the Sentinel-1 pilot (rule in PREREG)."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from s1_common import *
import json
L=pd.read_parquet(IMG+"links.parquet"); L["dt"]=(L.t1-L.t0).dt.total_seconds()/86400; L["dx"]=(L.px1-L.px0)*PX; L["dy"]=-(L.py1-L.py0)*PX; L["km"]=np.hypot(L.dx,L.dy); L["v"]=L.km/L.dt
g=L.groupby("id"); S=pd.DataFrame(dict(links=g.size(),days=(g.t1.max()-g.t0.min()).dt.total_seconds()/86400,area=g.area.first(),path=g.km.sum(),net=np.hypot((g.px1.last()-g.px0.first())*PX,(g.py1.last()-g.py0.first())*PX)))
print("tracks",len(S),"links",len(L)); print(S.describe(percentiles=[.1,.5,.9]).round(1).to_string()); S["moves"]=S.net>1; print("moving more than 1 km net:",int(S.moves.sum()),"| links per class",L.id.map(S.moves).value_counts().to_dict()); print("speed km/day, moving:",L[L.id.map(S.moves)].v.quantile([.1,.5,.9,1]).round(1).tolist(),"dt",L.dt.quantile([.1,.5,.9]).round(1).tolist()); print("moving tracks lasting 10+ days",int((S.moves&(S.days>=10)).sum()),"30+",int((S.moves&(S.days>=30)).sum()))
M=L[L.id.map(S.moves)].copy()
for lab,Q in (("moving",M),("all",L)):
    for rad in (10,30,100):
        r=[]
        for _,h in Q.groupby(["im0","im1"]):
            p=h[["px0","py0"]].values*PX; v=h[["dx","dy"]].values/h.dt.values[:,None]; d=np.hypot(*(p[:,None]-p[None]).transpose(2,0,1)); i,j=np.where(np.triu((d<rad)&(d>1),1)); r+=[np.r_[v[a],v[b]] for a,b in zip(i,j)]
        r=np.array(r); u,w=r[:,:2],r[:,2:]; print(f"TEST 2 {lab:6s} within {rad:3d} km: pairs {len(r):5d} correlation {np.corrcoef(np.r_[u.ravel(),w.ravel()],np.r_[w.ravel(),u.ravel()])[0,1]:.2f} median difference {np.median(np.hypot(*(u-w).T)):.2f} km/day, speed {np.median(np.hypot(*u.T)):.2f}")
# TEST 1: A68b
q=pd.read_parquet(R+"out/forces/fixes.parquet",columns=["seg","day","x","y"]); q=q[q.seg.astype(str)=="A68b/ascat"].sort_values("day"); D0=pd.Timestamp("1976-01-01"); F=files(); T_=np.array([(when(f)-D0).total_seconds()/86400 for f in F]); k=[i for i in range(len(F)) if q.day.min()<=T_[i]<=q.day.max()]
def raw(f): a=np.load(f).astype(np.float32); return cv2.resize(np.where(a>0,np.log2(np.maximum(a,1)),0).astype(np.float32),(N//2,N//2),interpolation=cv2.INTER_AREA)
px2=2*PX; P=lambda x,y:((x-X0)/px2,(Y1-y)/px2); st=None; H=65; rows=[]
for i in k:
    d=raw(F[i]); ex,ey=np.interp(T_[i],q.day,q.x),np.interp(T_[i],q.day,q.y)
    if st is None:
        cx,cy=map(int,P(ex,ey)); w=d[cy-150:cy+150,cx-150:cx+150]
        if (w==0).any(): continue
        z=cv2.GaussianBlur(w,(0,0),3); cand=(z>np.median(z)+.8).astype(np.uint8); n,_,s,c=cv2.connectedComponentsWithStats(cand); o=[(s[j,4]*px2**2,c[j]) for j in range(1,n) if 60<s[j,4]*px2**2<400]; print("A68b candidates near our position (km2, km away):",[(round(a),round(float(np.hypot(b[0]-150,b[1]-150)*px2),1)) for a,b in o]); cv2.imwrite("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/a68b.png",np.clip((w-np.percentile(w,2))/(np.percentile(w,99.5)-np.percentile(w,2)),0,1)*255)
        if not o: st=0; break
        b=min(o,key=lambda a:np.hypot(a[1][0]-150,a[1][1]-150))[1]; x,y=int(cx-150+b[0]),int(cy-150+b[1]); st=(d[y-H:y+H+1,x-H:x+H+1].copy(),x,y,T_[i]); rows.append((T_[i],x,y,1.,ex,ey)); continue
    t,x,y,t0=st; r=int(60*(T_[i]-t0)+15); 
    if min(x,y)-H-r<0 or max(x,y)+H+r>=N//2: continue
    w=d[y-H-r:y+H+r+1,x-H-r:x+H+r+1]
    if (w==0).mean()>.05: continue
    c=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED); _,v,_,p=cv2.minMaxLoc(c)
    if v<.5: continue
    x,y=x-r+p[0],y-r+p[1]; st=(d[y-H:y+H+1,x-H:x+H+1].copy(),x,y,T_[i]); rows.append((T_[i],x,y,v,ex,ey))
if rows: a=np.array(rows); e=np.hypot(X0+a[:,1]*px2-a[:,4],Y1-a[:,2]*px2-a[:,5]); print("TEST 1 A68b: images",len(a),"days",round(a[-1,0]-a[0,0]),"distance to ASCAT median",e.mean().round(1) if len(e)<2 else np.median(e).round(1),"max",e.max().round(1),"radar moved",round(float(np.hypot(*(a[-1,1:3]-a[0,1:3]))*px2),1),"ascat moved",round(float(np.hypot(*(a[-1,4:6]-a[0,4:6]))),1))
# TEST 3: sheets, 40 links and 12 decoys (second picture centred on another tracked iceberg of about the same size)
rg=np.random.default_rng(26); s=M.sample(40,random_state=26).assign(true=1); c=M.sample(12,random_state=27).assign(true=0)
for i,r in c.iterrows():
    o=M[(M.im1!=-1)&(M.id!=r.id)&(np.abs(np.log(M.area/r.area))<.4)]; o=o.sample(1,random_state=int(i)); c.loc[i,["px1","py1","im1"]]=o[["px1","py1","im1"]].values[0]
A=pd.concat([s,c]).sample(frac=1,random_state=5).reset_index(drop=True); cache={}
def chip(k,x,y,h=60):
    if k not in cache:
        if len(cache)>6: cache.pop(next(iter(cache)))
        cache[k]=np.pad(load(F[int(k)])[0],h+2)
    x,y=int(x)+h+2,int(y)+h+2; w=cache[k][y-h:y+h+1,x-h:x+h+1]; return cv2.resize((np.clip((w+1.2)/4.2,0,1)*255).astype(np.uint8),(230,230),interpolation=cv2.INTER_CUBIC)
ch=[None]*len(A)
for i in A.sort_values(["im0"]).index: ch[i]=[chip(A.im0[i],A.px0[i],A.py0[i]),None]
for i in A.sort_values(["im1"]).index: ch[i][1]=chip(A.im1[i],A.px1[i],A.py1[i])
for z in (0,1):
    im=np.full((7*255,4*480,3),40,np.uint8)
    for n in range(26):
        i=z*26+n; r_,c_=divmod(n,4); y,x=r_*255,c_*480; cv2.putText(im,f"#{i}",(x+3,y+17),0,.55,(255,255,255),1)
        for u in (0,1): im[y+22:y+252,x+u*234:x+u*234+230]=ch[i][u][...,None]
    cv2.imwrite(f"C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/links{z}.png",im)
A[["id","true"]].to_json("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/links_key.json")
