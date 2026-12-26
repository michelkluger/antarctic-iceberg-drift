"""One box and season: cut, clean (frozen filter), neighbour test, sheets for judging by eye. Needs S1DIR, S1X0, S1Y1; usage: s1_season.py NAME"""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from s1_common import *
import json
from s1_filter import feat
NAME=sys.argv[1]; SH="C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/s_"+NAME; SEED=sum(map(ord,NAME))
L=pd.read_parquet(IMG+"links.parquet"); L["dt"]=(L.t1-L.t0).dt.total_seconds()/86400; L["dx"]=(L.px1-L.px0)*PX; L["dy"]=-(L.py1-L.py0)*PX; L["km"]=np.hypot(L.dx,L.dy); L["v"]=L.km/L.dt
cache0={}
def rim(r):
    """weakest of 8 directions: iceberg minus rim, on the first image"""
    k=int(r.im0)
    if k not in cache0: cache0.clear(); cache0[k]=load(F0[k])[0]
    d=cache0[k]; x,y=int(r.px0),int(r.py0); h=int(np.sqrt(r.area*100)*1.6+10)
    if min(x,y)-h<0 or max(x,y)+h>=N: return np.nan
    w=cv2.GaussianBlur(d[y-h:y+h+1,x-h:x+h+1],(0,0),1); g=(w>.72).astype(np.uint8); n,Lb,s,c=cv2.connectedComponentsWithStats(g); l=Lb[h-2:h+3,h-2:h+3]; l=l[l>0]
    if not len(l): return np.nan
    m=(Lb==np.bincount(l).argmax()).astype(np.uint8); o=(cv2.dilate(m,np.ones((9,9),np.uint8))>0)&(cv2.dilate(m,np.ones((3,3),np.uint8))==0); Y_,X_=np.mgrid[-h:h+1,-h:h+1]; a=((np.arctan2(Y_,X_)+np.pi)/(np.pi/4)).astype(int)%8; b=w[m>0].mean(); v=[b-w[o&(a==q)].mean() if (o&(a==q)).any() else -1 for q in range(8)]; return float(min(v))
F0=files(); L=L.sort_values(["id","t0"]).reset_index(drop=True); bad=L.score<.7; L["id"]=L.id*100+bad.groupby(L.id).cumsum(); L=L[~bad]; n0=L.id.nunique(); L=L[L.groupby("id").id.transform("size")>=6]; print("pieces",n0,"with 6+ links",L.id.nunique()); fr=L.drop_duplicates("id").sort_values("im0"); rm=pd.Series([rim(r) for r in fr.itertuples()],index=fr.id.values); L=L[L.id.map(rm)>=.3]; print("brighter on all sides",L.id.nunique()); f=feat(L); L=L[L.id.isin(f.index[(f.bright>=1.1)&(f.touch==0)])]; print("after the filter",L.id.nunique()); L.to_parquet(IMG+"links_final.parquet"); g=L.groupby("id"); S=pd.DataFrame(dict(links=g.size(),days=(g.t1.max()-g.t0.min()).dt.total_seconds()/86400,area=g.area.first(),path=g.km.sum(),net=np.hypot((g.px1.last()-g.px0.first())*PX,(g.py1.last()-g.py0.first())*PX)))
print("tracks",len(S),"links",len(L)); print(S.describe(percentiles=[.1,.5,.9]).round(1).to_string()); S["moves"]=S.net>1; print("moving more than 1 km net:",int(S.moves.sum()),"| links per class",L.id.map(S.moves).value_counts().to_dict()); print("speed km/day, moving:",L[L.id.map(S.moves)].v.quantile([.1,.5,.9,1]).round(1).tolist(),"dt",L.dt.quantile([.1,.5,.9]).round(1).tolist()); print("moving tracks lasting 10+ days",int((S.moves&(S.days>=10)).sum()),"30+",int((S.moves&(S.days>=30)).sum()))
M=L[L.id.map(S.moves)].copy()
for lab,Q in (("moving",M),("all",L)):
    for rad in (10,30,100):
        r=[]
        for _,h in Q.groupby(["im0","im1"]):
            p=h[["px0","py0"]].values*PX; v=h[["dx","dy"]].values/h.dt.values[:,None]; d=np.hypot(*(p[:,None]-p[None]).transpose(2,0,1)); i,j=np.where(np.triu((d<rad)&(d>1),1)); r+=[np.r_[v[a],v[b]] for a,b in zip(i,j)]
        if len(r)<5: print(f"TEST 2 {lab:6s} within {rad:3d} km: only {len(r)} pairs"); continue
        r=np.array(r); u,w=r[:,:2],r[:,2:]; print(f"TEST 2 {lab:6s} within {rad:3d} km: pairs {len(r):5d} correlation {np.corrcoef(np.r_[u.ravel(),w.ravel()],np.r_[w.ravel(),u.ravel()])[0,1]:.2f} median difference {np.median(np.hypot(*(u-w).T)):.2f} km/day, speed {np.median(np.hypot(*u.T)):.2f}")
F=files()
# TEST 3: sheets, 40 links and 12 decoys (second picture centred on another tracked iceberg of about the same size)
rg=np.random.default_rng(26); U1=M.sample(frac=1,random_state=SEED).drop_duplicates("id"); s=U1.head(40).assign(true=1); c=M.sample(frac=1,random_state=SEED+1).drop_duplicates("id").head(10).assign(true=0); print("sample",len(s))
for i,r in c.iterrows():
    o=M[(M.im1!=-1)&(M.id!=r.id)&(np.abs(np.log(M.area/r.area))<.4)]; o=(o if len(o) else M[M.id!=r.id]).sample(1,random_state=int(i)); c.loc[i,["px1","py1","im1"]]=o[["px1","py1","im1"]].values[0]
A=pd.concat([s,c]).sample(frac=1,random_state=SEED+2).reset_index(drop=True); cache={}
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
        i=z*26+n
        if i>=len(A): break
        r_,c_=divmod(n,4); y,x=r_*255,c_*480; cv2.putText(im,f"#{i}",(x+3,y+17),0,.55,(255,255,255),1)
        for u in (0,1): im[y+22:y+252,x+u*234:x+u*234+230]=ch[i][u][...,None]
    cv2.imwrite(SH+f"_{z}.png",im)
A[["id","true"]].to_json(SH+"_key.json")
