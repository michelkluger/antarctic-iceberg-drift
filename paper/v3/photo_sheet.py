import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from fig_radar_photo import *
A=pd.read_parquet(g.OUT+"photos.parquet"); C=[("a74b/ascat#0","2022-11-02"),("a74b/ascat#0","2023-02-10"),("a74a/ascat#0","2022-11-02"),("a80a/ascat#0","2023-02-24"),("a57/ascat#0","2014-10-30"),("b29/ascat#0","2022-01-31")]; T0=pd.Timestamp("1976-01-01"); W=[]
for s,d in C:
    a=(pd.Timestamp(d)-T0).days; h=A[(A.seg==s)&(A.t>=a)&(A.t<a+12)]; h=h[np.r_[True,np.diff(h.t)>.02]]; br=np.r_[0,np.cumsum(np.diff(h.t.values)>4)]; h=h[br==0].iloc[:7]; cx,cy=h.x.mean(),h.y.mean(); W+=[(C.index((s,d)),k,s,r.t,r.id,r.coll,cx,cy) for k,r in enumerate(h.itertuples())]
def f(w): return w,opt("landsat-c2-l2" if w[5][0]=="l" else "sentinel-2-l2a",w[4],w[6],w[7],55,300)
im=np.full((6*330,7*305,3),40,np.uint8)
with ThreadPoolExecutor(8) as ex:
    for w,o in ex.map(f,W):
        y,x=w[0]*330,w[1]*305; cv2.putText(im,f"{w[2][:5]} {T0+pd.Timedelta(days=w[3]):%Y-%m-%d %H:%M} {w[5][:4]}",(x+3,y+18),0,.45,(255,255,255),1)
        if o is not None and o[1].any(): im[y+26:y+326,x:x+300]=rgb(o)[...,::-1]*255
cv2.imwrite("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/photo_runs.png",im); print(len(W))
