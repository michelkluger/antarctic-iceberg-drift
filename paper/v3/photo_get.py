import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from fig_radar_photo import *
import os; O=g.R+"raw/s1/giants/photos/"; os.makedirs(O,exist_ok=True); T0=pd.Timestamp("1976-01-01"); A=pd.read_parquet(g.OUT+"photos.parquet"); H=50; N=2000
for nm,s,d,e in (("nov","a74b/ascat#0","2022-11-02","2022-11-07"),("feb","a74b/ascat#0","2023-02-13","2023-02-18")):
    a,b=[(pd.Timestamp(q)-T0).days for q in (d,e)]; h=A[(A.seg==s)&(A.t>=a)&(A.t<b)]; h=h[np.r_[True,np.diff(h.t)>.02]]; cx,cy=h.x.mean()-12,h.y.mean(); print(nm,cx,cy,h[["t","id","cloud","x","y"]].round(2).to_string())
    with ThreadPoolExecutor(5) as ex: F=list(ex.map(lambda r:opt("landsat-c2-l2" if r.coll[0]=="l" else "sentinel-2-l2a",r.id,cx,cy,H,N),h.itertuples()))
    k=[i for i,f in enumerate(F) if f is not None]; np.savez_compressed(O+nm+".npz",a=np.stack([F[i][0] for i in k]).astype(np.uint16),ok=np.stack([F[i][1] for i in k]),t=h.t.values[k],c=(cx,cy))
    im=np.full((2*820,((len(k)+1)//2)*810,3),40,np.uint8)
    for j,i in enumerate(k):
        y,x=j%2*820,j//2*810; p=(cv2.resize(rgb(F[i]),(800,800),interpolation=cv2.INTER_AREA)*255).astype(np.uint8)[...,::-1].copy()
        for q in range(100,800,100): p[q,::4]=(0,140,255); p[::4,q]=(0,140,255); cv2.putText(p,str(q),(q+2,12),0,.4,(0,0,255),1); cv2.putText(p,str(q),(2,q-3),0,.4,(0,0,255),1)
        im[y+18:y+818,x:x+800]=p; cv2.putText(im,f"{j} {T0+pd.Timedelta(days=h.t.values[i]):%Y-%m-%d %H:%M}",(x+3,y+14),0,.5,(255,255,255),1)
    cv2.imwrite(f"C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/run_{nm}.png",im)
print("GOT")
