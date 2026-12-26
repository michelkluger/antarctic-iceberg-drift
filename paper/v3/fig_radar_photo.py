"""Radar beside an optical photo of the same place within a day. usage: sheet (candidates)"""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
import s1_giants as g,numpy as np,pandas as pd,io,urllib.request,urllib.parse,time,cv2
from concurrent.futures import ThreadPoolExecutor
z=pd.read_parquet(g.OUT+"pace.parquet").set_index("n"); P=pd.read_parquet(g.OUT+"pairs.parquet")
L=[(49,"i0","landsat-c2-l2","LC08_L2SR_201111_20201024_02_T2"),(376,"i0","landsat-c2-l2","LC08_L2SR_003113_20191011_02_T2"),(340,"i1","landsat-c2-l2","LC08_L2SR_004113_20171012_02_T2"),(204,"i0","landsat-c2-l2","LC08_L2SR_201112_20171016_02_T2"),(281,"i0","landsat-c2-l2","LC08_L2SR_098106_20180916_02_T2"),(382,"i1","sentinel-2-l2a","S2B_MSIL2A_20201028T151259_R139_T13CDU_20201101T015218"),(224,"i0","landsat-c2-l2","LC08_L2SR_209105_20180925_02_T2")]
def opt(c,i,x,y,h,n=1000):
    A=("red","green","blue") if c[0]=="l" else ("B04","B03","B02"); q=urllib.parse.urlencode([("collection",c),("item",i)]+[("assets",a) for a in A]+[("coord_crs","EPSG:3031"),("dst_crs","EPSG:3031"),("resampling","bilinear")]); b=f"{(x-h)*1e3:.0f},{(y-h)*1e3:.0f},{(x+h)*1e3:.0f},{(y+h)*1e3:.0f}"
    for k in range(4):
        try: a=np.load(io.BytesIO(urllib.request.urlopen(f"{g.API}data/v1/item/bbox/{b}/{n}x{n}.npy?{q}",timeout=180).read())).astype(np.float32); return np.moveaxis(a[:3],0,-1),a[:3].min(0)>0
        except Exception as e: err=e; time.sleep(2**k)
    print("optical failed",i,err); return None
def rgb(o):
    a,k=o; lo,hi=np.percentile(a[k],1),np.percentile(a[k],99.5); return np.where(k[...,None],np.clip((a-lo)/(hi-lo),0,1)**.8,.5)
def radar(iid,x,y,h):
    H,g.H=g.H,h; d=g.chip(iid,x,y); g.H=H; d,ok=g.norm(d); return np.clip((cv2.resize(d,(1000,1000),interpolation=cv2.INTER_AREA)+1.8)/4.2,0,1)
def both(t,h=35):
    n,w,c,i=t; r=P.iloc[n]; q=z.loc[n]; x,y=q.px+(q.bx*q["dt"] if w=="i1" else 0),q.py+(q.by*q["dt"] if w=="i1" else 0); return radar(r[w],x,y,h),opt(c,i,x,y,h)
if __name__=="__main__" and sys.argv[1]=="sheet":
    im=np.full((4*535,2*1030,3),40,np.uint8)
    for k,t in enumerate(L):
        a,o=both(t); y,x=k//2*535,k%2*1030; cv2.putText(im,f"{t[0]} {P.seg[t[0]]} {t[3][:30]}",(x+4,y+20),0,.55,(255,255,255),1); im[y+28:y+528,x:x+500]=(cv2.resize(a,(500,500),interpolation=cv2.INTER_AREA)*255)[...,None]
        if o is not None and o[1].any(): im[y+28:y+528,x+510:x+1010]=(cv2.resize(rgb(o),(500,500),interpolation=cv2.INTER_AREA)[...,::-1]*255)
    cv2.imwrite("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/photo_sheet.png",im); print("ok")
if __name__=="__main__" and sys.argv[1]=="b46":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams["font.family"]="Arial"
    a,o=both(L[1]); fig,A=plt.subplots(1,2,figsize=(12,7)); A[0].imshow(a,cmap="gray",vmin=0,vmax=1); A[1].imshow(rgb(o)); A[0].set_title("Radar, 12 October 2019 (Sentinel-1)",loc="left",fontsize=12); A[1].set_title("Photo, 11 October 2019, 13 hours earlier (Landsat 8)",loc="left",fontsize=12)
    M={"1":((.50,.51),(.52,.49)),"2":((.895,.40),(.905,.36)),"3":((.20,.86),(.20,.86)),"4":((.485,.345),(.475,.345)),"5":((.58,.68),(.57,.645))}
    for k,v in M.items():
        for ax,(x,y) in zip(A,v): ax.text(x*1000,y*1000,k,ha="center",va="center",fontsize=12,fontweight="bold",color="black",bbox=dict(boxstyle="circle,pad=.25",fc="#ffd23f",ec="black",lw=.8))
    for ax in A: ax.set(xticks=[],yticks=[])
    A[0].plot([40,40+1000/7],[965]*2,color="white",lw=3); A[0].text(40+500/7,950,"10 km",color="white",ha="center",fontsize=10)
    fig.text(.5,.035,"1  Giant iceberg B46      2  Small icebergs      3  Pack ice      4  Gap opened beside B46      5  Dark in the photo, grey in the radar",ha="center",fontsize=11); fig.subplots_adjust(left=.01,right=.99,top=.95,bottom=.08,wspace=.02); fig.savefig(g.R+"paper/v3/out/radar_photo_b46.png",dpi=160); print("ok",P.length[376],z.ln[376])
