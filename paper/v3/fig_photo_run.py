"""Five days of A74b in optical photos: outline today, outline on the first day, and one large ice floe the same way."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from fig_radar_photo import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams["font.family"]="Arial"
O=g.R+"raw/s1/giants/photos/"; z=np.load(O+"feb.npz"); m=np.load(O+"feb_masks.npz"); T0=pd.Timestamp("1976-01-01"); n=5; BL,OR="#0b5fa5","#ff7f0e"
def cont(k): return [np.r_[c[:,0],c[:1,0]]*.2 for c in cv2.findContours(k,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]]
fig,A=plt.subplots(1,n,figsize=(17,4.35)); d=lambda p,i:np.hypot(*(p[i,:2]-p[0,:2]))
for i,a in enumerate(A):
    im=rgb((z["a"][i].astype(np.float32),z["ok"][i])); a.imshow(cv2.resize(im.astype(np.float32),(1000,1000),interpolation=cv2.INTER_AREA),extent=(0,100,100,0)); a.set(xlim=(14,72),ylim=(80,18),xticks=[],yticks=[]); a.set_title(f"{T0+pd.Timedelta(days=z['t'][i]):%d %B %Y}".lstrip("0"),fontsize=12,loc="left")
    for k,c in (("berg",BL),("floe",OR)):
        if i:
            for q in cont(m[k][0]): a.plot(q[:,0],q[:,1],color=c,lw=1.6,ls=(0,(3,2)))
        for q in cont(m[k][i]): a.plot(q[:,0],q[:,1],color=c,lw=2.4)
A[0].plot([17,27],[77.5]*2,color="black",lw=5); A[0].plot([17,27],[77.5]*2,color="white",lw=3); A[0].text(22,76.3,"10 km",ha="center",fontsize=10,bbox=dict(fc="white",ec="none",pad=1,alpha=.8))
L=[plt.Line2D([],[],color=BL,lw=3,label=f"Iceberg A74b: moved {d(m['bp'],4):.0f} km"),plt.Line2D([],[],color=OR,lw=3,label=f"One large ice floe: moved {d(m['fp'],4):.0f} km"),plt.Line2D([],[],color="black",lw=1.6,ls=(0,(3,2)),label="Dashed: position on 13 February")]
fig.legend(handles=L,loc="lower center",ncol=3,frameon=False,fontsize=12); fig.subplots_adjust(left=.005,right=.995,top=.93,bottom=.1,wspace=.02); fig.savefig(g.R+"paper/v3/out/a74b_five_days.png",dpi=150); print("ok")
