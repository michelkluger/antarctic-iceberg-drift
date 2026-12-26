"""Small-iceberg tracks from Sentinel-1, March-May 2019, on one radar mosaic of the same period."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import glob,pandas as pd
I="C:/Users/miche/iceberg-drift/raw/s1pilot/"; L=pd.read_parquet(I+"links_final.parquet").sort_values(["id","t0"]); X0,Y1,PX=-2640.,1700.,.1
F=sorted(glob.glob(I+"2019*.npy")); s=np.zeros((1024,1024)); c=np.zeros((1024,1024))
for f in F[-12:]:
    a=np.load(f)[2::4,2::4].astype(float); v=np.where(a>0,np.log2(np.maximum(a,1)),0); m=(a>0)&(c==0); s[m]=v[m]; c[m]=1
bg=np.where(c>0,s,np.nan)
fig,a=plt.subplots(figsize=(7.2,7.2)); a.imshow(bg,cmap="gray",extent=(X0,X0+409.6,Y1-409.6,Y1),vmin=np.nanpercentile(bg,1),vmax=np.nanpercentile(bg,99.7),alpha=.75)
for _,h in L.groupby("id"):
    x=np.r_[h.px0.iloc[0],h.px1]*PX+X0; y=Y1-np.r_[h.py0.iloc[0],h.py1]*PX; a.plot(x,y,color="white",lw=2.6); a.plot(x,y,color=MOD,lw=1.3); a.plot(x[-1],y[-1],"o",ms=4,mfc=MOD,mec="white",mew=.7)
b=np.load(I+"a68b_radar.npy"); a.plot(b[:,1],b[:,2],color="white",lw=2.6); a.plot(b[:,1],b[:,2],color=OBS,lw=1.3); a.plot(*b[-1,1:],"o",ms=5,mfc=OBS,mec="white",mew=.7)
a.plot([],[],color=MOD,marker="o",ms=4,label="small icebergs, 1–12 km²"); a.plot([],[],color=OBS,marker="o",ms=4,label="A68b"); a.legend(loc="upper right",frameon=True,fontsize=9)
a.plot([X0+20,X0+70],[Y1-395]*2,color="white",lw=3); a.text(X0+45,Y1-390,"50 km",color="white",ha="center",fontsize=9); a.set(xlim=(X0,X0+409.6),ylim=(Y1-409.6,Y1),xticks=[],yticks=[]); a.set_title("Tracks from Sentinel-1 radar, March–May 2019, off the Larsen C Ice Shelf",fontsize=10,loc="left")
fig.savefig("C:/Users/miche/iceberg-drift/paper/v3/out/s1_tracks.png",dpi=170,bbox_inches="tight")
