"""Small-iceberg tracks from Sentinel-1, south-western Weddell Sea, March-May, by year, on a radar mosaic of 2019."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
import glob,pandas as pd
I="C:/Users/miche/iceberg-drift/raw/s1/"; X0,Y1,PX=-1895.,1390.,.1; s=np.zeros((1024,1024)); c=s.copy()
for f in sorted(glob.glob(I+"sw2019/2*.npy"))[-12:]:
    a=np.load(f)[2::4,2::4].astype(float); v=np.where(a>0,np.log2(np.maximum(a,1)),0); m=(a>0)&(c==0); s[m]=v[m]; c[m]=1
bg=np.where(c>0,s,np.nan); fig,a=plt.subplots(figsize=(7.4,7.4)); a.imshow(bg,cmap="gray",extent=(X0,X0+409.6,Y1-409.6,Y1),vmin=np.nanpercentile(bg,1),vmax=np.nanpercentile(bg,99.7),alpha=.6)
n=0
for y,col in ((2018,"#1f77b4"),(2019,"#ff7f0e"),(2020,"#2ca02c"),(2021,"#d6409f"),(2025,"#7b3fbf")):
    L=pd.read_parquet(I+f"sw{y}/links_final.parquet").sort_values(["id","t0"]); k=0
    for _,h in L.groupby("id"):
        x=np.r_[h.px0.iloc[0],h.px1]*PX+X0; z=Y1-np.r_[h.py0.iloc[0],h.py1]*PX
        if np.hypot(x[-1]-x[0],z[-1]-z[0])<=1: continue
        k+=1; a.plot(x,z,color="white",lw=2.4); a.plot(x,z,color=col,lw=1.2); a.plot(x[-1],z[-1],"o",ms=4.5,mfc=col,mec="white",mew=.7)
    a.plot([],[],color=col,marker="o",ms=4.5,label=f"{y} ({k})"); n+=k
a.legend(title="Year (tracks)",loc="upper right",frameon=True,fontsize=9); a.plot([X0+20,X0+70],[Y1-395]*2,color="black",lw=3); a.text(X0+45,Y1-390,"50 km",color="black",ha="center",fontsize=9)
a.set(xlim=(X0,X0+409.6),ylim=(Y1-409.6,Y1),xticks=[],yticks=[]); a.set_title("Small icebergs, south-western Weddell Sea, March–May (dot = end of track)",fontsize=10,loc="left"); fig.savefig("C:/Users/miche/iceberg-drift/paper/v3/out/s1_tracks_years.png",dpi=170,bbox_inches="tight"); print("tracks",n)
