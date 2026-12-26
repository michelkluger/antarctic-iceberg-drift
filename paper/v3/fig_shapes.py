"""Three giants over the years in radar, same scale within a row, with the area measured on each image."""
import numpy as np,pandas as pd,cv2,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams["font.family"]="Arial"
R="C:/Users/miche/iceberg-drift/"; z=pd.concat([pd.read_parquet(R+f"raw/s1/{d}/pace.parquet").assign(dir=d) for d in ("giants","giants_new")],ignore_index=True); z["date"]=pd.Timestamp("1976-01-01")+pd.to_timedelta(z.t0,"D"); fig,A=plt.subplots(3,6,figsize=(13,7.1))
for r,b in enumerate(("b39","b41","c34")):
    h=z[z.seg.str.startswith(b+"/")].sort_values("t0").reset_index(drop=True); T=np.linspace(h.t0.iloc[0],h.t0.iloc[-1],6); k=[]
    for t in T: k.append(min((i for i in h.index if i not in k),key=lambda i:abs(h.t0[i]-t)))
    for a,i in zip(A[r],sorted(k)):
        q=h.loc[i]; c=np.load(R+f"raw/s1/{q.dir}/chips/{q.n}.npz"); d=cv2.copyMakeBorder(c["a"].astype(np.float32),60,60,60,60,cv2.BORDER_CONSTANT); x,y=[int(round(v))+60 for v in c["c0"]]; a.imshow(d[y-30:y+31,x-30:x+31],cmap="gray",vmin=-1.8,vmax=2.4,interpolation="bilinear"); a.set(xticks=[],yticks=[]); a.set_title(f"{q.date:%b %Y}, {q.area:.0f} km²",fontsize=11)
    A[r][0].set_ylabel(b.upper(),fontsize=14,fontweight="bold",rotation=0,labelpad=24,va="center")
A[0][0].plot([4,29],[57]*2,color="white",lw=3); A[0][0].text(16.5,54,"10 km",color="white",ha="center",fontsize=9); fig.subplots_adjust(left=.055,right=.995,top=.95,bottom=.01,wspace=.04,hspace=.17); fig.savefig(R+"paper/v3/out/shapes.png",dpi=150)
n=pd.read_parquet(R+"raw/s1/giants_new/pace.parquet"); print(z[z.seg.str.startswith("b41/")].sort_values("t0")[["date","area","ln","px","py"]].round(0).to_string())
