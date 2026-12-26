"""Stuck or free within a month, by water depth. Uses out/month_fate.json (direct counts) if asked with 'real', else monthly values from the daily chances."""
import json,sys,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap as LC
O="C:/Users/miche/iceberg-drift/paper/v3/out/"; plt.rcParams["font.family"]="Arial"
if "real" in sys.argv: d=json.load(open(O+"month_fate.json")); S=np.array(d["gets_stuck"])[:,0]; L=np.array(d["gets_free_first60"])[:,0]
else: d=json.load(open(O+"stop_leave.json")); m=lambda k:100*(1-(1-np.array(d[k])[:,0]/100)**30); S,L=m("stop"),m("leave")
SAND,ICE="#f2c879","#ffffff"; f=plt.figure(figsize=(7.09,5.6)); a=f.add_axes([0,0,1,1]); a.set_xlim(-141.8,141.8); a.set_ylim(7.05,-1.95); a.axis("off")
a.imshow(np.linspace(0,1,300)[:,None],extent=(-141.8,141.8,7.05,-1.95),aspect="auto",cmap=LC.from_list("w",["#3f8db5","#1f638f","#0d3b61","#061f38"]),zorder=0)
g=19; w=1.06; lab=["under 200 m","200–400","400–600","600–1,000","1,000–2,000","over 2,000 m"]
for i in range(6):
    for s,v,c in ((-1,S[i],SAND),(1,L[i],ICE)):
        x0=s*g if s>0 else -g-v*w; a.add_patch(FancyBboxPatch((x0,i-.33),v*w,.66,boxstyle="round,pad=0,rounding_size=.0",fc=c,ec="none",zorder=3)); inn=v>24; a.text(s*(g+v*w+(-4 if inn else 4)),i,f"{v:.0f}%",ha=("left" if s<0 else "right") if inn else ("right" if s<0 else "left"),va="center",fontsize=15,fontweight="bold",color="#0b2f4e" if inn else "white",zorder=4)
    a.text(0,i,lab[i],ha="center",va="center",fontsize=10.5,color="white",zorder=4)
a.text(-g,-1.12,"gets stuck",ha="right",va="center",fontsize=19,fontweight="bold",color=SAND); a.text(g,-1.12,"gets free",ha="left",va="center",fontsize=19,fontweight="bold",color=ICE)
a.text(-g,-.68,"a drifting iceberg, within a month",ha="right",va="center",fontsize=9.5,color="white"); a.text(g,-.68,"a stuck iceberg, within a month",ha="left",va="center",fontsize=9.5,color="white"); a.text(0,-.68,"water depth",ha="center",va="center",fontsize=9.5,color="white",fontweight="bold")
a.text(0,6.35,"Counted from the tracks of 205 icebergs up to 2019: 1,541 stops in 96,321 days of drifting",ha="center",va="center",fontsize=9,color="#c9dcea")
f.savefig(O+"month_mockup.png",dpi=220); print("ok",S.round(),L.round())
