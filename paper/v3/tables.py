"""Tables of paper v3 as markdown, straight from the result files. Prints JSON."""
import json,numpy as np,pandas as pd
R="C:/Users/miche/iceberg-drift/"; O=R+"paper/v2/out/"; B=R+"out/forces/"; T={}
mi=lambda s:s.replace("-","−"); n0=lambda v:f"{int(v):,}"
def f(v,d=2): s=f"{v:.{d}f}"; return mi("0."+"0"*d if float(s)==0 and d else s)
def ci(v,lo,hi,d=2): return f"{f(v,d)} ({f(lo,d)} to {f(hi,d)})"
def md(h,rows): return "| "+" | ".join(h)+" |\n|"+" --- |"*len(h)+"\n"+"\n".join("| "+" | ".join(map(str,r))+" |" for r in rows)
r=pd.read_csv(O+"mid50_contours.csv").iloc[:5]; D=["Under 500 m","500–1,000 m","1,000–2,000 m","2,000–3,500 m","Over 3,500 m"]
T["depth"]=md(["Depth","Moves (families)","Alignment score","Control","Speed along, km/day","Speed across, km/day"],[[d,f"{n0(z.n)} ({z.fam})",ci(z.score,z.lo,z.hi),f(z.control),ci(z.along,z.alo,z.ahi,1),ci(-z.up,-z.uhi,-z.ulo)] for d,z in zip(D,r.itertuples())])
s=pd.read_csv(O+"mid50_season.csv"); Q=["DJF","MAM","JJA","SON"]; G=[("All","all under 2000 m"),("East Antarctica, 0–160° E","East 0-160E"),("Weddell Sea, 60° W–0°","Weddell 60W-0")]
T["season"]=md(["Region","Dec–Feb","Mar–May","Jun–Aug","Sep–Nov"],[[l]+[ci(*s[(s.region==g)&(s.season==q)][["v","lo","hi"]].values[0],1) for q in Q] for l,g in G])
i=pd.read_csv(O+"ice.csv"); J="dense Apr-Oct"
rows=[("Dense ice, Apr–Oct",J,"ice"),("Control: ice one year later",J,"ice +1 y"),("Control: one year earlier",J,"ice -1 y"),("Control: two years later",J,"ice +2 y"),("Control: two years earlier",J,"ice -2 y"),("Control: three years later",J,"ice +3 y"),("Control: three years earlier",J,"ice -3 y"),("Wind instead of ice",J,"wind"),("Control: wind one year later",J,"wind next year"),("Best quality grade of ice motion only",J,"ice, satellite only"),("Repeated positions removed",J+", both positions fresh","ice"),("Water under 1,000 m",J+", depth under 1000 m","ice"),("Water over 3,000 m",J+", depth over 3000 m","ice"),("Icebergs under 20 km",J+", under 20 km","ice"),("Icebergs 20–40 km",J+", 20-40 km","ice"),("Icebergs over 40 km",J+", over 40 km","ice"),("1991–2005",J+", 1991-2005","ice"),("2006–2020",J+", 2006-2020","ice"),("Dense ice, Nov–Mar","dense Nov-Mar","ice"),("Loose ice, all year","loose all year","ice"),("Open water, all year","open all year","ice")]
def ir(l,c,d): z=i[(i.case==c)&(i.driver==d)].iloc[0]; return [l,f"{n0(z.n)} ({int(z.fam)})",ci(z["corr"],z.lo,z.hi),ci(z.slope,z.slo,z.shi)]
T["ice"]=md(["Moves","Number (families)","Correlation","Slope"],[ir(*x) for x in rows])
c=pd.read_csv(O+"current.csv"); T["current"]=md(["Longitude at which the current map is read","Moves (families)","Correlation","Slope"],[["Same place" if z.turn==0 else f"{int(z.turn)}° away",f"{n0(z.n)} ({z.fam})",ci(z.corr,z.lo,z.hi),ci(z.slope,z.slo,z.shi)] for z in c.itertuples()])
z=np.load(B+"blind_test/exp_G_G_m_fit.npz",allow_pickle=True); k=z["c"].astype(float); assert len(k)==29; dash="–"
T["steer"]=md(["Coefficient","Dec–Feb","Mar–May","Jun–Aug","Sep–Nov"],[["Drift map, open sea"]+[f(k[0])]*4,["Drift map, near the coast"]+[f(k[0]+k[17+j]) for j in range(4)],["Push down the slope"]+[f(k[1])]+[f(k[1]+k[11+2*j]) for j in range(3)],["Push along the contour"]+[f(k[2])]+[f(k[2]+k[12+2*j]) for j in range(3)]])
T["fric"]=md(["Matrix (per day)","xx","xy","yx","yy"],[["Friction Γ₀"]+[f(x) for x in k[3:7]],["Shallow friction Γ₁"]+[f(x) for x in k[7:11]],["10-day mean velocity B"]+[f(x,3) for x in k[21:25]],["Ice motion K"]+[f(x,3) for x in k[25:29]]]); T["D"]=[float(z["D"][0,0]),float(z["D"][1,1])]
N={"isobath":"Push along and across the depth contours","isobath seasons":"Seasons of that push","shallow friction":"More friction in shallow water","speed classes":"Separate terms for slow and fast icebergs","sea-ice drift":"Mean sea-ice drift of the month","quadratic drag":"Quadratic drag","clean days":"Fit without days inside a stop","drifter current in map":"Drifter current in the drift map","East seasons":"Separate seasons for East Antarctica","stop rules":"Calibrated stopping rates that depend on past distance","slow month":"Half the usual distance in the month after a departure","offshore pushes":"Random pushes doubled far offshore","weak pushes across slope":"Weaker random pushes across the slope"}
M={"deepseas=shalone":"Drift map near the coast: one factor all year","deepseas=shal":"Drift map near the coast: one factor per season","deepseas=deep":"Drift map over deep water: one factor per season"}
L=json.load(open(B+"blind/chosen.json"))["log"]; kept={x["step"]:x["kept"] for x in L if "kept" in x}; p=lambda v:("+" if v>0 else "")+f(v,1)+"%"
T["select"]=md(["Addition","30 days","90 days","2010–2014","2015–2019","Kept"],[[M.get(x["v"][0]) or N[x["step"]],p(x["mv"][0]),p(x["mv"][1]),p(x["fold"][0]),p(x["fold"][1]),"Yes" if kept.get(x["step"])==x["v"] else "No"] for x in L if "mv" in x])
o=pd.read_csv(B+"blind/final.csv"); W=[("No motion","stays put"),("Analogues","analogues"),("Gradient-boosted trees","trees"),("Model","blind model"),("Model and trees, half each","half blind, half trees")]
g=lambda h,gr,m:o[(o.H==h)&(o.group==gr)&(o.model==m)].iloc[0]; pc=lambda v:f"{100*v:.0f}%"
T["main"]=md(["Forecast","Score, 30 d","Median miss, 30 d","In 90% area, 30 d","Score, 90 d","Median miss, 90 d","In 90% area, 90 d"],[[l]+sum([[f(g(h,"moving",m).energy,1),f(g(h,"moving",m)["median"],0),dash if m=="stays put" else pc(g(h,"moving",m).in90)] for h in (30,90)],[]) for l,m in W])
rows=[]
for gr,gl in (("moving","Moving, all"),("moving, new families","Moving, new families"),("stuck","Stuck")):
    for h in (30,90):
        for l,m in W+[("Development version","v14")]:
            q=o[(o.H==h)&(o.group==gr)&(o.model==m)]
            if len(q): q=q.iloc[0]; rows.append([gl,h,f"{n0(q.n)} ({q.fam})",l,f(q.energy,1),dash if m=="blind model" else ci(q.blind_minus,q.lo,q.hi,1)])
T["scores"]=md(["Icebergs","Days","Forecasts (families)","Forecast","Score","Model minus this forecast"],rows)
print(json.dumps(T))
