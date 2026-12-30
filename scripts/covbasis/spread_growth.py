"""Error of the forecast centre against the spread of the paths, by lead time. Rule in stopgo/PREREG.md, 2026-12-29 03:55."""
import os,sys
sys.argv=[sys.argv[0]]; exec(open(os.path.dirname(os.path.abspath(__file__))+"/score_val.py",encoding="utf-8").read().split("def es(")[0])
out={}
for k in "ABC":
    for h,f in ((3,"m_mults_%s_h3"),(7,"m_mults_%s_h7"),(14,"m_mults_%s_h14"),(30,"m_mults_%s"),(90,"m_mult_%s")):
        r=[]
        for w in "IJ":
            z=np.load(f"{O}detail_x_{w}_{f%k}.npz",allow_pickle=True); c,y=z["cl"].astype(float),z["xe"]; j=np.array([next((ROW[s,int(d)-30-q] for q in (0,1,2) if (s,int(d)-30-q) in ROW),-1) for s,d in zip(z["seg"],z["day0"])]); mv=(j>=0)&(np.hypot(*(z["x0"]-XY[j]).T)>=15)
            m=c.mean(1); e=((m-y)**2).sum(1)[mv]; s=((c-m[:,None])**2).sum(2).sum(1)[mv]/99*1.01; a=np.hypot(*(np.median(c,1)-y).T)[mv]; b=np.median(np.hypot(*(c-np.median(c,1)[:,None]).transpose(2,0,1)),1)[mv]
            r+=[np.sqrt(e.mean()/s.mean()),np.median(a)/np.median(b)]; out[k,h,w]=r[-2]
        print(f"{k} {h:2d} d  error/spread, root mean square: 2010-14 {r[0]:.2f}, 2015-19 {r[2]:.2f} | medians {r[1]:.2f}, {r[3]:.2f}")
g=[out["C",30,w]/out["C",3,w]-1 for w in "IJ"]; print("RULE:","SLOW ERROR SUPPORTED" if min(g)>=.15 else "not supported",[round(x,2) for x in g])
