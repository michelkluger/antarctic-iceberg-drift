"""A74b and nearby pack ice, followed through runs of optical photos. Iceberg outline drawn by hand on one photo."""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
import s1_giants as g,numpy as np,pandas as pd,cv2
from scipy.interpolate import RegularGridInterpolator as RGI
O=g.R+"raw/s1/giants/photos/"; g.NP=1000; T0=pd.Timestamp("1976-01-01"); b=np.load(g.R+"raw/bathy/depth_3031_10km.npz"); print({k:b[k].shape for k in b.files})
POLY={"nov":(1,[(572,338),(556,375),(541,400),(527,415),(495,430),(445,416),(441,406),(470,370),(482,361),(520,345),(560,333)]),"feb":(1,[(501,343),(512,365),(527,400),(530,425),(515,455),(492,478),(477,478),(466,450),(465,420),(480,370)])}
FLOE=[(190,430),(220,412),(270,410),(290,430),(295,480),(265,510),(215,540),(190,525),(183,470)]
def chain(S,t,ref,P):
    """follow an outline from the reference photo to its neighbours, one step at a time; at most 9 km a day"""
    n=len(t); P=np.array(P)*500/800; m=np.zeros((500,500),np.uint8); cv2.fillPoly(m,[np.round(P).astype(np.int32)],1); c0=P.mean(0); pos=np.zeros((n,4)); pos[ref,3]=1; ms=[None]*n; ms[ref]=m
    for a,i in [(i-1,i) for i in range(ref+1,n)]+[(i+1,i) for i in range(ref-1,-1,-1)]:
        cx,cy=int(round(c0[0]+pos[a,0]/.2)),int(round(c0[1]-pos[a,1]/.2)); v,dx,dy,an=g.follow(S[a],S[i],ms[a],cx,cy,int(9*abs(t[i]-t[a])/.2)); M=cv2.getRotationMatrix2D((float(cx),float(cy)),an,1); M[:,2]+=(dx,dy); ms[i]=(cv2.warpAffine(ms[a]*255,M,(500,500))>127).astype(np.uint8); pos[i]=(pos[a,0]+dx*.2,pos[a,1]-dy*.2,pos[a,2]+an,v)
    return pos,ms
def run(nm):
    z=np.load(O+nm+".npz"); n=len(z["t"]); t=z["t"]; G=[]; S=[]; K=[]
    for i in range(n):
        ok=z["ok"][i]; d=np.log(np.maximum(z["a"][i][...,0].astype(np.float32),1)); d[~ok]=0; q=cv2.resize(d,(1000,1000),interpolation=cv2.INTER_AREA); k=cv2.resize(ok.astype(np.uint8),(1000,1000),interpolation=cv2.INTER_NEAREST)>0; k=cv2.erode(k.astype(np.uint8),np.ones((5,5)))>0; m=np.median(q[k]); q=np.where(k,(q-m)/q[k].std()+1e-6,0).astype(np.float32); G.append(q); K.append(k); S.append(cv2.resize(q,(500,500),interpolation=cv2.INTER_AREA))
    ref,P=POLY[nm]; pos,ms=chain(S,t,ref,P); D=[T0+pd.Timedelta(days=q) for q in t]; cx,cy=np.array(P).mean(0)*500/800; print("\n==",nm,[f"{q:%d %b %H:%M}" for q in D]); print("iceberg km from ref (x,y,turn,score)",pos.round(2).tolist()); out=[]
    if nm=="feb":
        fp,fm=chain(S,t,1,FLOE); print("floe km from first day",(fp-fp[0]).round(1)[:,:2].tolist(),"score",fp[:,3].round(2).tolist()); np.savez_compressed(O+"feb_masks.npz",berg=np.array(ms),floe=np.array(fm),bp=pos,fp=fp)
    for i in range(n-1):
        dt=t[i+1]-t[i]; far=cv2.distanceTransform(((ms[i]==0)&(ms[i+1]==0)).astype(np.uint8),cv2.DIST_L2,5)*.2; V=[]
        for x in range(20,980,15):
            for y in range(20,980,15):
                e=far[y//2,x//2]
                if not 2<=e<45: continue
                q=g.ice(G[i],G[i+1],x,y,int(80*dt))
                if q: V.append((e,x,y,q[0]*.1,-q[1]*.1))
        V=np.array(V,float).reshape(-1,5); B=pos[i+1,:2]-pos[i,:2]; r=[f"{D[i]:%d %b}-{D[i+1]:%d %b}",f"iceberg {np.hypot(*B):.1f} km {B.round(1).tolist()}"]
        for lo,hi in ((2,5),(5,20),(20,45)):
            w=V[(V[:,0]>=lo)&(V[:,0]<hi)&(V[:,1]<(780 if nm=="feb" else 760))]
            if len(w)>=5: c=np.median(w[:,3:],0); r.append(f"ice {lo}-{hi}: {np.hypot(*c):.1f} km {c.round(1).tolist()} n{len(w)} spread {np.median(np.hypot(*(w[:,3:]-c).T)):.1f}")
        print(" | ".join(r)); out.append(V)
    c=z["c"]; X=c[0]-50+cx*.2+pos[:,0]; Y=c[1]+50-cy*.2+pos[:,1]; H=b["h"] if "h" in b.files else b[b.files[0]]; print("depth under iceberg",[round(float(H[int(round((yy+5000)/10)),int(round((xx+5000)/10))])) for xx,yy in zip(X,Y)],"lon lat",np.round(g.T.transform(X[0]*1e3,Y[0]*1e3,direction="INVERSE"),1)); np.savez_compressed(O+nm+"_track.npz",pos=pos,poly=np.array(P),t=t,V=np.array(out,object)); return ms,S
for nm in ("nov","feb"):
    ms,S=run(nm); im=np.concatenate([cv2.drawContours(cv2.cvtColor((np.clip((s+2)/4,0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR),cv2.findContours(k,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],-1,(0,0,255),1) for s,k in zip(S,ms)],1); cv2.imwrite(f"C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/track_{nm}.png",im)
