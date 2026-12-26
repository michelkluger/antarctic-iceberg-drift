"""Which numbers separate icebergs (kept by eye) from edges, islands and floes, on the 67 pilot tracks?"""
import sys; sys.path.insert(0,"C:/Users/miche/iceberg-drift/paper/v3")
from s1_common import *
import json
def feat(L):
    """per track, median over up to 5 images: brightness above the ring 300 to 800 m away, weakest side, edge sharpness, roundness, squareness"""
    F=files(); out={}; rows=[]
    for i,h in L.sort_values("t0").groupby("id"):
        h=h.iloc[np.unique(np.linspace(0,len(h)-1,5).astype(int))]; rows+=[(int(r.im1),i,r.px1,r.py1,r.area) for r in h.itertuples()]
    last=None
    for k,i,x,y,A in sorted(rows):
        if k!=last: d,_=load(F[k]); d=cv2.GaussianBlur(d,(0,0),1); last=k
        x,y=int(x),int(y); H=int(np.sqrt(A*100)*1.6+16); w=d[max(y-H,0):y+H+1,max(x-H,0):x+H+1]
        if w.shape!=(2*H+1,2*H+1) or (w==0).mean()>.02: continue
        c=float(np.median(w[H-2:H+3,H-2:H+3])); ring=np.r_[w[:3].ravel(),w[-3:].ravel(),w[:,:3].ravel(),w[:,-3:].ravel()]; bgd=float(np.median(ring)); g=(w>(c+bgd)/2).astype(np.uint8); n,Lb,s,_=cv2.connectedComponentsWithStats(g,connectivity=4); l=Lb[H,H]
        if not l: out.setdefault(i,[]).append((c-bgd,-1,0,0,0,1,9)); continue
        m=(Lb==l).astype(np.uint8); K=lambda q:cv2.dilate(m,np.ones((q,q),np.uint8))>0; o=K(9)&~K(5); Y,X=np.mgrid[-H:H+1,-H:H+1]; a=((np.arctan2(Y,X)+np.pi)/(np.pi/4)).astype(int)%8; b=float(w[m>0].mean()); side=min([b-w[o&(a==q)].mean() if (o&(a==q)).any() else -1 for q in range(8)]); sh=float(b-w[K(5)&~K(3)].mean())
        ct=max(cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea); ar=max(cv2.contourArea(ct),1); rect=cv2.minAreaRect(ct)[1]; touch=float((m[0].any()+m[-1].any()+m[:,0].any()+m[:,-1].any())); out.setdefault(i,[]).append((b-bgd,side,sh,4*np.pi*ar/cv2.arcLength(ct,True)**2,ar/max(rect[0]*rect[1],1),touch,m.sum()*PX*PX/A))
    return pd.DataFrame({i:np.median(v,0) for i,v in out.items()},index=["bright","side","sharp","round","square","touch","grow"]).T
if __name__=="__main__":
    L=pd.read_parquet(IMG+"links_clean.parquet"); ids=json.load(open(IMG+"ids67.json")); k={ids[i] for i in json.load(open(IMG+"keep67.json"))}; f=feat(L); f["keep"]=[i in k for i in f.index]; f["net"]=L.groupby("id").apply(lambda h:np.hypot(h.px1.iloc[-1]-h.px0.iloc[0],h.py1.iloc[-1]-h.py0.iloc[0])*PX); f["n"]=[ids.index(i) for i in f.index]; print(f.groupby("keep").describe(percentiles=[.1,.5,.9]).T.unstack().round(2).to_string()); print(f.sort_values(["keep","bright"]).round(2).to_string()); f.to_parquet(IMG+"feat67.parquet")
