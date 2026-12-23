"""Adds the shape of the along-path misses (moving bergs, all four windows) to the force map's misses.json.  python shape_card.py MODEL misses.json"""
import sys, json, numpy as np
from coastal import R,past
from miss_shape import gm
V,out=sys.argv[1:3]; S={}
for h,L,W in ((30,300,20),(90,700,50)):
    A=[]
    for w in "ABCF":
        z=dict(np.load(f"{R}stopgo/detail_x_{w}_{w}_m_{V}{'' if h==30 else '_d90'}.npz",allow_pickle=True)); P=past(z["seg"],z["day0"],z["x0"]); k=np.hypot(*P.T)>=15; e=P[k]/np.hypot(*P[k].T)[:,None]; r=z["xe"][k]-gm(z["cl"][k].astype(float)); A.append(np.c_[(r*e).sum(1),r[:,1]*e[:,0]-r[:,0]*e[:,1]])
    A=np.concatenate(A); v=A[:,0]; miss=np.hypot(*A.T); ed=np.arange(-L-W/2,L+W,W); n=np.histogram(v,ed)[0]/len(v)*100
    S[h]=dict(n=len(v),w=W,L=L,bins=[round(float(q),2) for q in n],mean=round(float(v.mean()),1),sd=round(float(v.std()),1),side=round(float(A[:,1].mean()),1),half=round(100*float(np.mean(np.abs(v-v.mean())<v.std()/2))),huge=round(100*float(np.mean(np.abs(v-v.mean())>3*v.std())),1),med=round(float(np.median(miss)),1),avg=round(float(miss.mean()),1))
    assert len(n)==2*L//W+1 and n.sum()>95, (len(n),n.sum())
    print(h,{k:q for k,q in S[h].items() if k!="bins"},"off chart %.1f%%"%(100-n.sum()))
d=json.load(open(out,encoding="utf-8")); d["shape"]=S; json.dump(d,open(out,"w",encoding="utf-8"),separators=(",",":"),ensure_ascii=False)
