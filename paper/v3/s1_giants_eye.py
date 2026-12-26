"""Blind sheets: 40 random giant pairs and 10 decoys (second picture = another giant of similar length)."""
import numpy as np,pandas as pd,cv2
O="C:/Users/miche/iceberg-drift/raw/s1/giants/"; z=pd.read_parquet(O+"result.parquet"); z=z[z.why=="ok"].set_index("n"); P=pd.read_parquet(O+"pairs.parquet"); rg=np.random.default_rng(11); pick=list(rg.choice(z.index,50,replace=False)); A=[(n,n,1) for n in pick[:40]]
for n in pick[40:]:
    o=[k for k in z.index if P.berg[k]!=P.berg[n]] if "berg" in P else [k for k in z.index if P.seg[k].split("/")[0]!=P.seg[n].split("/")[0]]; o=sorted(o,key=lambda k:abs(np.log(z.ln[k]/z.ln[n])))[:8]; A.append((n,int(rg.choice(o)),0))
A=[A[i] for i in rg.permutation(50)]
def crop(n,w,h):
    q=np.load(O+f"chips/{int(n)}.npz"); d=q[w].astype(np.float32); c=q["c0" if w=="a" else "c1"]; d=cv2.copyMakeBorder(d,150,150,150,150,cv2.BORDER_CONSTANT); x,y=int(c[0])+150,int(c[1])+150; return cv2.resize((np.clip((d[y-h:y+h+1,x-h:x+h+1]+2)/4.5,0,1)*255).astype(np.uint8),(230,230),interpolation=cv2.INTER_AREA)
for s in (0,1):
    im=np.full((7*255,4*480,3),40,np.uint8)
    for k in range(25):
        n,m,_=A[s*25+k]; h=int(min(z.ln[n]*.9/.4+18,140)); r,c=divmod(k,4); y,x=r*255,c*480; cv2.putText(im,f"#{s*25+k}",(x+3,y+17),0,.55,(255,255,255),1); im[y+22:y+252,x:x+230]=crop(n,"a",h)[...,None]; im[y+22:y+252,x+234:x+464]=crop(m,"b",h)[...,None]
    cv2.imwrite(f"C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/giants{s}.png",im)
pd.DataFrame(A,columns=["n","m","true"]).to_json("C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/fig/giants_key.json"); print("pairs ok",len(z))
