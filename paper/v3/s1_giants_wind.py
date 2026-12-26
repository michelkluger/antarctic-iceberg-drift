"""Does wind push the ice past the giants? Rule in PREREG."""
import numpy as np,pandas as pd
from pyproj import Transformer
R="C:/Users/miche/iceberg-drift/"; z=pd.read_parquet(R+"raw/s1/giants/pace.parquet"); z=z[z.cxb.notna()].reset_index(drop=True); INV=Transformer.from_crs(3031,4326,always_xy=True); lo,la=INV.transform(z.px.values*1e3,z.py.values*1e3)
wz=[np.load(R+f"raw/wind/era5_{y}.npz") for y in range(2015,2022)]; wd=np.concatenate([q["day"] for q in wz]); wu,wv=[np.concatenate([q[c] for q in wz]) for c in "uv"]; wla,wlo=wz[0]["lat"],wz[0]["lon"]; assert (np.diff(wd)==1).all(); print("wind",wu.shape,"grid step",wla[1]-wla[0],wlo[1]-wlo[0])
def wind(off):
    i=abs(wla[:,None]-la).argmin(0); j=np.round((lo%360)/(wlo[1]-wlo[0])).astype(int)%len(wlo); r=np.radians(lo); o=[]
    for n in range(len(z)): d=np.arange(int(z.t0[n]),int(z.t0[n]+z.dt[n])+1)+off-wd[0]; o.append((wu[d,i[n],j[n]].mean(),wv[d,i[n],j[n]].mean()))
    u,v=np.array(o,float).T; return (u*np.cos(r)+v*np.sin(r))+1j*(-u*np.sin(r)+v*np.cos(r))
B=z.bx.values+1j*z.by.values; C=z.cxb.values+1j*z.cyb.values; W,W1=wind(0),wind(365); fam=z.family.values; ix=[np.flatnonzero(fam==k) for k in np.unique(fam)]; rg=np.random.default_rng(7); DR=[np.concatenate([ix[a] for a in rg.integers(0,len(ix),len(ix))]) for _ in range(2000)]
ci=lambda f:np.percentile([f(k) for k in DR],[2.5,97.5]).round(3); al=np.arange(len(z)); print("pairs",len(z),"families",len(ix),"median wind m/s",np.median(abs(W)).round(1))
cr=lambda k,w:np.linalg.lstsq(np.c_[w[k],np.ones(len(k))],(C-B)[k],rcond=None)[0][0]
for n,w in (("wind",W),("CONTROL wind next year",W1)): s=cr(al,w); print(f"1 gap on {n}: downwind {s.real:.3f} {ci(lambda k:cr(k,w).real)} km/day per m/s, across (+ left) {s.imag:.3f} {ci(lambda k:cr(k,w).imag)}, turning {np.degrees(np.angle(s)):.0f} deg, explained {np.corrcoef(np.r_[(w*s).real,(w*s).imag],np.r_[(C-B).real,(C-B).imag])[0,1]**2:.2f}")
print("  downwind, real minus control",ci(lambda k:cr(k,W).real-cr(k,W1).real))
for n,y in (("ice",C),("giant",B)): f=lambda k:np.linalg.lstsq(np.c_[W[k],np.ones(len(k))],y[k],rcond=None)[0][0]; s=f(al); print(f"  {n} on wind: size {abs(s):.3f} km/day per m/s ({abs(s)/86.4*100:.1f}% of wind) {ci(lambda k:abs(f(k)))} turning {np.degrees(np.angle(s)):.0f}")
def sl(k,w=None):          # real slope on ice, free x and y intercepts, wind with free turning
    n=len(k); e,o=np.ones(n),np.zeros(n); c=[np.r_[C[k].real,C[k].imag],np.r_[e,o],np.r_[o,e]]
    if w is not None: c+=[np.r_[w[k].real,w[k].imag],np.r_[-w[k].imag,w[k].real]]
    return np.linalg.lstsq(np.stack(c,1),np.r_[B[k].real,B[k].imag],rcond=None)[0]
print(f"2 slope on ice alone {sl(al)[0]:.2f} {ci(lambda k:sl(k)[0])}")
for n,w in (("wind",W),("CONTROL wind next year",W1)): s=sl(al,w); print(f"  with {n}: ice {s[0]:.2f} {ci(lambda k:sl(k,w)[0])} rise {s[0]-sl(al)[0]:+.2f} {ci(lambda k:sl(k,w)[0]-sl(k)[0])}; wind coefficient {s[3]:.3f} {ci(lambda k:sl(k,w)[3])}")
h=np.median(abs(W))
for n,q in (("calm half",abs(W)<h),("windy half",abs(W)>=h)): f=lambda k:sl(k[q[k]])[0]; print(f"{n}: slope {f(al):.2f} {ci(f)} pairs {q.sum()} wind {np.median(abs(W[q])):.1f} m/s, median km/day ice {np.median(abs(C[q])):.1f} giant {np.median(abs(B[q])):.1f} gap {np.median(abs((C-B)[q])):.1f}")
f=lambda k:sl(k[(abs(W)>=h)[k]])[0]-sl(k[(abs(W)<h)[k]])[0]; print("windy minus calm",round(f(al),2),ci(f))
z["wx"],z["wy"]=W.real,W.imag; z.to_parquet(R+"raw/s1/giants/pace_wind.parquet")
