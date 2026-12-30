"""Seabed on a 2.5 km grid for drawing maps, from IBCSO v2 (500 m; older 10 km grid north of 50 S). Writes raw/bathy/map_depth_2500m.npz: ax, land (bool), d (depth smoothed over 7.5 km; shoals not joined to land removed per level: d1000, d2000)."""
import numpy as np, netCDF4
from pyproj import Transformer
from scipy import ndimage as nd
R="C:/Users/miche/iceberg-drift/raw/bathy/"; ax=np.arange(-4500,4500.1,2.5); X,Y=np.meshgrid(ax,ax); lo,la=Transformer.from_crs(3031,4326,always_xy=True).transform(X*1000,Y*1000)
ds=netCDF4.Dataset(R+"ibcso/IBCSO_v2_ice-surface_WGS84.nc"); v=[k for k in ds.variables if ds[k].ndim==2][0]; dy,dx=ds[v].dimensions; lat,lon=ds[dy][:].data.astype(float),ds[dx][:].data.astype(float); z=np.ma.filled(ds[v][:].astype("f4"),np.nan); print(v,z.shape,lat[[0,-1]],lon[[0,-1]])
i=np.clip(np.round((la-lat[0])/(lat[1]-lat[0])).astype(int),0,len(lat)-1); j=np.clip(np.round((lo-lon[0])/(lon[1]-lon[0])).astype(int),0,len(lon)-1); h=-z[i,j]
o=np.load(R+"depth_3031_10km.npz")["h"].astype(float); old=nd.map_coordinates(o,[(Y+5000)/10,(X+5000)/10],order=1); h=np.where((la<=-50)&np.isfinite(h),h,old)
land=h<=0; land=nd.binary_opening(land)|(land&(nd.uniform_filter(land.astype(float),5)>.15)); lh,nh=nd.label(~land); land=land|np.isin(lh,1+np.flatnonzero(nd.sum(~land,lh,range(1,nh+1))<400)); d=nd.gaussian_filter(np.clip(h,0,None),3); out={}   # no specks of sea inside land
s=(d<1000)|land; lb,n=nd.label(s); has=np.unique(lb[land]); big=1+np.flatnonzero(nd.sum(s,lb,range(1,n+1))*6.25>=5000); core=np.isin(lb,np.intersect1d(has[has>0],big))   # islands on a shelf under 5,000 km2 (South Sandwich, Balleny, Peter I, Bouvet) are drawn without depth lines, which would hide them
for L in (1000,2000):
    s=(d<L)|land; lb,n=nd.label(s); keep=np.unique(lb[core]); q=np.where(np.isin(lb,keep[keep>0])|~s,d,L+500)   # only the shelf joined to land or to an island
    lb,n=nd.label(~s); hole=np.isin(lb,1+np.flatnonzero(nd.sum(~s,lb,range(1,n+1))<2400)); out[f"d{L}"]=np.where(hole,L-1,q).astype("f4")                       # enclosed deep basins under 15,000 km2 get no outline (only Bransfield Strait is over 10,000): it reads like an island
np.savez_compressed(R+"map_depth_2500m.npz",ax=ax,land=land,d=d.astype("f4"),**out)
T=Transformer.from_crs(4326,3031,always_xy=True)
for n_,a_,b_ in (("South Orkney",-60.63,-45.5),("South Georgia",-54.4,-36.7),("Elephant",-61.1,-55.1),("King George",-62.0,-58.4),("Balleny, Young",-66.4,162.4),("Balleny, Sturge",-67.4,164.7),("Peter I",-68.8,-90.6),("Montagu",-58.4,-26.4),("Bouvet",-54.4,3.4),("Scott",-67.4,-179.9)):
    x,y=np.array(T.transform(b_,a_))/1000; D=np.hypot(X-x,Y-y); q=land&(D<60); s=(out["d1000"]<1000)&(D<60); print(f"{n_:16s} land {q.sum()*6.25:.0f} km2, nearest {D[land].min():.0f} km, shallower than 1000 m under the island {bool((out['d1000'][q]<1000).mean()>.9) if q.any() else None}, area under 1000 m within 60 km {s.sum()*6.25:.0f} km2")
