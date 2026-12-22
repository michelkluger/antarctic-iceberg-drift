"""OSI-455 daily ice motion (raw/icemotion/YYYYMMDD.nc) -> one array, raw/icemotion.npz. Grid axes point the same way as EPSG:3031 (both polar, 0 E up)."""
import sys, glob, os, numpy as np, netCDF4, pandas as pd
RAW=sys.argv[1]; F=sorted(glob.glob(RAW+"/icemotion/*.nc")); D=[];V=[];G=[];bad=0
for i,f in enumerate(F):
    try:
        z=netCDF4.Dataset(f)
        if i==0: x,y=np.asarray(z["xc"][:]),np.asarray(z["yc"][:]); print(z["xc"].units,x[:3],y[:3],z["dX"].units,z["dX"].long_name,"|",z["dY"].long_name,z["dX"].shape,[(k,getattr(z[k],"grid_mapping_name",None),getattr(z[k],"proj4_string",None)) for k in z.variables if "ambert" in k or "crs" in k.lower()])
        q=lambda k: np.ma.filled(z[k][0].astype("f4"),np.nan)
        V.append(np.stack([q("dX"),q("dY")],-1).astype("f2")); G.append(np.asarray(z["status_flag"][0]).astype("u1")); D.append((pd.Timestamp(os.path.basename(f)[:8])-pd.Timestamp("1976-01-01")).days); z.close()
    except Exception as e: bad+=1; print(f,e)
np.savez_compressed(RAW+"/icemotion.npz",x=x,y=y,day=np.array(D),v=np.array(V),flag=np.array(G)); print("days",len(D),"bad",bad,np.unique(G[200],return_counts=True))
