"""Sectors used for the weak-spot map: Weddell, East Antarctica, Ross, Amundsen-Bellingshausen, north of 60S."""
import numpy as np
SEC=["Weddell","East Antarctica","Ross","Amundsen-Bellingshausen","North of 60S"]
def sector(x):                                                                  # 0..4; longitude from polar stereographic km
    lon=np.degrees(np.arctan2(x[:,0],x[:,1])); s=np.select([(lon>=-60)&(lon<0),(lon>=0)&(lon<160),(lon>=160)|(lon<-130)],[0,1,2],3); return np.where(np.hypot(*x.T)>3340,4,s)
assert list(sector(np.array([[-500,1500.],[1500,500],[-100,-1500],[-1500,-300],[0,3500]])))==[0,1,2,3,4]
