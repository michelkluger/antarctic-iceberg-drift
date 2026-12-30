# Drift implied by the final blind model (29 numbers, fitted to 2019): the velocity at which all mean forces balance, averaged over the 12 months. Same formula as feats() in scripts/experiments_blind.py. Run from fig2_map.py.
import warnings; sys.path.insert(0,R+"scripts"); from seaice import Ice
def grid(A_,x):                                     # bilinear on the 10 km grid
    u,v_=np.clip((x[:,0]+5000)/10,0,999.999),np.clip((x[:,1]+5000)/10,0,999.999); i,j=u.astype(int),v_.astype(int); a_,b_=u-i,v_-j; return (1-a_)*(1-b_)*A_[j,i]+a_*(1-b_)*A_[j,i+1]+(1-a_)*b_*A_[j+1,i]+a_*b_*A_[j+1,i+1]
def drift(x):
    T_=R+"out/forces/blind_test/"; c_=np.load(T_+"exp_G_G_m_fit.npz",allow_pickle=True)["c"]; assert len(c_)==29; z=np.load(T_+"exp_G_G_bm.npz"); K=len(z["CF"]); Mx=np.zeros_like(x)
    for s in range(0,len(x),4000): p=np.exp(-((x[s:s+4000,0,None]-z["CF"][:,0])**2+(x[s:s+4000,1,None]-z["CF"][:,1])**2)/(2*z["SIG"]**2)); Mx[s:s+4000]=np.c_[p@z["c"][:K],p@z["c"][K:2*K]]
    B_=np.load(R+"raw/bathy/depth_3031_10km.npz"); g3=lambda k: grid(np.nan_to_num(B_[k].astype(float)),x); hs=g3("hs"); s1=np.c_[g3("gx"),g3("gy")]/50; s2=np.c_[-s1[:,1],s1[:,0]]; sh=np.exp(-np.clip(hs,0,None)/500); near=(hs<2000)&(np.hypot(*x.T)<3333)
    zi=np.load(R+"raw/icemotion.npz"); ti=pd.Timestamp("1976-01-01")+pd.to_timedelta(zi["day"],"D"); ok=(ti.year>=1991)&(ti.year<=2019); ic=Ice(R+"raw"); yi=ic.month//12; oc=(yi>=1979)&(yi<=2019); XI,YI=zi["x"],zi["y"]; Xg,Yg=np.meshgrid(XI,YI); vi=zi["v"]
    a_=np.clip(np.round((Xg-ic.xg[0])/(ic.xg[1]-ic.xg[0])).astype(int),0,len(ic.xg)-1); b_=np.clip(np.round((Yg-ic.yg[0])/(ic.yg[1]-ic.yg[0])).astype(int),0,len(ic.yg)-1); out=[]
    from scipy.interpolate import RegularGridInterpolator as RGI
    for k in range(12):
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); q_=np.nan_to_num(np.nanmean(vi[ok&(ti.month==k+1)].astype(np.float32),0)); cc=np.nan_to_num(np.nanmean(ic.c[oc&(ic.month%12==k)],0))
        F_=q_*cc[b_,a_][...,None]; o_=np.argsort(YI); u=RGI((YI[o_],XI),F_[o_],bounds_error=False,fill_value=0.0)(x[:,::-1]) if XI[1]>XI[0] else RGI((YI[o_],XI[::-1]),F_[o_][:,::-1],bounds_error=False,fill_value=0.0)(x[:,::-1])
        s=((k+1)%12)//3; d=np.r_[0,0] if s==0 else c_[11+2*(s-1):13+2*(s-1)]     # 0 Dec-Feb ... 3 Sep-Nov
        f_=Mx*(c_[0]+near*c_[17+s])[:,None]+s1*(c_[1]+d[0])+s2*(c_[2]+d[1])+u@c_[25:29].reshape(2,2).T
        A_=c_[3:7].reshape(2,2)+sh[:,None,None]*c_[7:11].reshape(2,2)+c_[21:25].reshape(2,2); out.append(np.linalg.solve(-A_,f_[...,None])[...,0])
    return np.mean(out,0)
