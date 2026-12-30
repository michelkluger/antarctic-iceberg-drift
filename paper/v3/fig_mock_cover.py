"""Mockups: other ways to show fig 3a (share of nearby ice motion by ice cover). Same 427 radar pairs and estimate as s1_lock.py."""
exec(open("C:/Users/miche/iceberg-drift/paper/v3/figs.py",encoding="utf-8").read().split("\ndef tracks():")[0])
A=pd.read_parquet("C:/Users/miche/iceberg-drift/raw/s1/giants_new/lock.parquet"); A=A[A.ice.notna()].reset_index(drop=True); print(len(A),"pairs"); rg=np.random.default_rng(1)
st=lambda q,p:np.r_[q[p[0]],q[p[1]]]; ICE,BERG=("cxb","cyb"),("bx","by"); INS={"maps":[("cxr","cyr")],"wind":[("wx","wy"),("wxr","wyr")]}
def fit(q,ins="maps"):
    n=len(q); one=np.c_[np.r_[np.ones(n),np.zeros(n)],np.r_[np.zeros(n),np.ones(n)]]; Z=np.c_[np.stack([st(q,k) for k in INS[ins]],1),one]; X=st(q,ICE); X=Z@np.linalg.lstsq(Z,X,rcond=None)[0]; return np.linalg.lstsq(np.c_[X,one],st(q,BERG),rcond=None)[0][0]
def ci(q,ins="maps",B=1000):
    G=[g for _,g in q.groupby("family")]; return np.percentile([fit(pd.concat([G[i] for i in rg.integers(0,len(G),len(G))]),ins) for _ in range(B)],[2.5,97.5])
C=[("86–95%",A[A.ice<.95]),("95–98%",A[(A.ice>=.95)&(A.ice<.98)]),("98% or more",A[A.ice>=.98])]; COL=["#8fbbd9","#1f77b4","#0c3a5a"]
S={i:[(fit(q,i),*ci(q,i)) for _,q in C] for i in INS}; print({k:np.round(v,2).tolist() for k,v in S.items()}); assert np.allclose([s[0] for s in S["maps"]],[.58,.76,.94],atol=.006)
def done(fig,n): fig.savefig(D+f"fig3a_mock_{n}.png",dpi=220); plt.close(fig)
T="The denser the ice, the closer icebergs follow"
# A arrows: ice moves 10 km, how far does the iceberg go
f=plt.figure(figsize=(4.8,3.3)); a=f.add_axes([.21,.13,.75,.75])
for i,((l,_),(v,lo,hi)) in enumerate(zip(C,S["maps"])):
    kw=dict(arrowstyle="-|>,head_width=.32,head_length=.6",shrinkA=0,shrinkB=0); a.annotate("",(10,i-.17),(0,i-.17),arrowprops=dict(kw,color="#b9c3c9",lw=5)); a.annotate("",(10*v,i+.15),(0,i+.15),arrowprops=dict(kw,color=OBS,lw=5)); a.plot([10*lo,10*hi],[i+.36]*2,color=OBS,lw=1.2); a.text(10*v+.25,i+.15,f"{10*v:.1f} km",va="center",fontsize=9,fontweight="bold")
a.text(.05,-.36,"nearby ice moves 10 km",color=SEC,va="bottom"); a.text(.05,.43,"icebergs move with it",color=OBS,va="top"); a.set_yticks(range(3),[l for l,_ in C]); a.set_ylabel("Ice cover"); a.tick_params(axis="y",length=0,labelcolor=INK); a.set_ylim(2.6,-.65); a.set_xlim(0,11.6); a.set_xticks([0,5,10]); a.set_xlabel("Distance (km)"); panel(a,"",T,x=-.03); done(f,"A")
# B fan: three lines on one plot
f=plt.figure(figsize=(4.8,3.6)); a=f.add_axes([.12,.13,.62,.77]); X=np.array([0,10])
for (l,_),(v,lo,hi),c in zip(C,S["maps"],COL): a.fill_between(X,X*lo,X*hi,color=c,alpha=.16,lw=0); a.plot(X,X*v,color=c,lw=2.4); a.text(10.2,10*v,l,va="center",fontsize=8)
a.plot(X,X,color=SEC,lw=.9,ls=(0,(4,3))); a.text(10.2,10.35,"moves fully with the ice",va="center",color=SEC,fontsize=7); a.set_xlim(0,10); a.set_ylim(0,11); a.set_xlabel("Nearby ice moves (km)"); a.set_ylabel("Icebergs move with it (km)"); panel(a,"",T,x=-.03); done(f,"B")
# C every pair, three small plots
f=plt.figure(figsize=(7.09,2.9)); L=16
for i,((l,q),(v,lo,hi)) in enumerate(zip(C,S["maps"])):
    a=f.add_axes([.07+.315*i,.17,.285,.285*7.09/2.9]); x,y=[np.r_[q[p[0]]-q[p[0]].mean(),q[p[1]]-q[p[1]].mean()] for p in (ICE,BERG)]; a.plot(x,y,"o",ms=2.8,color=OBS,alpha=.4,mew=0); a.plot([-L,L],[-L,L],color=SEC,lw=.8,ls=(0,(4,3))); a.plot([-L,L],[-L*v,L*v],color=INK,lw=1.8); a.set_xlim(-L,L); a.set_ylim(-L,L); a.set_xticks([-10,0,10]); a.set_yticks([-10,0,10],None if i==0 else [""]*3); out=(np.maximum(abs(x),abs(y))>L).sum(); print("C",l,len(q),"pairs, values outside the frame",out)
    a.text(-L*.94,L*.94,f"share {v:.2f}",va="top",fontsize=9,fontweight="bold"); a.set_xlabel("Nearby ice motion (km/day)"); panel(a,"",f"Ice cover {l}",x=-.05)
    if i==0: a.set_ylabel("Iceberg motion (km/day)",labelpad=1)
done(f,"C")
# D sliding window over cover, 120 pairs at a time
f=plt.figure(figsize=(4.8,3.6)); a=f.add_axes([.12,.13,.84,.77]); q=A.sort_values("ice").reset_index(drop=True); W=120; ST=range(0,len(q)-W+1,20); xm=[q.ice[s:s+W].mean()*100 for s in ST]  # mean: cover is stored in whole percents, medians repeat
for ins,c,ls,l in (("maps",OBS,"-","estimate with ice maps"),("wind",CTL,(0,(4,2)),"estimate with wind")):
    v=[fit(q[s:s+W],ins) for s in ST]; e=np.array([ci(q[s:s+W],ins,400) for s in ST]); a.fill_between(xm,*e.T,color=c,alpha=.15,lw=0); a.plot(xm,v,color=c,ls=ls,lw=2,label=l); print("D",ins,np.round(xm,1).tolist(),np.round(v,2).tolist())
a.axhline(1,color=SEC,lw=.8,ls=(0,(4,3))); a.text(xm[0],1.02,"moves fully with the ice",color=SEC,va="bottom"); a.set_ylim(0,1.35); a.set_xlabel("Ice cover (%)"); a.set_ylabel("Share of the nearby ice motion"); a.legend(loc="lower right"); a.grid(axis="y"); panel(a,"",T,x=-.03); done(f,"D")
