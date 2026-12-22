import numpy as np
z=np.load(r"C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/dflex2.npz"); c,C,o,K=z["c"],z["cov"],int(z["OFF"]),z["KN"]; print("cov ok",np.isfinite(C).all(), C.shape)
A=np.zeros((len(K),len(c)))
for i in range(len(K)):
    for q in (0,3):
        A[i,o+q]-=.5
        if i: A[i,o+4*i+q]-=.5
y=A@c; V=A@C@A.T; print("depth  drag/day  se"); [print(int(k),round(a,3),round(b,3)) for k,a,b in zip(K,y,np.sqrt(np.diag(V)))]
np.savez(r"C:/Users/miche/AppData/Local/Temp/claude/s/410317975298/scratchpad/dtab.npz",K=K,y=y,V=V)
q=np.load("C:/Users/miche/iceberg-drift/out/forces/exp_A_A_mtc10d5f_past.npz",allow_pickle=True)["c"]; a,b=-(q[3]+q[6])/2,-(q[7]+q[10])/2; print("now: %.3f + %.3f exp(-h/500):"%(a,b),(a+b*np.exp(-K/500)).round(3).tolist())
