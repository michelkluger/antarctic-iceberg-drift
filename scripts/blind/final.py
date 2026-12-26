"""The chosen model, fitted to 2019, forecasting 2020 - April 2026 and May - December 2026. Rule in stopgo/PREREG.md, 'Blind rebuild'. Finished runs are reused."""
import os, sys, json, shutil, subprocess
R="C:/Users/miche/iceberg-drift/"; PYX="C:/Users/miche/.venvs/iceberg-sfi/Scripts/python"; C=json.load(open(R+"out/forces/blind/chosen.json")); T=R+"out/forces/blind_test/"; N=R+"out/forces/blind_new/"; os.makedirs(N+"logs",exist_ok=True)
fl=C["flags"]; stops="stops" in fl
def run(d,w,name,a,script="experiments_blind.py"):
    f=f"{R}out/forces/{d}/"+(f"exp_{w}_{w}_m_{name}.npz" if "fitonly" in a else f"detail_x_{w}_{w}_m_{name}.npz")
    if not os.path.exists(f):
        a=[x for x in a if x!="jax"] if "drag" in fl else a
        with open(f"{R}out/forces/{d}/logs/{w}_m_{name}.log","w") as h: r=subprocess.run([PYX,"-u",script,f"../out/forces/{d}",f"{w}_m_{name}",f"win={w}",*[x.replace("@",w) for x in a]],cwd=R+"scripts",stdout=h,stderr=subprocess.STDOUT)
        if r.returncode or not os.path.exists(f): print("FAIL",d,name); sys.exit(1)
    print("ok",d,name,flush=True)
run("blind_test","G","fit",fl+["days=30","fitonly"]); q=fl+["reuse=G_m_fit"]; ex=[]
if stops:
    t="testyr=2000-2009"
    for v in "01": run("blind_test","G",f"p0t{v}",q+[t,"days=30","np=100","step=30",f"p0set={v}"])
    for g in ("1","0.5","0.2"): run("blind_test","G",f"cal{g}",q+[t,"days=90","hz=60","np=100","step=30","p0cal=G_X_p0t".replace("G_X_",""),f"pgm={g},{g}"])
    r=subprocess.run(["uv","run","--no-project","--python","3.13","--with","pandas","--with","pyarrow","--with","scipy","--with","numpy","--with","pyproj","python","-W","ignore","cal.py",T,"G",""],cwd=R+"scripts/blind",capture_output=True,text=True); assert r.returncode==0,r.stderr[-800:]
    pg=r.stdout.split()[-1]; print("multipliers",pg,r.stderr.replace("\n"," | "),flush=True); ex=[f"pgm={pg}"]
def fore(d,w,hs,step):
    e=list(ex)
    if stops:
        for v in "01": run(d,w,f"p0x{v}",q2(w)+ex+[f"days={hs[0]}","step="+step,f"p0set={v}"])
        e+=["p0cal=p0x"]
    for h in hs: run(d,w,f"final_d{h}",q2(w)+e+[f"days={h}","step="+step])
q2=lambda w: fl+[f"reuse={w}_m_fit"]
fore("blind_test","G",(30,90),"15")
shutil.copy(R+"out/forces/new2026/fixes.parquet",N+"fixes.parquet"); mp=[x for x in fl if x.startswith("fixfrom")][0].split("@_")[1]
for a in ("m_fit",mp): shutil.copy(f"{T}exp_G_G_{a}.npz",f"{N}exp_M_M_{a}.npz"); shutil.copy(f"{T}exp_G_G_{a}.npz",f"{N}exp_M_{a if a!='m_fit' else 'M_m_fit'}.npz")
fore("blind_new","M",(28,91),"14"); print("FINALDONE")
