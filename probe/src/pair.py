"""python pair.py SCENE OUT steps=.. -- keys of run 1 -- keys of run 2 ...: the same scene by several codes, one after another on one machine"""
import sys, subprocess, json, numpy as np, time
a=" ".join(sys.argv[3:]).split("--"); base=a[0].split(); R=[]
for i,k in enumerate(a[1:]):
    f="%s_%d.json"%(sys.argv[2],i); print("=====",k,flush=True); t=time.time(); p=k.split(); prog=[q for q in p if q.endswith(".py")] or ["run.py"]; p=[q for q in p if not q.endswith(".py")]
    subprocess.run([sys.executable,"-W","ignore",prog[0],sys.argv[1],f,*base,*p])
    try: d=json.load(open(f))["rows"][1:]; R.append(np.array([q["force"] for q in d]))
    except Exception as e: print("no result",e); R.append(None); continue
    if R[0] is not None:
        for j in range(min(len(R[0]),len(R[-1]))): print("step",j+1,"force and torque off run 0, share of its size:",*["%.2e"%(np.linalg.norm(R[-1][j][s]-R[0][j][s])/np.linalg.norm(R[0][j][s])) for s in (slice(0,3),slice(3,6))],flush=True)
    print("run took %.0f s"%(time.time()-t),flush=True)
