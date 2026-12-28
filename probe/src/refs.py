"""several references at once: python refs.py N job job ..; job = scene:density:level[:key=value..]"""
import sys, os, subprocess, time
import aref, ale, scenes   # sent along
os.makedirs('out', exist_ok=True); J = sys.argv[2:]; run = []; bad = 0; t0 = time.time()
while J or run:
    for p, j, f in run[:]:
        if p.poll() is not None: run.remove((p, j, f)); bad += p.returncode != 0; print(j, 'code', p.returncode, 'at', round(time.time()-t0), flush=True)
    while J and len(run) < int(sys.argv[1]): j = J.pop(0); q = j.split(':'); n = 'out/ref_'+'_'.join(q[:3]); f = open(n+'.log', 'w'); run.append((subprocess.Popen([sys.executable, 'aref.py', n+'.json', 'scene='+q[0], 'rho='+q[1], 'lev='+q[2]]+q[3:], stdout=f, stderr=subprocess.STDOUT), j, f))
    time.sleep(1)
sys.exit(bad > 0)
