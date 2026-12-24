import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
import numpy as np, cases25 as C, motion
import soft
out = sys.argv[1]
kw = {k: v for k, v in (a.split('=') for a in sys.argv[2:])}
p = int(kw.pop('p', 0))
dt = float(kw.pop('dt', 0.04))
T = float(kw.pop('T', 0.48))
case = kw.pop('case', 'S6c.stadium.rho0.3')
opt = {k: float(v) for k, v in kw.items()}
t1 = time.time()
r = motion.run(C.CASES[case], C.poses(case)[p], dt=dt, steps=round(T / dt), arm='N0', **opt)[0]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
json.dump(dict(p=p, dt=dt, case=case, opt=opt, ok=r['stop_reached'], **{k: r[k] for k in ('t', 'c', 'th', 'U', 'Om', 'E')}), open(out, 'w'))
print(os.path.basename(out), len(r['c']), 'steps', round(time.time() - t1), 's')
