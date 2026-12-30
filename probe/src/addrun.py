"""addrun.py glide SCENE POINT dt cell [T=.7] [fault=skew] | wall SCENE POINT cell : FADEcut (frozen two.py, run9.py) on a judge's scene"""
import sys, os, json, time, math, resource, numpy as np, scene9
from two import held, march
from run9 import form
k, n, p = sys.argv[1:4]; o = dict(v.split('=') for v in sys.argv[4:] if '=' in v); a = [float(v) for v in sys.argv[4:] if '=' not in v]; d = json.load(open('sc/%s.json' % n)); rho = scene9.POINT[p]; t0 = time.time(); os.makedirs('out', exist_ok=True)
def body(P): P = np.array(P); return ('disc', dict(R=float(np.hypot(*P[0])))) if len(P) != 4 else ('box', dict(box=tuple(np.ptp(P, 0))))
if k == 'glide':
    dt, cell = a; kind, b = body(d['rest']); q0, V = np.array(d['q0']), np.array(d['V']); ra = scene9.ramp; s = form(kind, cell, rho/dt, L=tuple(d['room']), rho=rho, rb=0., **b)
    O = march(s, dt, float(o.get('T', .7)), lambda t: q0+ra(t)[0]*V, lambda t: ra(t)[1]*V, fault=o.get('fault')); f = 'out/add-%s-%s-%g-%g%s' % (n, p, dt, cell, o.get('fault', ''))
    json.dump([{k: np.asarray(v).tolist() for k, v in r.items()} for r in O], open(f+'.json', 'w')); print(f, 'F', np.round(O[-1]['F'], 2), 'n', O[-1]['n'], 'pts', O[-1]['pts'])
else: raise SystemExit('wall: see addwall.py')
print('sec %.0f, GB %.2f' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
