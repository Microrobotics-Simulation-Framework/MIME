"""verun.py glide SCENE POINT dt cell [T=.7] | hold SCENE ... (all points, CELLS) : form VE2 (frozen) on a judge's scene"""
import sys, os, json, time, numpy as np, scene8, scene9, resource
from api import make, told, held
def body(P, cell, p, L): P = np.array(P); k = dict(first=.003) if p == 'HARD' else {}; return make('box', cell, L=L, box=tuple(np.ptp(P, 0)), **k) if len(P) == 4 else make('disc', cell, L=L, R=float(np.hypot(*P[0])), **k)
os.makedirs('out', exist_ok=True)
if sys.argv[1] == 'glide':
    n, p = sys.argv[2:4]; dt, cell = map(float, sys.argv[4:6]); o = dict(v.split('=') for v in sys.argv[6:]); d = json.load(open('sc/%s.json' % n)); rho = scene9.POINT[p]; q0, V = np.array(d['q0']), np.array(d['V']); ra = scene9.ramp; t0 = time.time(); bd, room = body(d['rest'], cell, p, tuple(d['room'])); O = told(bd, room, rho, dt, float(o.get('T', .7)), lambda t: q0+ra(t)[0]*V, lambda t: ra(t)[1]*V)
    json.dump([{k: np.asarray(v).tolist() for k, v in r.items() if np.asarray(v).dtype.kind in 'fiub' and np.asarray(v).size < 40} for r in O], open('out/ve2-%s-%s-%g-%g.json' % (n, p, dt, cell), 'w')); print(n, p, dt, cell, 'F', np.round(O[-1]['F'], 2), {k: (round(float(v), 5) if np.asarray(v).size == 1 else '') for k, v in O[-1].items() if np.asarray(v).dtype.kind in 'fiu'}, round(time.time()-t0), 's', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, flush=True)
else:
    class Moved:
        def __init__(s, F, h, tau=0): s.F, s.h, s.tau = F, h, tau
        def __call__(s, x):
            y = np.atleast_2d(x)-s.h; u = s.F(y)
            for _ in range(3 if s.tau else 0): u = s.F(y-s.tau*u)
            return u
    for n in sys.argv[2:]:
        d = json.load(open('sc/%s.json' % n)); b = d['bodies'][0]; h = np.array(d['shift'])
        for p in ('FLAGSHIP', 'HARD'):
            F = scene8.Field('st/%s-%s-start.npz' % (d['flow'], p))
            for cell in [float(c) for c in os.environ.get('CELLS', '1 .5').split()]:
                bd, room = body(b['rest'], cell, p, tuple(d['room'])); f = held(bd, room, (*b['pose']['c'], b['pose']['th']), scene9.POINT[p]/.05, d['hold']['V'], old=Moved(F, h, d.get('carry', 0))); print(json.dumps(dict(who='ve2', scene=n, point=p, cell=cell, k={}, F=dict(hold=np.asarray(f)[:2].tolist()), sec=0, gib=0)), flush=True)
