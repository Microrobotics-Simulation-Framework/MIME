"""A magnetised soft block turns into a steady even field.  python turn.py key=value ..   The law: energy a volume -B . (F m0): its work for each slope of the speed is S = B (F m0)^T. No push on places."""
import sys, os, json, time, numpy as np, scene3 as sc
from march3 import March
kv = dict(v.split('=', 1) for v in sys.argv[1:]); ev = lambda k, d: eval(kv[k]) if k in kv else d
half, c, G, rho, q, dt, T = (1., .8, .6), (3.87, 3., 3.06), ev('G', 1000.), ev('rho', .01), ev('q', 6.5), ev('dt', .1), ev('T', 1.); m0, B = np.array([1., 0, 0]), q * np.array([0., 0, 1])
M = March(dict(name='s', room=[8., 6, 6], bodies=[sc.box('s', 1, c, half)]), [G], rho, None, **{k: ev(k, d) for k, d in dict(h=1., near=(.05, .15), n=5, nr=5, its=8, tol=1e-3, mh=.5, ct=3e-6).items()})
class Law:
    def __call__(s, X, of, t): return np.zeros_like(X)
    def slope(s, X, of, t, F): return B[None, :, None] * (F @ m0)[:, None, :]
law = Law(); rows = []; os.makedirs('out', exist_ok=True); tag = kv.get('tag', 'turn')
for i in range(int(round(T / dt))):
    r = M.step(dt, law); F = np.tensordot(M.Va, M.F, 1) / M.Va.sum(); e = [float(M.Va @ (M.F @ m0) @ B)]; X = M.Xa * (1 if not M.m.mir else 1); y = M.x - (M.Va @ M.x) / M.Va.sum(); th = float(np.arctan2(M.Va @ (M.Xa[:, 0] * y[:, 2] - M.Xa[:, 2] * y[:, 0]), M.Va @ (M.Xa[:, 0] * y[:, 0] + M.Xa[:, 2] * y[:, 2]))); r.update(th=th, mag=e[0]); rows.append(r)
    print(' '.join('%s %.5g' % (k, r[k]) for k in ('t', 'th', 'mag', 'work', 'E', 'K_body', 'K_water', 'lost', 'num', 'bal', 'strain', 'det', 'mapgap', 'dmin', 'vol', 'sec', 'mem')), 'it', r['it'], 'ch', np.array(r['ch']).round(5), 'c', np.round(r['b0']['c'], 5), 'N', r['N'], flush=True); json.dump(dict(args=sys.argv[1:], rows=rows), open('out/%s.json' % tag, 'w'))
