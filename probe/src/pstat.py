"""python pstat.py MODULE SEED NAME LEVEL K0 K1: the resistance at rest at the poses of steps K0..K1 of a path, times the speeds there; lattice as on the path. Is a jump of the force there without inertia too?"""
import sys, json, gzip, os, importlib, numpy as np, gen
from iface import pose, rate, nbody
from run import plain
mod, seed, n, lev, a, b = sys.argv[1], int(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:7]); M = importlib.import_module(mod); sc = next(s for s in gen.scenes(seed, True) if s['name'] == n); dt, N = gen.steps(sc)[lev]; o = []; os.makedirs('out', exist_ok=True); bare = {k: v for k, v in sc.items() if k not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}; bare.update(name='', group='', travel=0., probe=[])
for k in range(a, min(b, N)+1):
    t = k*dt; r = M.rest(bare, h=.4 if mod == 'coder' else 1., off=tuple(sc['off']), t=t, pts=None if mod == 'coder' else np.array([[1e-3, 1e-3]])); R = np.array(r['R']); q = rate(sc, t).ravel(); m = len(q); o.append((R[:m, :m]@q).tolist()); print(k, np.round(o[-1], 3).tolist(), flush=True)
gzip.open('out/%s_stat_%s_l%d.json.gz' % (mod, n, lev), 'wt').write(json.dumps(plain(dict(code=mod, kind='stat', scene=n, lev=lev, a=a, F=o))))
