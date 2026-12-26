"""whole paths. python pt.py z|r SCENES VARIANT|H LEVEL PLACES|1 [free]: driven with old flow in memory; free: both bodies as heavy as the fluid, constant load along the way"""
import sys, os, json, hashlib, time, traceback, numpy as np
from iface import *
import snap
def freed(sc, T=1.5):
    s = json.loads(json.dumps(sc)); n = nbody(s); q = np.array([p['v'] for p in s['paths']]); s['paths'] = []; m = 0.
    for k in range(n):
        p = np.array(next(z for z in s['solids'] if z['body'] == k)['rim'][0]); a, b = np.hypot(*(p[1]-p[0])), np.hypot(*(p[2]-p[1])); m = s['rho']*a*b; f = 8+4*m/T**2; s['paths'].append(dict(v=[0.]*3, a=[0.]*3, om=0., ph=0., free=dict(mass=m, inertia=m*(a*a+b*b)/12, load=(f*q[k]).tolist())))
    return s
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); m, N, v, L, pl = sys.argv[1:6]; fr = len(sys.argv) > 6; rows = []; fn = 'out/%spath_%s.json' % (m, hashlib.md5(' '.join(sys.argv).encode()).hexdigest()[:10])
    for n in N.split(','):
        sc, of = snap.get(n); 
        if n[0] == 'b':
            import gen; g = gen.one(1591673979, 'births', int(n[1:]), True); sc = dict(g); of = [g['off'], g['off2']]
        T = 1.5 if fr else sc['travel']; k = {0: 12, 1: 48}[int(L)] if fr else {0: 8, 1: 32, 2: 128}[int(L)]; dt = T/k if fr else 1/k; st = k if fr else int(round(T*k)); sc = snap.bare(freed(sc) if fr else sc)
        for p in pl.split('.'):
            t0 = time.time()
            try:
                if m == 'r': import ref; o = ref.path(sc, h=float(v), dt=dt, steps=st)
                else:
                    import zpot; off, h = snap.setup(v, of[int(p[1:])] if p[0] == 'o' else snap.PLACE[int(p)]); o = zpot.path(sc, h=h, off=tuple(off), dt=dt, steps=st, count=1, tell=False)
                r = dict(scene=n, var=v, lev=int(L), place=p, free=fr, F=np.array(o['F']).tolist(), pose=np.array(o['pose']).tolist(), q=np.array(o['q']).tolist(), iters=o.get('iters'), unknowns=o.get('unknowns'), matrix=o.get('matrix'), touched=o.get('touched'), cg=np.array(o['steps_cg']).tolist() if 'steps_cg' in o else None); rows.append(r); print(n, v, L, p, 'ok sec %.0f' % (time.time()-t0), r['iters'], r['unknowns'], flush=True)
            except Exception: print('ERROR', n, v, p, traceback.format_exc()[-900:], flush=True)
            json.dump(rows, open(fn, 'w'))
