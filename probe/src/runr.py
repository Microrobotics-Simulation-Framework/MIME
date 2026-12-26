"""python runr.py rest|path NAMES H : fitted reference at one size"""
import sys, time, json, resource, traceback, numpy as np
import ref, fem, shape
from scn import *
kind, nm, hs = sys.argv[1:4]
for a in nm.split(','):
    sc = get(a); X, q = places(sc) if kind == 'rest' else grid(sc); n = len(q)
    for h in map(float, hs.split(',')):
        t = time.time(); f = 'r%s_%s_%g' % ('p' if kind == 'path' else '', a, h)
        try:
            if kind == 'rest': r = ref.rest(bare(sc), h=h, pts=X); s = Sum(q); store(f, key=s.key, n=s.n, sum=s(np.array(r['u'])[:, :n]), film=np.array(r['u'])[:, n:], X=X[n:], R=r['R'], miss=r['miss'], leak=r['leak'], reach=reaches(placed(sc, pose(sc, 0.)), nbody(sc)))
            else: dt, N, ev = when(sc); r = ref.path(bare(sc), h=h, dt=dt, steps=N, pts=X, every=ev); store(f, **pack(path_sums(sc, r['u'], r['tu'], X, q)), t=r['t'], tu=r['tu'], F=r['F'], q=r['q'], miss=r['miss'], leak=r['leak'], reach=reaches(placed(sc, pose(sc, 0.)), nbody(sc)))
            print(a, h, 'ok miss', r['miss'], 'sec %.0f' % (time.time() - t), 'peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
        except Exception as e: print('FAILED', a, h, repr(e)[:300], traceback.format_exc()[-300:], flush=True); store(f, refused=repr(e)[:200])
