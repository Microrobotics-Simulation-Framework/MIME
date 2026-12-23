"""python g6.py OUT.jsonl steps|wild: static solves of a cylinder over a wall at one place of its path.  steps: just before and just after a change of the level set (1e-9 apart), beta .125 and .0625.  wild: one place, several depths and settings"""
import sys, json, os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_k, '1')
import numpy as np, cases25 as C, model as M
R = C.R; XY = {'slide': ((1., 0.), 0), 'squeeze': ((0., 1.), 0), 'rotate': ((0., 0.), 1)}
def case(x, g): return dict(letter='x', eq='stokes', box=C.box(-18, 18, 0, 24), bodies=[C.rigid(C.disc((x, R + g), R))], motions={k: {0: v} for k, v in XY.items()}, axes=((1., 0.), (0., 1.)), report='')
place = {'S6e.slide': lambda s: case(-1 + s, .01), 'S6e.press': lambda s: case(0., .1 * 10 ** -s)}       # s: time on the slide; decades of gap on the press, 0.1 to 0.01
def key(k, s, p, b): return b''.join(np.sort(z[:, 0] * 2 ** 26 + z[:, 1]).tobytes() for z in M.Scene(place[k](s), p, {**M.OPT, 'beta': b}).cells())
def solve(k, s, p, kw): r, _ = M.static(place[k](s), p, **kw); return [[*q['F'], q['T']] for q in r], r[0]
def put(z): open(sys.argv[1], 'a').write(json.dumps(z) + '\n'); print({k: v for k, v in z.items() if k != 'A'}, np.round(np.array(z['A']).reshape(-1), 4).tolist(), flush=True)
def steps(a):
    k, j, b, first = a; p = C.poses(k)[j]; s, st = first, .004; q = key(k, s, p, b); n = 0
    while n < 2 and s < 1.9:
        y = key(k, s + st, p, b)
        if y != q:
            lo, hi = s, s + st
            while hi - lo > 1e-9:
                m = .5 * (lo + hi)
                if key(k, m, p, b) == q: lo = m
                else: hi = m
            for side, x in (('before', lo), ('after', hi)): A, r = solve(k, x, p, dict(BASE, beta=b)); put(dict(case=k, pose=j, beta=b, change=n, first=first, side=side, s=x, levels=r['levels'], n=r['unknowns'], A=A))
            n += 1; q = key(k, hi + 1e-6, p, b); s = hi + 1e-6
        else: s += st
        if k == 'S6e.press' and s > .99: break
LOOSE = dict(qtol=1e-4, ng=6, r=1e6, stop=1e-9)
def one(a):
    j, s = a; p = C.poses('S6e.slide')[j]; T = dict(qtol=1e-6, ng=8, r=1e4, stop=1e-10)
    for kw in [LOOSE] + [{**LOOSE, k: T[k]} for k in T] + [T] + [{**T, k: LOOSE[k]} for k in T] + [{**LOOSE, 'ng': 8, 'qtol': 1e-6}]:
        A, r = solve('S6e.slide', s, p, kw); put(dict(pose=j, s=s, set=kw, levels=r['levels'], n=r['unknowns'], its=r.get('iters'), stop=r.get('stop_reached'), piv=r.get('least_pivot'), A=A))
def wild(a):
    j, s = a; p = C.poses('S6e.slide')[j]
    for kw in [dict(K_max=q) for q in range(8)] + [dict(ng=16), dict(r=1e10), dict(r=1e10, ng=16), dict(qtol=1e-4, ng=6, r=1e6, stop=1e-9), dict(beta=.0625), dict(kappa=16.), dict(direct=1)]:
        try: A, r = solve('S6e.slide', s, p, kw); put(dict(pose=j, s=s, set=kw, levels=r['levels'], n=r['unknowns'], its=r.get('iters'), stop=r.get('stop_reached'), piv=r.get('least_pivot'), A=A))
        except Exception as e: print(j, s, kw, repr(e), flush=True)
BASE = LOOSE if 'loose' in sys.argv else {}
if __name__ == '__main__':
    import multiprocessing as mp
    T = [(k, j, b, f) for f in (.2, .6) for k in place for j in range(6) for b in (.125, .0625)] if sys.argv[2] == 'steps' else [(2, 1.775), (0, 1.675), (3, 1.425), (5, 1.425), (2, 1.725), (1, .725)]
    with mp.get_context('spawn').Pool(4, maxtasksperchild=2) as P: P.map(steps if sys.argv[2] == 'steps' else one if sys.argv[2] == 'one' else wild, T, chunksize=1)
