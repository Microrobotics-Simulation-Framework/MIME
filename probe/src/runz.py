"""python runz.py rest|path|plant NAMES H,H"""
import sys, time, json, resource, traceback, numpy as np
import zpot, zpot_space, zpot_kern, vwarn
from scn import *
kind, nm, hs = sys.argv[1:4]


def cost(f, A):
    q = fill(A.S); return dict(work=f.sp.work, points0=f.sp.np, fill0=q['fill'], fillwork0=q['fillwork'], n0=A.n)


def add(C, c):
    for k, v in c.items(): C[k] = C.get(k, 0) + v


def rest(sc, h):
    X, q = places(sc); n = len(q); m = 3 * nbody(sc) + nend(sc); W = np.zeros((m, len(X), 2)); V = W.copy(); C = {}; t = [0.]
    def small(sp, L, k, Y, f, U): act = [j for j in range(m) if (j < 3 * nbody(sc) and j // 3 in set(sp.G.bod.tolist())) or (j >= 3 * nbody(sc) and j - 3 * nbody(sc) in sp.G.has)]; V[act] += vwarn.smaller(sp, L, k, Y, f, X)
    def todo(f, A): a = time.time(); o, c = vwarn.recheck(f, X); W.__iadd__(o); add(C, c); add(C, cost(f, A)); t[0] += time.time() - a
    b = time.time()
    with vwarn.Watch(todo if kind == 'rest' else (lambda f, A: None), small): r = zpot.rest(bare(sc), h=h, off=tuple(sc['off']), pts=X, count=False)
    s = Sum(q); store('z_%s_%g' % (sc['name'], h), key=s.key, n=s.n, sum=s(r['u'][:, :n]), dsum=s(W[:, :n]), dsq=s.sq(W[:, :n]), film=r['u'][:, n:], dfilm=W[:, n:], dsqs=s.sq(V[:, :n]), dsums=s(V[:, :n]), dfilms=V[:, n:], X=X[n:], R=r['R'], warn=r['warn'], marks=json.dumps(r['marks']), cost=json.dumps(C), sec=[time.time() - b, t[0]]); return r['marks'], C, t[0]


def path(sc, h):
    dt, N, ev = when(sc); X, q = grid(sc); nb = len(zpot.alive_bits(bare(sc))); cnt = [0]; W = {}; V = {}; C = {}; t = [0.]
    s_now = [0]
    def small(sp, L, k, Y, f, U):
        if s_now[0] % ev == 0: V[s_now[0]] = V.get(s_now[0], 0) + vwarn.smaller(sp, L, k, Y, f, X)[0]
    def todo(f, A):
        if f.sp.args[6] is None: return
        k = cnt[0] // nb + 1; cnt[0] += 1
        s_now[0] = k
        if k % ev == 0: a = time.time(); o, c = vwarn.recheck(f, X); W[k] = W.get(k, 0) + o[0]; add(C, c); add(C, cost(f, A)); t[0] += time.time() - a
    b = time.time()
    with vwarn.Watch(todo, small): r = zpot.path(bare(sc), h=h, off=tuple(sc['off']), dt=dt, steps=N, pts=X, every=ev, count=0)
    d = np.array([W[k] for k in sorted(W)]); D = {'d' + k: v for k, v in pack(path_sums(sc, d, r['tu'], X, q)).items()}; D.update({'s' + k: v for k, v in pack(path_sums(sc, np.array([V[k] for k in sorted(V)]), r['tu'], X, q)).items()}); store('zp_%s_%g' % (sc['name'], h), **pack(path_sums(sc, r['u'], r['tu'], X, q)), **D, t=r['t'], tu=r['tu'], F=r['F'], q=r['q'], warn=r['warn_each'], marks=json.dumps(r['marks']), cost=json.dumps(C), sec=[time.time() - b, t[0]]); return r['marks'], C, t[0]


def plant(sc, h):
    """a false flow planted in one cell of a solved field: the check must take it out again. One number a planted cell."""
    X, q = places(sc); n = len(q); cell = q[:, 0] // int(4 * h) * 1000 + q[:, 1] // int(4 * h); o = []
    def todo(f, A):
        base, _ = vwarn.recheck(f, X[:n]); G = f.sp.G; inn = kn_where(X[:n], G); rng = np.random.default_rng(5)
        for c in rng.permutation(len(f.sp.cell))[:6]:
            i, j = f.sp.cell[c]; m = inn & (cell == i * 1000 + j)
            if m.sum() < 5 * h * h: continue
            X0 = f.X.copy(); u = f(X[:n][m])[:, :2]; k = rng.integers(f.X.shape[1]); f.X[c, k] += 1.; v = f(X[:n][m])[:, :2] - u; z = np.sqrt((v ** 2).sum(1).mean(1)).max(); f.X[c] = X0[c]
            if z < 1e-9: continue
            f.X[c, k] += .3 / z; new, _ = vwarn.recheck(f, X[:n]); f.X[c] = X0[c]; d = new - base; o.append([float(np.sqrt((d[:, m] ** 2).sum(-1).mean(1)).max()), float(np.sqrt((new[:, m] ** 2).sum(-1).mean(1)).min())])
    with vwarn.Watch(todo): zpot.rest(bare(sc), h=h, off=tuple(sc['off']), pts=X, count=False)
    print('PLANT', sc['name'], h, 'planted .3, taken out:', [round(a, 3) for a, _ in o], flush=True); return o


def kn_where(X, G): return zpot_kern.where(X, G.seg, G.circ)


for a in nm.split(','):
    for h in map(float, hs.split(',')):
        t = time.time()
        try: r = dict(rest=rest, plain=rest, path=path, plant=plant)[kind](get(a), h); print(a, h, r, 'sec %.0f' % (time.time() - t), 'peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, flush=True)
        except Refused as e: print('REFUSED', a, h, e, flush=True); store('z%s_%s_%g' % ('p' if kind == 'path' else '', a, h), refused=str(e))
        except Exception: print('ERROR', a, h, traceback.format_exc()[-400:], flush=True)
