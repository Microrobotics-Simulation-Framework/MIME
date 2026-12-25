"""python jump.py OUT.jsonl SEED KIND:I[,..] SET : a size (or the place on the lattice) moves by 1e-3 of a cell across the point where the cells change; how far does the answer jump"""
import sys, json, time, traceback, numpy as np, scipy.linalg as sla
import run2, hard, rule2, model as M, cases25 as C
from go import means
def make(kind, r):
    """-> function p -> (case, pose), range of p"""
    pose = (*r.random(2), r.random() * np.pi / 2); c = r.uniform(-.8, .8, 2); t = r.uniform(0, 6.3); u, v = r.uniform(.5, 1.2, 2); g = hard.lg(r, .02, .2); x = r.uniform(-1.5, 1.5); wrap = lambda B: hard.case(B, pose, {})[:2]
    if kind == 'rho': k = r.integers(3); f = (lambda p: [[C.disc(tuple(c), p)]]) if k else (lambda p: [[hard.rect(c, u, p / 2, t)]]); a = float(r.choice([.15, .3, .6, 1.2])); return lambda p: wrap(f(p)), (.8 * a, 1.25 * a)
    if kind == 'kappa': R = r.uniform(.4, 1.3); return lambda p: wrap([[C.disc((x, -4 + R + p), R)]]), (.6 * g, 1.6 * g)
    if kind == 'gamma':                                # tilted flat faces, far from parallel: here the gap itself asks
        a = r.uniform(.5, 1.); d = r.uniform(.2, .7); V = np.array([(-u, -.2), (u, -.2), (u, .2), (-u, .2)]) @ hard.rot(d).T; return lambda p: wrap([[hard.poly(V + [x, -4 + p - V[:, 1].min()])]]), (.6 * g, 1.6 * g)
    if kind == 'eps':
        if r.integers(2): return lambda p: wrap([[hard.rect((x, -4 + p + .3 * v), u, .3 * v)]]), (.6 * g, 1.6 * g)
        return lambda p: wrap([[hard.rect(c + hard.rot(t) @ [-u - p / 2, 0], u, .1, t), hard.rect(c + hard.rot(t) @ [v + p / 2, 0], v, .1, t)]]), (.6 * g, 1.6 * g)
    if kind == 'beta':
        B, q, _ = hard.scene(774412, int(r.integers(1000))); e = hard.rot(r.uniform(0, 6.3)) @ [1, 0]; return lambda p: (B, (q[0] + p * e[0], q[1] + p * e[1], q[2])), (0., .25)
def tree(case, pose, st):
    s = run2.Scene(case, pose, {**M.OPT, 'h': 1., 'set': st, 'K_max': 22}); n, old = run2.num(st); cv = [(q, b) for b, B in enumerate(s.body) for q in B['curves']] + [(q, len(s.body)) for q, v in s.box]; i0 = np.floor(s.lo - 1e-9).astype(int) - 1; i1 = np.ceil(s.hi + 1e-9).astype(int) + 1; L = rule2.leaves(rule2.Wanted(cv, 1., 22, n).cells(i0, i1)); return {(k, *map(int, c)) for k, l in enumerate(L) for c in l}
def one(seed, name, st, d=1e-3):
    kind, i = name.split(':'); r = np.random.default_rng([seed, int(i), sum(map(ord, kind))]); f, (a, b) = make(kind, r); T = lambda p: tree(*f(p), st); P = np.linspace(a, b, 13); prev = T(P[0]); ev = []
    for p0, p1 in zip(P[:-1], P[1:]):
        nxt = T(p1)
        if nxt != prev and len(ev) < 3:
            lo, hi, A, Z = p0, p1, prev, nxt
            while hi - lo > d * 1.0001:
                m = max(lo + .5 * (hi - lo), hi - (hi - lo)) if hi - lo > 2 * d else lo + d; q = T(m)
                if q != A: hi, Z = m, q
                else: lo, A = m, q
            ev.append((float(hi - d), float(hi), len(A ^ Z), len(A), len(Z), sorted({k[0] for k in A ^ Z})))
        prev = nxt
    rec = dict(kind=kind, i=int(i), set=st, events=[])
    for lo, hi, nd, na, nz, lev in ev:
        out = []
        for p in (lo - d, lo, hi, hi + d):
            case, pose = f(p); q, z = run2.solve(case, pose, st, 1.); o = z['ops']; u, w, V = means(o.X, o.W, run2.val(z, o.X, o.mat, z['sols'][''][0])); out.append((np.array(q['K']), {tuple(map(int, c)): (w[k], V[k]) for k, c in enumerate(u)}, q['leaves'], q['mark'], len(tree(case, pose, st))))
        n = len(out[0][0]); t = np.array([k for k in range(n) if k % 3 != 2]); G = lambda x, y: run2.gen(x[np.ix_(t, t)], y[np.ix_(t, t)])
        def vel(x, y):
            m = 0.
            for c in x.keys() & y.keys():
                if min(x[c][0], y[c][0]) > .01: e = np.hypot(*(x[c][1] - y[c][1])) / np.maximum(np.hypot(*y[c][1]), 1.); m = max(m, float(e[t].max()))
            return m
        S = [dict(force=G(out[k + 1][0], out[k][0]), vel=vel(out[k + 1][1], out[k][1])) for k in range(3)]; rec['events'].append(dict(at=(lo, hi), changed=nd, leaves=[z[4] for z in out], levels=lev, before=S[0], across=S[1], after=S[2], mark=[z[3] for z in out]))
    return rec
if __name__ == '__main__':
    for name in sys.argv[3].split(','):
        try: rec = one(int(sys.argv[2]), name, sys.argv[4])
        except Exception as e: rec = dict(name=name, error=repr(e), tb=traceback.format_exc(limit=-4))
        open(sys.argv[1], 'a').write(json.dumps(rec) + '\n'); print(json.dumps(rec), flush=True)
