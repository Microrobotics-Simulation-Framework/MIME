"""events along random paths: find every change of the set of rows, pieces or corners by cell, and read the force each side of it.
use: ev.py KIND SEED NEV FORMS out.json"""
import sys, json, time
from bo import *
import bo

def scene(kind, rng):
    """path s in [0, 1] -> bodies"""
    N = 8; U = rng.normal(size=2); U = np.append(U / np.hypot(*U), rng.uniform(-.3, .3))
    c = rng.uniform(3.2, 4.8, 2); a = rng.uniform(0, 2 * np.pi); d = np.array([np.cos(a), np.sin(a)])
    if kind.startswith('blunt'):                      # one body, sides at any angle; bluntA: side at the given tilt
        k = rng.integers(3)
        if '=' in kind: th = float(kind.split('=')[1]) * rng.choice([-1, 1]); k = 0
        else: th = rng.uniform(.05, 1.5)
        r = rng.uniform(.9, 1.5, 2)
        def f(s, k=k):
            p = c + s * d
            if k == 0: return [box(p[0], p[1], r[0], r[1], th, U)]
            if k == 1: return [ngon(p[0], p[1], r[0], 24, th, U)]
            b = ngon(0, 0, 1., 24, 0.); V = b.V * [max(r), .75]; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            return [Body(V @ R.T + p, U)]
        return N, f
    t = float(10**rng.uniform(-2, -.5)); th = rng.uniform(0, 2 * np.pi)
    if '=' in kind:
        kind, v = kind.split('='); th = rng.integers(4) * np.pi / 2 + float(v) * rng.choice([-1, 1])
    e = np.array([np.cos(th), np.sin(th)]); n = np.array([-e[1], e[0]])
    if kind in ('end', 'face', 'endfree'):          # thin plate from outside the box, its end inside; a block is dragged beside it
        q0 = np.array([4., 4.]) + rng.uniform(-.5, .5, 2) - .5 * (d if kind == 'end' else n)
        side_ = rng.choice([-1, 1]); m = np.array([4., 4.]) + side_ * 1.75 * n + rng.uniform(-.2, .2, 2); mt = rng.uniform(0, 1.5)
        g = d if kind == 'end' else n
        def f(s): return [box(m[0], m[1], .6, .5, mt, U), plate(q0 + s * g - 9 * e, q0 + s * g, t)]
        return N, f
    if kind == 'mplate':                              # the plate itself moves, both ends in the fluid
        l = rng.uniform(1.6, 3.)
        def f(s): p = c + s * d; return [plate(p - l / 2 * e, p + l / 2 * e, t, U)]
        return N, f
    raise ValueError(kind)

ES = (-1e-2, -1e-3, -1e-5, -1e-6, -1e-7, 1e-7, 1e-6, 1e-5, 1e-3, 1e-2)
def pack(B): return [dict(V=b.V.tolist(), U=b.U.tolist(), pl=None if b.plate is None else [b.plate['p'].tolist(), b.plate['q'].tolist(), b.plate['t']]) for b in B]
def unpack(r):
    def f(s):
        L = []
        for x, y in zip(*r['b']):
            m = lambda a, b: (1 - s) * np.array(a) + s * np.array(b)
            L.append(Body(m(x['V'], y['V']), x['U']) if x['pl'] is None else plate(m(x['pl'][0], y['pl'][0]), m(x['pl'][1], y['pl'][1]), x['pl'][2], x['U']))
        return L
    return f
def sig(F):
    T = frozenset(F.T); pr = frozenset((k, len(v['hp'])) for k, v in F.pair.items())
    v = tuple(tuple(np.floor(p).astype(int)) for b in F.B for p in b.V)
    bt = tuple(sorted((k, len(b)) for k, b in F.bits.items() if len(b) > 1))
    return T, pr, bt, v
def name(a, b):
    r = []
    if a[0] != b[0]: r.append('cell')
    if a[1] != b[1]:
        ka, kb = {k for k, _ in a[1]}, {k for k, _ in b[1]}
        r.append('pair' if ka != kb else 'through')
    if a[2] != b[2]: r.append('bits')
    if a[3] != b[3]: r.append('corner')
    return '+'.join(r)
if __name__ == '__main__':
    kind, seed, nev, forms, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(','), sys.argv[5]
    rng = np.random.default_rng([seed, sum(map(ord, kind))]); res = []; sg = 'B' if kind.startswith('blunt') else 'R0'; t0 = time.time()
    while len(res) < nev and time.time() - t0 < 2700:
        N, f = scene(kind, rng); S = lambda s: sig(Form(N, N, f(s), **FORMS[sg]))
        g = np.linspace(0, 1, 26) + rng.uniform(0, .01); q = [S(s) for s in g]; ev = []
        def find(a, b, qa, qb, dep=0):
            if qa == qb: return
            if b - a < 2e-10:
                ev.append((.5 * (a + b), name(qa, qb))); return
            m = .5 * (a + b); qm = S(m); find(a, m, qa, qm); find(m, b, qm, qb)
        for a, b, x, y in zip(g[:-1], g[1:], q[:-1], q[1:]): find(a, b, x, y)
        s_ = np.array([e[0] for e in ev]); ok = [k for k in range(len(ev)) if len(ev) == 1 or np.abs(np.delete(s_, k) - s_[k]).min() > 3e-5]
        clos = len(ev) - len(ok); rng.shuffle(ok)
        # at most three events a scene, one of each name first
        pick = []
        for k in ok:
            if ev[k][1] not in [ev[m][1] for m in pick]: pick.append(k)
        for k in pick[:4]:
            s0, nm = ev[k]; r = dict(kind=kind, name=nm, s0=s0, scene=len(res), close=clos, F={}, b=[pack(f(z)) for z in (0, 1)])
            for fm in forms:
                y = []
                for e in ES:
                    F = run(N, N, f(s0 + e), fm); y.append(F.force[0].tolist())
                r['F'][fm] = y; r.setdefault('n', {})[fm] = (F.nf, F.nr)
            res.append(r)
            y = {fm: np.array(v)[:, 0] for fm, v in r['F'].items()}; nrm = np.hypot(*np.array(r['F'][forms[0]])[0][:2])
            print(kind, nm, ' '.join('%s %.1e/%.1e' % (fm, abs(v[5] - v[4]) / nrm, max(abs(v[7] - v[5]), abs(v[4] - v[2])) / nrm / 100) for fm, v in y.items()), flush=True)
            json.dump(res, open(out, 'w'))
            if len(res) >= nev: break
