"""run.py KIND key=value ...  one JSON line a record into out/<name>.jsonl. Derivatives of drag and of motion."""
import json, os, sys, time
import numpy as np
from g2 import *
import g2m

NAMES = ('X', 'Y', 'th', 'a', 'b', 'size', 'mu', 'mu1', 'mu2', 'yb')
KEY = dict(size=('a', 'b'), mu=('mu1', 'mu2'))
U = np.triu_indices(3)


def add(p, nm, e):
    q = dict(p)
    for k in KEY.get(nm, (nm,)):
        q[k] += e
    return q


def rpose(rng, gap=0.35, **k):
    """random body strictly inside the box"""
    while True:
        p = dict(BASE, **k)
        p['a'], p['b'], p['th'] = rng.uniform(1.0, 1.8), rng.uniform(0.7, 1.2), rng.uniform(0, np.pi)
        p['X'], p['Y'] = rng.uniform(p['xL'], p['xR']), rng.uniform(p['yB'], p['yT'])
        c = Curve(p['X'], p['Y'], p['th'], p['a'], p['b'])
        e, f = c.ext_x(), c.ext()
        if min(e[0][0] - p['xL'], p['xR'] - e[1][0], f[0][1] - p['yB'], p['yT'] - f[1][1]) > gap:
            return p


def square(p, r=3):
    i, j = int(np.round(p['X'])), int(np.round(p['Y']))
    return {(a, b) for a in range(i - r, i + r) for b in range(j - r, j + r)}


def least(d):
    return min(l.area / l.H**2 for l in d.L.values())


def fd(a, out):
    """away from events: exact derivative against central differences at many steps"""
    rng = np.random.default_rng(int(a['seed']))
    for c in range(int(a.get('count', 4))):
        mu2 = 1.0 if c % 2 == 0 else 3.0
        p = rpose(rng, mu2=mu2)
        for cfg in ('uniform', 'levels') if mu2 == 1 else ('uniform',):
            kw = dict(mv=a.get('mv', '1') == '1', h=float(a.get('h', 1)), n=int(a.get('n', 8)), nf=int(a.get('n', 8)) + 2, fine=square(p) if cfg == 'levels' else ())
            d, s = drag(p, **kw)
            nm_ = [n for n in NAMES if (n != 'mu' if mu2 != 1 else n not in ('mu1', 'mu2', 'yb'))]
            G = grad(d, p, s, [KEY.get(n, n) for n in nm_], True)
            for n in nm_:
                x, y = G[KEY.get(n, n)]
                rec = dict(kind='fd', seed=int(a['seed']), case=c, cfg=cfg, mu2=mu2, nq=int(a.get('n', 8)), name=n, res=s['res'], least=least(d), E=list(s['E'][U]), D=list((x + y)[U]), D0=list(x[U]), steps=[])
                for e in 10.0**-np.arange(1.5, 7.6, 0.5):
                    r = [drag(add(p, n, v), **kw) for v in (e, -e, 2 * e, -2 * e)]
                    w = [set(q[0].L) == set(d.L) for q in r]
                    E = [q[1]['E'][U] for q in r]
                    rec['steps'].append(dict(e=e, same=all(w), fd=list((E[0] - E[1]) / 2 / e), fd4=list((8 * (E[0] - E[1]) - (E[2] - E[3])) / 12 / e)))
                out(rec)


def along(p, t, al):
    return dict(p, X=p['X'] + t * np.cos(al), Y=p['Y'] + t * np.sin(al))


def side(p, t, al, kw, drop=()):
    q = along(p, t, al)
    d = Disc(q, drop=drop, **kw)
    s = solve(d, q)
    G = grad(d, q, s, ['X', 'Y'])
    return d, s, np.cos(al) * G['X'] + np.sin(al) * G['Y']


def ev(a, out):
    """one-sided values and derivatives at a birth, a death, a line crossing, a level's change of place, and at no event"""
    rng = np.random.default_rng(int(a['seed']))
    h = float(a.get('h', 1))
    n = int(a.get('n', 8))
    for c in range(int(a.get('count', 3))):
        p = rpose(rng, gap=0.8)
        al = rng.uniform(0, 2 * np.pi)
        ts = {}
        T = np.linspace(0, 0.45, 4001)
        cv = lambda t: Curve(p['X'] + t * np.cos(al), p['Y'] + t * np.sin(al), p['th'], p['a'], p['b'])

        def roots(f):
            v = np.array([f(t) for t in T])
            o = []
            for i in np.nonzero(v[:-1] * v[1:] < 0)[0]:
                lo, hi = T[i], T[i + 1]
                for _ in range(80):
                    m = (lo + hi) / 2
                    lo, hi = (m, hi) if f(m) * v[i] > 0 else (lo, m)
                o.append(((lo + hi) / 2, np.sign(v[i])))
            return o
        for i in range(int(-5 / h), int(6 / h) + 1):
            for j in range(int(-5 / h), int(5 / h) + 1):
                for t, sg in roots(lambda t: float(cv(t).phi(i * h, j * h))):
                    ts.setdefault('death' if sg > 0 else 'birth', []).append((t, 0))
        for k in range(2):
            for q in range(int(-5 / h), int(6 / h) + 1):
                for t, _ in roots(lambda t: float((cv(t).ext_x()[k][0] if a.get('axis') != 'y' else cv(t).ext()[k][1]) - q * h)):
                    ts.setdefault('line', []).append((t, 0))
        for q in range(-5, 6):
            for t, _ in roots(lambda t: p['X'] + t * np.cos(al) - q - 0.5):
                ts.setdefault('level', []).append((t, 1))
        ts['none'] = [(0.2113, 0)]
        for kind, L in ts.items():
            for t, lev in L[:2]:
                for mode in ('form', 'drop', 'hat') if kind in ('birth', 'death') else ('form',) if lev else ('form', 'hat'):
                    rec = dict(kind='ev', event=kind, mode=mode, seed=int(a['seed']), case=c, h=h, nq=n, t=t, al=al, sides=[])
                    kw = dict(h=h, n=n, nf=n + 2, hat=mode == 'hat')
                    pr = along(p, t, al)
                    new = ()
                    if kind in ('birth', 'death'):
                        w = [set(Disc(along(p, t + e, al), **kw).L) for e in (-1e-7, 1e-7)]
                        ch = sorted(w[0] ^ w[1])
                        rec['changed'] = len(ch)
                        new = tuple(ch) if mode == 'drop' else ()
                    for e in (1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
                        r = []
                        for sg in (-1, 1):
                            if lev:
                                kw['fine'] = square(along(p, t + sg * 1e-9, al))
                            d, s, D = side(p, t + sg * e, al, kw, new)
                            r.append(dict(E=list(s['E'][U]), D=list(D[U]), least=least(d), res=s['res']))
                        rec['sides'].append(dict(e=e, m=r[0], p=r[1]))
                    out(rec)


def opt(a, out):
    """sign of the derivative against a finer lattice and against finite moves"""
    rng = np.random.default_rng(int(a['seed']))
    near = float(a.get('near', 0))
    if near:
        from scipy.optimize import minimize

        def f(v):
            q = dict(BASE, X=float(v[0]), Y=float(v[1]))
            d, s = drag(q, h=0.25)
            G = grad(d, q, s, ['X', 'Y'])
            return s['E'][0, 0], np.array([G['X'][0, 0], G['Y'][0, 0]])
        m = minimize(f, [0.4, 0.1], jac=True, method='BFGS', options=dict(gtol=1e-6, maxiter=25))
        a['X'], a['Y'] = m.x
        out(dict(kind='best', x=list(m.x), g=float(np.abs(m.jac).max()), nit=int(m.nit), f=float(m.fun)))
    for c in range(int(a.get('count', 20))):
        if near:
            p = dict(BASE)
            t = rng.uniform(0, 2 * np.pi)
            p['X'], p['Y'] = float(a['X']) + near * np.cos(t), float(a['Y']) + near * np.sin(t)
        else:
            p = rpose(rng)
        al = rng.uniform(0, 2 * np.pi)
        rec = dict(kind='opt', seed=int(a['seed']), case=c, near=near, p={k: p[k] for k in ('X', 'Y', 'th', 'a', 'b')}, al=al)
        for nm, kw in (('h1', dict(h=1.0)), ('h1hat', dict(h=1.0, hat=True)), ('h1n5', dict(h=1.0, n=5, nf=7)), ('h2', dict(h=0.5)), ('h4', dict(h=0.25))):
            d, s, D = side(p, 0.0, al, kw)
            rec[nm] = dict(E=s['E'][0, 0], D=D[0, 0], T=s['E'][2, 2], DT=D[2, 2])
            if nm in ('h1', 'h1hat', 'h2'):
                for v in (1e-4, 1e-3, 1e-2, 1e-1):
                    q = along(p, v, al)
                    d2 = Disc(q, **kw)
                    rec[nm]['m%g' % v] = [solve(d2, q)['E'][0, 0], len(set(d.L) ^ set(d2.L))]
        out(rec)


def bfgs(a, out):
    """a standard optimiser on the discrete drag over position and angle"""
    from scipy.optimize import minimize
    rng = np.random.default_rng(int(a['seed']))
    for c in range(int(a.get('count', 5))):
        p = rpose(rng)
        for nm, kw in (('h1', dict(h=1.0)), ('h1hat', dict(h=1.0, hat=True)), ('h2', dict(h=0.5)), ('h4', dict(h=0.25))):
            lo = 0

            def f(v):
                q = dict(p, X=float(v[0]), Y=float(v[1]), th=float(v[2]))
                cc = Curve(q['X'], q['Y'], q['th'], q['a'], q['b'])
                e, g_ = cc.ext_x(), cc.ext()
                if min(e[0][0] - p['xL'], p['xR'] - e[1][0], g_[0][1] - p['yB'], p['yT'] - g_[1][1]) < 0.05:
                    return 1e4, np.zeros(3)
                d, s = drag(q, **kw)
                G = grad(d, q, s, ['X', 'Y', 'th'])
                return s['E'][0, 0], np.array([G[k][0, 0] for k in ('X', 'Y', 'th')])
            r = minimize(f, [p['X'], p['Y'], p['th']], jac=True, method='BFGS', options=dict(gtol=1e-7, maxiter=60))
            out(dict(kind='bfgs', seed=int(a['seed']), case=c, cfg=nm, start=[p['X'], p['Y'], p['th']], a=p['a'], b=p['b'], x=list(r.x), f=float(r.fun), g=float(np.abs(r.jac).max()), nit=int(r.nit), nfev=int(r.nfev), status=int(r.status)))


def mot(a, out):
    """gradient of a path's goal by the discrete adjoint against central differences"""
    dt, N, conv = float(a.get('dt', 0.02)), int(a.get('N', 5)), a.get('conv', '1') == '1'
    o = dict(h=float(a.get('h', 1)), n=int(a.get('n', 8)), nf=int(a.get('n', 8)) + 2)
    p = g2m.params(rho=float(a.get('rho', 1)), X=float(a.get('X', 0.13)), Y=float(a.get('Y', 0.21)), FX=float(a.get('FX', 30)), FY=float(a.get('FY', -20)), FT=float(a.get('FT', 10)))
    H = g2m.run(p, dt, N, o, conv)
    wet = [h['wet'] for h in H]
    path = [list(h['X']) + list(h['z'][-3:]) for h in H]
    goals = a.get('goals', 'end,work').split(',')
    for kind in goals:
        G = g2m.adjoint(H, p, dt, o, kind, conv)
        C = g2m.adjoint(H, p, dt, o, kind, conv, norow=True)
        rec = dict(kind='mot', goal=kind, N=N, dt=dt, rho=p['rho'], conv=conv, h=o['h'], J=g2m.goal(H, kind, dt), G=G, control=C, changes=[len(u ^ v) for u, v in zip(wet[:-1], wet[1:])],
                   n=H[-1]['n'], m=H[-1]['m'], nnz=H[-1]['nnz'], state_numbers=sum(h['n'] for h in H), path=path if kind == goals[0] else None, res=max(h['res'] for h in H))
        if 'ck' in a:
            J, G2, most = g2m.adjoint_ck(p, dt, N, o, kind, int(a['ck']), conv)
            rec.update(ck=int(a['ck']), G_ck=G2, ck_numbers=most, J_ck=J)
        out(rec)
    if a.get('fd', '1') != '1':
        return
    names = a.get('names', ','.join(g2m.THETA)).split(',')
    for nm in names:
        b = p[{'mu': 'mu1'}.get(nm, nm)]
        rec = dict(kind='motfd', name=nm, N=N, dt=dt, rho=p['rho'], conv=conv, steps=[])
        for e in ([float(v) for v in a['es'].split(',')] if 'es' in a else 10.0**-np.arange(2.5, 6.1, 0.5)):
            r = [g2m.run(g2m.pert(p, nm, b + v * e), dt, N, o, conv) for v in (1, -1, 2, -2)]
            sm = all([h['wet'] for h in q] == wet for q in r)
            rec['steps'].append(dict(e=e, same=sm, **{k: [(8 * (g2m.goal(r[0], k, dt) - g2m.goal(r[1], k, dt)) - (g2m.goal(r[2], k, dt) - g2m.goal(r[3], k, dt))) / 12 / e,
                                                          (g2m.goal(r[0], k, dt) - g2m.goal(r[1], k, dt)) / 2 / e] for k in goals}))
        out(rec)


def scan(a, out):
    """the goal and its adjoint slope along a line of starts, with the list of pieces seen on the way"""
    import hashlib
    dt, N, conv = float(a.get('dt', 0.02)), int(a.get('N', 20)), a.get('conv', '1') == '1'
    o = dict(h=float(a.get('h', 1)), n=int(a.get('n', 8)), nf=int(a.get('n', 8)) + 2, hat=a.get('hat', '0') == '1')
    lo, hi, M = float(a['lo']), float(a['hi']), int(a['M'])
    k0, k1 = int(a.get('from', 0)), int(a.get('to', M))
    for k in range(k0, k1):
        x = lo + (hi - lo) * k / (M - 1)
        p = g2m.params(rho=float(a.get('rho', 1)), X=x, Y=float(a.get('Y', 0.21)), FX=float(a.get('FX', 30)), FY=float(a.get('FY', -20)), FT=float(a.get('FT', 10)))
        H = g2m.run(p, dt, N, o, conv)
        w = [h['wet'] for h in H]
        r = dict(kind='scan', k=k, x=x, N=N, dt=dt, rho=p['rho'], h=o['h'], hat=o['hat'], events=sum(len(u ^ v) for u, v in zip(w[:-1], w[1:])),
                 wet=hashlib.sha1(repr([sorted(v) for v in w]).encode()).hexdigest()[:10])
        for g in a.get('goals', 'end,work').split(','):
            r[g] = [g2m.goal(H, g, dt)]
            if a.get('adj', '1') == '1':
                r[g].append(g2m.adjoint(H, p, dt, o, g, conv, theta=())['X'])
        out(r)


if __name__ == '__main__':
    kind = sys.argv[1]
    a = dict(v.split('=', 1) for v in sys.argv[2:])
    os.makedirs('out', exist_ok=True)
    f = open('out/%s.jsonl' % a.get('name', kind), 'a')

    def out(r):
        r['t'] = round(time.time() - T0, 1)
        f.write(json.dumps(r) + '\n')
        f.flush()
    T0 = time.time()
    dict(fd=fd, ev=ev, opt=opt, bfgs=bfgs, mot=mot, scan=scan)[kind](a, out)
