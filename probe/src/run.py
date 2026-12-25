"""run.py KIND key=value ...  one JSON line a record into out/<name>.jsonl. Slopes of drag and of motion across births.
face=0 no face function, bw = one on every wet face with reach (int w)^2 / int w^2, cell = reach of the whole face (planted wrong)"""
import hashlib, json, os, sys, time
import numpy as np
from g2 import *
import g2m
from run0 import NAMES, KEY, U, add, rpose, square, least, along


def fa(v):
    return None if v in ('0', 'none') else v


def fd(a, out):
    """away from events: exact slope against central differences at many steps"""
    rng = np.random.default_rng(int(a['seed']))
    n = int(a.get('n', 8))
    for c in range(int(a.get('count', 3))):
        p = rpose(rng)
        for cfg in ('uniform', 'levels'):
            for f in a.get('faces', 'bw').split(','):
                kw = dict(h=float(a.get('h', 1)), n=n, nf=n + 2, fine=square(p, int(a.get('r', 3))) if cfg == 'levels' else (), face=fa(f))
                d, s = drag(p, **kw)
                nm_ = ('X', 'Y', 'th', 'a', 'size', 'mu')
                G = grad(d, p, s, [KEY.get(q, q) for q in nm_], True)
                for q in nm_:
                    x, y = G[KEY.get(q, q)]
                    rec = dict(kind='fd', face=f, seed=int(a['seed']), case=c, cfg=cfg, mu2=1.0, nq=n, name=q, res=s['res'], least=least(d), E=list(s['E'][U]), D=list((x + y)[U]), D0=list(x[U]), steps=[])
                    for e in (1e-2, 1e-3, 1e-4, 1e-5):
                        r = [drag(add(p, q, v), **kw) for v in (e, -e, 2 * e, -2 * e)]
                        w = [set(v[0].L) == set(d.L) for v in r]
                        E = [v[1]['E'][U] for v in r]
                        rec['steps'].append(dict(e=e, same=all(w), fd=list((E[0] - E[1]) / 2 / e), fd4=list((8 * (E[0] - E[1]) - (E[2] - E[3])) / 12 / e)))
                    out(rec)


def side(p, t, al, kw):
    q = along(p, t, al)
    d = Disc(q, **kw)
    s = solve(d, q)
    return d, s, grad(d, q, s, [float(al)])[float(al)]


def ev(a, out):
    """value and slope on both sides of births, deaths, vertices passed without a birth, line crossings, and of no event"""
    rng = np.random.default_rng(int(a['seed']))
    h, n = float(a.get('h', 1)), int(a.get('n', 8))
    lev = int(a.get('r', 0))                                      # half side of the refined square, in cells; 0: none
    hv = h / 2 if lev else h
    for c in range(int(a.get('count', 3))):
        p = rpose(rng, gap=0.8)
        al = float(rng.uniform(0, 2 * np.pi))
        fine = square(along(p, 0.2, al), lev) if lev else ()
        T = np.linspace(0, 0.45, 4001)
        cv = lambda t: Curve(p['X'] + t * np.cos(al), p['Y'] + t * np.sin(al), p['th'], p['a'], p['b'])
        L = []

        def roots(f, kind):
            v = np.array([f(t) for t in T])
            for i in np.nonzero(v[:-1] * v[1:] < 0)[0]:
                lo, hi = T[i], T[i + 1]
                for _ in range(80):
                    m = (lo + hi) / 2
                    lo, hi = (m, hi) if f(m) * v[i] > 0 else (lo, m)
                L.append(((lo + hi) / 2, kind))
        R = np.arange(-6, 6 + hv / 2, hv)
        for x in R:
            for y in R:
                if abs(x - p['X']) < 2.4 and abs(y - p['Y']) < 2.4:
                    roots(lambda t: float(cv(t).phi(x, y)), 'vertex')
            for k in range(2):
                roots(lambda t: float(cv(t).ext_x()[k][0] - x), 'line')
                roots(lambda t: float(cv(t).ext()[k][1] - x), 'line')
        L.append((0.2113, 'none'))
        cnt = {}
        for t, kind in sorted(L):
            if 'only' in a and kind != a['only']:
                continue
            kw = dict(h=h, n=n, nf=n + 2, fine=fine, always=a.get('always', '0') == '1')
            w = [Disc(along(p, t + e, al), face='bw', **kw) for e in (-1e-7, 1e-7)]
            ch = sorted(set(w[0].L) ^ set(w[1].L))
            if ch:
                kind = 'birth' if len(w[1].L) > len(w[0].L) else 'death'
            hang = any(w[int(kind == 'birth')].L[k].fb and len({(1 if (f[3] - f[2]) < 0.75 * h else 0) for f in w[0].F}) > 1 and
                       any(len([1 for v in w[int(kind == 'birth')].L.values() if f in v.fb and v.k[0] != k[0]]) for f in w[int(kind == 'birth')].L[k].fb) for k in ch) if ch else False
            cnt[kind] = cnt.get(kind, 0) + 1
            if cnt[kind] > dict(birth=3, death=3, vertex=1, line=int(a.get('lines', 1)), none=1)[kind]:
                continue
            gap = min([abs(t - v) for v, _ in L if v != t] + [1.0])
            for f in a.get('faces', '0,bw,cell').split(','):
                kw['face'], kw['drop'] = fa(f.rstrip('-')), tuple(ch) if f[-1] == '-' else ()     # a trailing '-': the newborn's rows left out
                rec = dict(kind='ev', event=kind, mode=f, seed=int(a['seed']), case=c, h=h, r=lev, nq=n, at=t, al=al, gap=gap, hang=bool(hang), changed=len(ch), nfaces=[len(v.F) for v in w], sides=[])
                for e in [float(v) for v in a.get('es', '1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1').split(',')]:
                    r = []
                    for sg in (-1, 1):
                        d, s, D = side(p, t + sg * e, al, kw)
                        r.append(dict(E=list(s['E'][U]), D=list(D[U]), least=least(d), res=s['res']))
                    rec['sides'].append(dict(e=e, m=r[0], p=r[1]))
                out(rec)


def opt(a, out):
    """slope at random positions against a finer lattice and against finite moves"""
    rng = np.random.default_rng(int(a['seed']))
    k0, k1 = int(a.get('from', 0)), int(a.get('to', 20))
    for c in range(k1):
        p = rpose(rng)
        al = float(rng.uniform(0, 2 * np.pi))
        if c < k0:
            continue
        rec = dict(kind='opt', near=0, seed=int(a['seed']), case=c, p={k: p[k] for k in ('X', 'Y', 'th', 'a', 'b')}, al=al)
        for nm, kw in (('h1', dict(h=1.0)), ('h1bw', dict(h=1.0, face='bw')), ('h2', dict(h=0.5)), ('h2bw', dict(h=0.5, face='bw')), ('h4', dict(h=0.25))):
            d, s, D = side(p, 0.0, al, kw)
            rec[nm] = dict(E=s['E'][0, 0], D=D[0, 0], T=s['E'][2, 2], DT=D[2, 2])
            if nm != 'h4':
                for v in (1e-4, 1e-3, 1e-2, 1e-1):
                    q = along(p, v, al)
                    d2 = Disc(q, **kw)
                    rec[nm]['m%g' % v] = [solve(d2, q)['E'][0, 0], len(set(d.L) ^ set(d2.L))]
        out(rec)


def setm(a, x=None):
    n = int(a.get('n', 8))
    h = float(a.get('h', 1))
    fine = square(dict(X=float(a.get('sx', 0)), Y=float(a.get('sy', 0))), int(a['r'])) if int(a.get('r', 0)) else ()
    o = dict(h=h, n=n, nf=n + 2, face=fa(a.get('face', 'bw')), fine=fine)
    p = g2m.params(rho=float(a.get('rho', 1)), X=float(a.get('X', 0.13)) if x is None else x, Y=float(a.get('Y', 0.21)), FX=float(a.get('FX', 30)), FY=float(a.get('FY', -20)), FT=float(a.get('FT', 10)))
    return p, float(a.get('dt', 0.02)), int(a.get('N', 5)), o


def ends(H):
    """count of births, of deaths on the way"""
    w = [h['wet'] for h in H]
    return [sum(len(v - u) for u, v in zip(w[:-1], w[1:])), sum(len(u - v) for u, v in zip(w[:-1], w[1:]))]


def mot(a, out):
    """slope of a path's goal by the discrete adjoint against central differences at several steps, events or not"""
    p, dt, N, o = setm(a)
    goals = a.get('goals', 'end,work,acc').split(',')
    H = g2m.run(p, dt, N, o)
    wet = [h['wet'] for h in H]
    names = a.get('names', 'X').split(',')
    th = tuple(v for v in names if v not in 'XY')
    G = {g: g2m.adjoint(H, p, dt, o, g, theta=th) for g in goals}
    C = {g: g2m.adjoint(H, p, dt, o, g, theta=th, norow=True) for g in goals} if a.get('ctl', '1') == '1' else None
    rec = dict(kind='mot', face=a.get('face', 'bw'), r=int(a.get('r', 0)), h=o['h'], N=N, dt=dt, start=[p['X'], p['Y']], J={g: g2m.goal(H, g, dt) for g in goals}, G=G, control=C, ev=ends(H), n=H[-1]['n'], m=H[-1]['m'],
               nnz=H[-1]['nnz'], state_numbers=sum(h['n'] for h in H), res=max(h['res'] for h in H), path=[list(h['X']) + list(h['z'][-3:]) for h in H])
    if 'ck' in a:
        g = 'work'
        J, G2, most = g2m.adjoint_ck(p, dt, N, o, g, int(a['ck']))
        rec.update(ck=int(a['ck']), G_ck=G2, ck_numbers=most)
    out(rec)
    del H
    for nm in names:
        b = p[{'mu': 'mu1'}.get(nm, nm)]
        rec = dict(kind='motfd', name=nm, face=a.get('face', 'bw'), r=int(a.get('r', 0)), h=o['h'], N=N, dt=dt, start=[p['X'], p['Y']], steps=[])
        for e in [float(v) for v in a.get('es', '1e-2,1e-3,1e-4').split(',')]:
            J, sm = [], []
            for v in (1, -1, 2, -2):
                q = g2m.run(g2m.pert(p, nm, b + v * e), dt, N, o)
                J.append({g: g2m.goal(q, g, dt) for g in goals})
                sm.append([h['wet'] for h in q] == wet)
            rec['steps'].append(dict(e=e, same=all(sm[:2]), same4=all(sm), **{k: [(8 * (J[0][k] - J[1][k]) - (J[2][k] - J[3][k])) / 12 / e, (J[0][k] - J[1][k]) / 2 / e] for k in goals}))
        out(rec)


def one(a, x, goals, adj=True):
    p, dt, N, o = setm(a, x)
    H = g2m.run(p, dt, N, o)
    r = {}
    for g in goals:
        r[g] = [g2m.goal(H, g, dt)] + ([g2m.adjoint(H, p, dt, o, g, theta=())['X']] if adj else [])
    r['wet'] = [h['wet'] for h in H]
    r['ev'] = ends(H)
    return r


def scan(a, out):
    """goals and their adjoint slope along a line of starts"""
    lo, hi, M = float(a['lo']), float(a['hi']), int(a['M'])
    for k in range(int(a.get('from', 0)), int(a.get('to', M))):
        x = lo + (hi - lo) * k / (M - 1)
        r = one(a, x, a.get('goals', 'end,work,acc').split(','))
        w = r.pop('wet')
        out(dict(kind='scan', k=k, x=x, N=int(a['N']), dt=float(a['dt']), rho=1.0, h=float(a.get('h', 1)), hat=a.get('face', 'bw'), events=sum(r['ev']), wet=hashlib.sha1(repr([sorted(v) for v in w]).encode()).hexdigest()[:10], **r))


def mev(a, out):
    """a start at which a birth or death on the way changes its time step, found by halving; goals and slopes on both sides"""
    goals = a.get('goals', 'end,work,acc').split(',')
    lo, hi, M = float(a['lo']), float(a['hi']), int(a.get('M', 6))
    x = np.linspace(lo, hi, M)
    f = lambda v: one(a, float(v), (), False)['wet']
    left, done = f(x[0]), 0
    for i in range(M - 1):
        right = f(x[i + 1])
        if left != right and done < int(a.get('count', 1)):
            u, v, wu, wv = x[i], x[i + 1], left, right
            while v - u > 4e-13:
                m = (u + v) / 2
                w = f(m)
                if w == wu:
                    u = m
                else:
                    v, wv = m, w
            k = [j for j in range(len(wu)) if wu[j] != wv[j]]
            s = [k[0] + 1, sorted(map(str, wv[k[0]] - wu[k[0]])), sorted(map(str, wu[k[0]] - wv[k[0]])), len(k)]
            rec = dict(kind='mev', face=a.get('face', 'bw'), r=int(a.get('r', 0)), N=int(a['N']), dt=float(a['dt']), x=u, change=s, sides=[])
            for e in [float(q) for q in a.get('es', '1e-8,1e-6,1e-4,1e-3,1e-2').split(',')]:
                q = [one(a, u + sg * e, goals) for sg in (-1, 1)]
                rec['sides'].append(dict(e=e, m={g: q[0][g] for g in goals}, p={g: q[1][g] for g in goals}, clean=[q[0]['wet'] == wu, q[1]['wet'] == wv], ev=[q[0]['ev'], q[1]['ev']]))
            out(rec)
            done += 1
        left = right


if __name__ == '__main__':
    kind = sys.argv[1]
    a = dict(v.split('=', 1) for v in sys.argv[2:])
    os.makedirs('out', exist_ok=True)
    f = open('out/%s.jsonl' % a.get('name', kind), 'a')

    def out(r):
        r['clock'] = round(time.time() - T0, 1)
        f.write(json.dumps(r, default=float) + '\n')
        f.flush()
    T0 = time.time()
    ARC[0] = a.get('arc', '0') == '1'
    globals()[kind](a, out)
