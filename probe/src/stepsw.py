import sys, os
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
sys.path.insert(1, H)
if 'first=1' in sys.argv:
    sys.modules['space'] = __import__('space1')
import numpy as np, cases25 as C, model as M, space as Sp, geo as G
from paths import PATH
from scipy.optimize import brentq
FIRST = 'first=1' in sys.argv
path = PATH[int(sys.argv[1])]
RL = sys.argv[2].split(',')
kw = dict((a.split('=') for a in sys.argv[3:]))
DT = 0.0005
Sp.ARM = 'N0'
pose = C.poses('S6b.N0.1')[2]
z = path(0.0)
case = dict(C.CASES['S6b.N0.1'], bodies=[C.rigid(C.stadium(2, 4, z[0], z[1]))])
s = M.Scene(case, pose, dict(M.OPT))
f = s.f
B0 = dict(s.body[0])
ALL = Sp.Tree(s.cells(), 1.0)
rng = np.random.default_rng(5)
A0 = np.r_[rng.uniform(-1, 1, 2 * ALL.n), f.v((1.0, 0.4)), 0.3, 1.0]

def body(t):
    z = path(t)
    c, th = (f.X(z[0]), z[1] - path(0.0)[1])
    return dict(B0, curves=[G.move(q, B0['c'], c, th) for q in B0['curves']], c=c, th=th)

def tree(b):
    tr = Sp.Tree(TC, 1.0)
    tr.leaf[:] &= Sp.facedist(np.concatenate(b['curves']), tr.ij + 0.5) < 2.2
    return tr
TC = s.cells()

def quant(t, r, tr):
    k, n = (r[0], 20 if r == 'now' else int(r[1:]))
    b, b0 = (body(t), body(t - DT))
    g, g0 = (s.geom([b]), s.geom([b0]))
    if k == 's':
        X, W, N, leaf, m, F = Sp.sides(tr, g, n)
        q = m < 0
        X, W, N, leaf = (X[q], W[q], N[q], leaf[q])
        w = 1 / (1 + F[0][q])
        x = X - tr.ij[leaf]
        L = lambda x: np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)], 1)
        lx, ly = (L(x[:, 0]), L(x[:, 1]))
        return np.stack([np.bincount(leaf, W * N[:, d] * w * lx[:, i] * ly[:, j], len(tr.ij)) for i in range(3) for j in range(3) for d in (0, 1)], 1)
    tol = 0.0
    return (tr, g, g0, b, b0, n)

def val(t, r, tr, how=None):
    if r[0] == 's':
        return quant(t, r, tr)
    kind = r[0]
    n = int(r[1:])
    b, b0 = (body(t), body(t - DT))
    g, g0 = (s.geom([b]), s.geom([b0]))
    how = (1 if FIRST else int(kw.get('how', 2))) if how is None else how
    Sp.PIECE = how
    Sp.RULE = None
    Sp.XB = 0
    X, W, leaf, mat, F = Sp.quadrature(tr, g, 1e-06 if how == 0 else 0.0, n, extra=(g0,), inside=True)
    if kind == 'v':
        q = mat < 0
        X, W, leaf = (X[q], W[q], leaf[q])
        w = 1 / (1 + F[0][q])
        dw = -(w * w)[:, None] * F[1][q]
        x = X - tr.ij[leaf]
        L = lambda x: np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)], 1)
        D = lambda x: np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1], 1)
        lx, ly, dx, dy = (L(x[:, 0]), L(x[:, 1]), D(x[:, 0]), D(x[:, 1]))
        return np.stack([np.bincount(leaf, W * z, len(tr.ij)) for i in range(3) for j in range(3) for z in (w * dx[:, i] * ly[:, j] + dw[:, 0] * lx[:, i] * ly[:, j], w * lx[:, i] * dy[:, j] + dw[:, 1] * lx[:, i] * ly[:, j])], 1)
    s.body = [b]
    o = s.ops(tr, g, X, W, leaf, mat, F)
    s.body = [b0]
    up = s.at(tr, g0, X, A0, leaf=None, mat=mat if how == 2 else g0.mat(X))
    s.body = [b]
    r_ = o.tval(up)
    if how == 2:
        Xs, Ws = Sp.swept(b0['curves'], b0['c'], b['c'], b['th'] - b0['th'], 1.0, n)
        s.body = [b0]
        dv = s.at(tr, g0, Xs, A0, mat=np.zeros(len(Xs), int)) - s.at(tr, g0, Xs, A0, mat=np.full(len(Xs), -1))
        s.body = [b]
        q = s.ops(tr, g, Xs, Ws, mat=g.mat(Xs))
        r_ = r_ + q.tval(dv[q.order])
    return r_[:, None]

def E(t, r, tr):
    return val(t, 'v8', tr, 0) - val(t, 'v20', tr, 2) if r == 'now' else val(t, 'w8', tr, 0) - val(t, 'w20', tr, 2) if r == 'noww' else val(t, r, tr) - val(t, r[0] + '20', tr)

def ch(a, b):
    z = abs(a - b)
    return float(np.where(np.isfinite(z), z, 0).max())
P = lambda t: np.concatenate(body(t)['curves'])

def sd(t, v):
    p = P(t)
    return float(Sp.sdist(p, np.array([0, len(p)]), np.array([v], float))[0])

def ext(t):
    e = np.array([Sp.ends(p) for p in Sp.quarter(P(t))]).reshape(-1, 2)
    return np.r_[e.min(0), e.max(0)]

def events():
    T = np.linspace(0.5 if kw['near'] == 'side' else 1.0, 1.5, 1001)
    V = np.array([(i, j) for i in range(-12, 13) for j in range(-12, 13)], float)
    S = np.array([Sp.sdist(P(t), np.array([0, len(P(t))]), V) for t in T])
    X = np.array([ext(t) for t in T])
    O = {}
    for a, b, u, v in zip(T, T[1:], S, S[1:]):
        for i in np.flatnonzero(u * v < 0):
            if v[i] < 0 and 'vertex' not in O:
                O['vertex'] = (brentq(lambda t: sd(t, V[i]), a, b, xtol=1e-14), V[i].tolist())
            if v[i] > 0 and 'birth' not in O:
                te = brentq(lambda t: sd(t, V[i]), a, b, xtol=1e-14)
                n = [k for k in range(len(V)) if abs(V[k] - V[i]).max() <= 1]
                ins = {tuple(V[k]) for k in n if sd(te - 1e-07, V[k]) < 0}
                if any((all(((V[i][0] + x + p, V[i][1] + y + q) in ins for p in (0, 1) for q in (0, 1))) for x in (-1, 0) for y in (-1, 0))):
                    O['birth'] = (te, V[i].tolist())
    L = [(brentq(lambda t: ext(t)[k] - z, a, b, xtol=1e-14), ('left', 'low', 'right', 'high')[k], z) for k in range(4) for a, b, u, v in zip(T, T[1:], X[:, k], X[1:, k]) for z in range(int(np.ceil(min(u, v))), int(np.floor(max(u, v))) + 1)]
    O['touch'] = (min(L)[0], min(L)[1:])
    return {f'side{i}': (q[0], q[1:]) for i, q in enumerate(sorted(L)) if q[1] in ('left', 'right')} if kw['near'] == 'side' else O
if 'near' in kw:
    for nm, (te, w) in events().items():
        tr = tree(body(te))
        for r in RL:
            a, b = (te - 0.00041, te + 0.00059)
            va, vb = (E(a, r, tr), E(b, r, tr))
            L = [ch(va, vb)]
            for _ in range(24):
                m = 0.5 * (a + b)
                vm = E(m, r, tr)
                if m > te:
                    b, vb = (m, vm)
                else:
                    a, va = (m, vm)
                L.append(ch(va, vb))
            S = [ch(E(te + e, r, tr), E(te - e, r, tr)) for e in 10.0 ** (-np.arange(3.0, 12.0))]
            print(f'{nm:6s} t {te:.9f} {w} rule {r:4s} halvings 0, 4, ... 24:', ' '.join((f'{L[j]:.1e}' for j in range(0, 25, 4))), '| + and - eps, 1e-3 ... 1e-11:', ' '.join((f'{x:.0e}' for x in S)), '| error itself %.1e' % abs(np.nan_to_num(va)).max(), flush=True)
if 'scan' in kw:
    n0 = int(kw['scan'])
    T = np.linspace(0.5, 1.5, n0 + 1) + 0.00037
    for r in RL:
        c = []
        for a, b in zip(T, T[1:]) if 'part' not in kw else []:
            tr = tree(body(0.5 * (a + b)))
            c.append(ch(E(a, r, tr), E(b, r, tr)))
        pt = [int(x) for x in kw.get('part', '0:1').split(':')]
        for i in range(pt[0], n0, pt[1]) if 'part' in kw else np.argsort(c)[::-1][:3]:
            a, b = (T[i], T[i + 1])
            tr = tree(body(0.5 * (a + b)))
            va, vb = (E(a, r, tr), E(b, r, tr))
            L = [ch(va, vb)]
            for _ in range(24):
                m = 0.5 * (a + b)
                vm = E(m, r, tr)
                x, y = (ch(va, vm), ch(vm, vb))
                if x >= y:
                    b, vb = (m, vm)
                    L.append(x)
                else:
                    a, va = (m, vm)
                    L.append(y)
            print(f"scan{(' first build' if FIRST else '')} path {sys.argv[1]} rule {r:4s} from t {T[i]:.5f} halvings 0, 4, ... 24:", ' '.join((f'{L[j]:.1e}' for j in range(0, 25, 4))), '| t %.9f' % a, flush=True)
