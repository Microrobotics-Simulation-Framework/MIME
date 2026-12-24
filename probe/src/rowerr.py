import sys, os, json
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H + '/code')
import numpy as np, cases25 as C, model as M, space as Sp, re
out, a, b, n, rules = (sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(','))
kw = {k: float(v) for k, v in (z.split('=') for z in sys.argv[6:])}
near = kw.pop('near', 0)
chg = kw.pop('chg', 0)
dt = kw.pop('dt', 0.002)
h = kw.get('h', 1.0)
case = dict(C.CASES['S6b.N0.1'])
P = case['pose']
pose = C.poses('S6b.N0.1')[2]
opt = dict(M.OPT, h=h, scale=h)

def geo(t):
    z = P(t)
    case['bodies'] = [C.rigid(C.stadium(2, 4, z[0], z[1]))]
    s = M.Scene(case, pose, opt)
    return (s.geom(), s)

def I(tr, g, go, rule):
    Sp.XB = int(rule[-1] == 'x')
    rule = rule.rstrip('x')
    Sp.PIECE = int(rule[0] == 'p')
    if rule[0] == 'p':
        o = rule[1:]
        Sp.RULE = None
        tol = 0.0
    elif rule[0] == 't':
        e, o = rule[1:].split('o')
        Sp.RULE = None
        tol = 10.0 ** (-float(e))
    else:
        k, d, o = re.match('k(\\d+)d([\\w.]+)o(\\d+)', rule).groups()
        Sp.RULE = (int(k), float(d))
        tol = 0.0
    c0 = Sp.CNT['ev']
    X, W, leaf, mat, F = Sp.quadrature(tr, g, tol, int(o), extra=(go,), inside=True)
    N = len(W)
    ev = Sp.CNT['ev'] - c0
    q = mat < 0
    X, W, leaf = (X[q], W[q], leaf[q])
    w = 1 / (1 + h * F[0][q])
    dw = -h * (w * w)[:, None] * F[1][q]
    x = X / h - tr.ij[leaf]
    L = lambda x: np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)], 1)
    D = lambda x: np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1], 1) / h
    R = []
    lx, ly, dx, dy = (L(x[:, 0]), L(x[:, 1]), D(x[:, 0]), D(x[:, 1]))
    for i in range(3):
        for j in range(3):
            f = lx[:, i] * ly[:, j]
            R += [np.bincount(leaf, W * (w * dx[:, i] * ly[:, j] + dw[:, 0] * f), len(tr.ij)), np.bincount(leaf, W * (w * lx[:, i] * dy[:, j] + dw[:, 1] * f), len(tr.ij))]
    return (np.stack(R, 1) / h, N, ev, np.bincount(leaf, minlength=len(tr.ij)))
res = []
prev = {}
for t in np.linspace(a, b, n):
    (g, s), (go, _) = (geo(t), geo(t - dt))
    tr = Sp.Tree(s.cells(), h)
    assert tr.K == 0
    tr.leaf[:] &= Sp.facedist(np.concatenate(sum([b['curves'] for b in s.body], [])), (tr.ij + 0.5) * h) < near * h if near else True
    row = dict(t=float(t))
    for j, r in enumerate(rules):
        v, N, ev, cnt = I(tr, g, go, r)
        if j == 0:
            R = v
        e = abs(v - R).max(1)
        i = int(e.argmax())
        row[r] = [N, ev, float(e.max()), float(np.sqrt((e ** 2).sum())), tr.ij[i].tolist(), int(cnt[i])]
        if chg and j:
            key = {tuple(z): i_ for i_, z in enumerate(tr.ij.tolist())}
            if r in prev:
                q = prev[r]
                d = sorted(((float(abs((v - R)[i_] - q[z][0]).max()), z, q[z][1], int(cnt[i_])) for z, i_ in key.items() if z in q), reverse=True)[:2]
                print(f'{t:.5f} {r} cells whose error changed most since the last instant: ' + '; '.join(('%.1e %s points %d to %d' % z for z in d)))
            prev[r] = {z: ((v - R)[i_], int(cnt[i_])) for z, i_ in key.items()}
        for c in ((-2, -6), (-3, 3)):
            k = np.flatnonzero((tr.ij == c).all(1) & tr.leaf)
            row[r] += [int(cnt[k[0]]), float(e[k[0]])] if len(k) else [0, 0.0]
    res.append(row)
json.dump(res, open(out, 'w'))
for r in rules:
    z = [q[r] for q in res]
    print(f"{r:12s} points {np.mean([q[0] for q in z]):.0f} evaluated {np.mean([q[1] for q in z]):.0f} | largest error: most {max((q[2] for q in z)):.1e} median {np.median([q[2] for q in z]):.1e} at t {res[int(np.argmax([q[2] for q in z]))]['t']:.5f} cell {z[int(np.argmax([q[2] for q in z]))][4:6]} | root sum sq most {max((q[3] for q in z)):.1e} | cell A {sorted({q[6] for q in z})} most {max((q[7] for q in z)):.1e} | cell B {sorted({q[8] for q in z})} most {max((q[9] for q in z)):.1e}")
