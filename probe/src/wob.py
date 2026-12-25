"""wob.py OUT SEED KIND I...: how far the exact answer of a stored system moves when its numbers change in the last bit: the roots, the rows, the loads, one at a time; dense solves. And the answer of the loop against the moved ones."""
import sys, os
ARG = list(sys.argv)
sys.argv = ['bend.py', ARG[1], ARG[2]]
import bend, json, time
from bend import *
OUT, SEED, KIND, IDS = ARG[1], int(ARG[2]), ARG[3], [int(x) for x in ARG[4:]]
for i in IDS:
    t0 = time.time()
    c = poly.harder(SEED, i, KIND) if KIND in ('deep', 'line') else poly.draw(SEED, i)
    if KIND == 'again':
        c['nest'] = 2.0
    rand = np.random.default_rng((SEED, i, 5))
    levels.KCUT = 1e-12
    q = poly.make(c)
    Y = WDisc(q, 'wet')
    big, mid = np.array([l.vol for l in Y.leaves]), np.array([l.x0 + l.h * l.md for l in Y.leaves])
    vol = np.array([l.vol / l.h**3 for l in Y.leaves])
    Y.assemble()
    nl, n = Y.nl, Y.n
    P = FaceMap(Y)
    sd = q.side(mid)
    ia, ib = int(np.argmax(np.where(sd > 0, big, 0))), int(np.argmax(np.where(sd < 0, big, 0)))
    A, leaf = csr(Y.D, Y.cols, n)
    f, y, m = np.zeros((n, 3)), np.zeros((len(Y.pi), 3)), np.zeros((3 * nl, 3))
    f[:, 0] = A.T @ rand.standard_normal(A.shape[0])
    u = rand.standard_normal(n) / np.sqrt(Y.kd)
    y[:, 1], m[:, 1] = Y.F @ u, Y.Bm @ u
    for a, w in P.fo.way(ia, ib):
        y[a, 2] += w
    C0 = sp.vstack([Y.F, Y.Bm]).tocsr()
    R = sp.block_diag([tree(Y.pi, np.asarray(Y.area), nl) @ Y.Inc, sp.identity(3 * nl)]).tocsr()
    g = np.vstack([y, m])
    De = Dense(A, C0, R)
    U, _, h = De.solve(f, g)
    size = nr(mul(A, U)).astype(float)
    r = np.random.default_rng(3)
    bit = lambda M: sp.csr_matrix((M.data * (1 + 2.2e-16 * r.choice([-1., 1.], len(M.data))), M.indices, M.indptr), M.shape)
    dist = lambda V: (nr(mul(A, V - U)) / size).astype(float).tolist()
    o = dict(scene=c, n=n, left=h['left'], info=De.info, moved={})
    for nm, A1, C1, s in (('roots', bit(A), C0, 0), ('roots2', bit(A), C0, 0), ('rows', A, bit(C0), 0), ('loads', A, C0, 1)):
        e = lambda x: x * (1 + s * 2.2e-16 * r.choice([-1., 1.], x.shape))
        D1 = De if s else Dense(A1, C1, R)
        V, _, h1 = D1.solve(e(f), e(g))
        o['moved'][nm] = dict(d=dist(V), left=h1['left'])
    S = Slots(Y, 'long')
    A2, _ = csr([x.full() for x in S.roots[:S.nl]], [np.asarray(x) for x in S.cols[:S.nl]], n)
    V, _, h2 = Dense(A2, C0, R).solve(f, g)
    o['store'] = dict(d=dist(V), left=h2['left'])               # the exact answer of the roots as the loop stores them
    fn = [np.maximum(nr(f[:, [k]]), nr(A.T @ (A @ U[:, [k]].astype(float)))) for k in range(3)]
    for v in S.lv:
        v.M = [(q_[0], None, q_[2], q_[3], None if q_[4] is None else True) for q_ in v.M]
    o['loop'] = {}
    for k, nm in enumerate(('body', 'lift', 'unit')):
        DU = S.Dx(U[:, [k]].astype(float))
        x, H, hit, _ = core.loop(S, Y, P, f[:, [k]], (y[:, [k]], m[:, [k]]), 200, dict(DU=DU, size=nr(DU)), fn[k], 0)
        o['loop'][nm] = dict(stop=hit, to_truth=float(nr(A @ (x - U[:, [k]].astype(float)))[0] / size[k]), to_store=float(nr(A2 @ (x - V[:, [k]].astype(float)))[0] / size[k]), H=[[float('%.2e' % v) for v in (z['energy'], z['whole'], z['rows'], max(z['err']))] for z in H][::5])
    json.dump(o, open('%s/w%s_%d.json' % (OUT, KIND, i), 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    s = lambda d: ' '.join('%.0e' % x for x in d)
    print(i, KIND, 'gap %.0e' % c['gap'], 'n', n, 'left', s(o['left']), '| moved by last bits: roots', s(o['moved']['roots']['d']), '/', s(o['moved']['roots2']['d']), 'rows', s(o['moved']['rows']['d']), 'loads', s(o['moved']['loads']['d']), '| stored roots', s(o['store']['d']), '| loop', {k: (v['stop'], '%.0e' % v['to_truth'], '%.0e' % v['to_store']) for k, v in o['loop'].items()}, '%.0f s' % (time.time() - t0), flush=True)
