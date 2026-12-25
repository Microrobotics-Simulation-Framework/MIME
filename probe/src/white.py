"""white.py OUT SEED KIND I...: each load alone, and together with one white load in the same block; stops and true errors against the dense answer."""
import sys, os
ARG = list(sys.argv)
sys.argv = ['bend.py', ARG[1], ARG[2]]
import bend, json, time
from bend import *
OUT, SEED, KIND, IDS = ARG[1], int(ARG[2]), ARG[3], [int(x) for x in ARG[4:]]
for i in IDS:
    levels.KCUT = 1e-12
    c = poly.harder(SEED, i, KIND) if KIND in ('deep', 'line') else poly.draw(SEED, i)
    if KIND == 'again':
        c['nest'] = 2.0
    rand = np.random.default_rng((SEED, i, 5))
    q = poly.make(c)
    Y = WDisc(q, 'wet')
    big, mid = np.array([l.vol for l in Y.leaves]), np.array([l.x0 + l.h * l.md for l in Y.leaves])
    Y.assemble()
    nl, n = Y.nl, Y.n
    P = FaceMap(Y)
    sd = q.side(mid)
    ia, ib = int(np.argmax(np.where(sd > 0, big, 0))), int(np.argmax(np.where(sd < 0, big, 0)))
    A, leaf = csr(Y.D, Y.cols, n)
    f, y, m = np.zeros((n, 4)), np.zeros((len(Y.pi), 4)), np.zeros((3 * nl, 4))
    f[:, 0] = A.T @ rand.standard_normal(A.shape[0])
    u = rand.standard_normal(n) / np.sqrt(Y.kd)
    y[:, 1], m[:, 1] = Y.F @ u, Y.Bm @ u
    for a, w in P.fo.way(ia, ib):
        y[a, 2] += w
    f[:, 3] = A.T @ np.random.default_rng((SEED, i, 6)).standard_normal(A.shape[0])      # the guard: another white load
    C0 = sp.vstack([Y.F, Y.Bm]).tocsr()
    R = sp.block_diag([tree(Y.pi, np.asarray(Y.area), nl) @ Y.Inc, sp.identity(3 * nl)]).tocsr()
    U, _, h = Dense(A, C0, R).solve(f, np.vstack([y, m]))
    U = U.astype(float)
    S = Slots(Y, 'long')
    for v in S.lv:
        v.M = [(q_[0], None, q_[2], q_[3], None if q_[4] is None else True) for q_ in v.M]
    o = dict(scene=c, n=n, left=h['left'])
    for k, nm in enumerate(('body', 'lift', 'unit')):
        for tag, K in (('alone', [k]), ('white', [k, 3])):
            DU = S.Dx(U[:, K])
            fn = np.maximum(nr(f[:, K]), nr(A.T @ (A @ U[:, K])))
            x, H, hit, _ = core.loop(S, Y, P, f[:, K], (y[:, K], m[:, K]), 150, dict(DU=DU, size=nr(DU)), fn, 0)
            o[nm + '_' + tag] = dict(stop=hit, err=H[-1]['err'][0], white=H[-1]['err'][-1])
    json.dump(o, open('%s/g%s%d_%d.json' % (OUT, KIND, SEED, i), 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    print(i, KIND, 'gap %.0e' % c['gap'], 'truth', ' '.join('%.0e' % v for v in h['left']), {k: (v['stop'], '%.0e' % v['err']) for k, v in o.items() if k[-5:] in ('alone', 'white')}, flush=True)
