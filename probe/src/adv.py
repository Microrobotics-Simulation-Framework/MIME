"""adv.py OUT SEED KIND I...: loads whose answer holds a set share of the flow the cycle sees least (or most): alone, and with a white load in the block."""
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
    def ritz(q, steps):
        q = q / nr(A @ q)
        Q, KQ, T = [q], [A.T @ (A @ q)], np.zeros((steps, steps))
        for k in range(steps):
            w = P.back(S.cycle(P.rest(KQ[k])))
            for _ in range(2):
                cc = np.array([(a * w).sum() for a in KQ])
                T[:k + 1, k] += cc
                w = w - np.concatenate(Q, 1) @ cc[:, None]
            b = nr(A @ w)[0]
            if not b > 1e-14 or k == steps - 1:
                break
            Q.append(w / b), KQ.append(A.T @ (A @ Q[-1]))
        t = np.triu(T[:len(Q), :len(Q)])
        e, V = np.linalg.eigh(t + np.triu(t, 1).T)
        ok = np.flatnonzero(e > 1e-11)
        return [(e[j], P.back(np.concatenate(Q, 1) @ V[:, [j]])) for j in (ok[0], ok[-1])]
    o = dict(scene=c, n=n)
    for tag, (e, v) in zip(('least', 'most'), ritz(U[:, :1], 60)):
        zv = P.back(S.cycle(P.rest(A.T @ (A @ v))))
        x0 = U[:, :1] / nr(A @ U[:, :1]) + 1e-3 * v / nr(A @ v)
        g = np.hstack([A.T @ (A @ x0), f[:, [3]]])
        zero = (np.zeros((len(Y.pi), 2)), np.zeros((3 * nl, 2)))
        W, _, h = Dense(A, C0, R).solve(g, np.vstack(zero))
        W = W.astype(float)
        o[tag] = dict(lam=e, seen=float((v * (A.T @ (A @ zv))).sum() / (nr(A @ v)[0]**2)), left=h['left'], truth_off=float(nr(A @ (W[:, :1] - x0))[0]))
        for nm, K in (('alone', [0]), ('white', [0, 1])):
            DU = S.Dx(W[:, K])
            fn = np.maximum(nr(g[:, K]), nr(A.T @ (A @ W[:, K])))
            x, H, hit, _ = core.loop(S, Y, P, g[:, K], (zero[0][:, K], zero[1][:, K]), 150, dict(DU=DU, size=nr(DU)), fn, 0)
            o[tag][nm] = dict(stop=hit, err=H[-1]['err'][0])
    json.dump(o, open('%s/v%s%d_%d.json' % (OUT, KIND, SEED, i), 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    print(i, KIND, 'gap %.0e' % c['gap'], ' | '.join('%s lam %.0e seen %.0e truth %.0e off %.0e alone %s %.0e white %s %.0e' % (t, o[t]['lam'], o[t]['seen'], max(o[t]['left']), o[t]['truth_off'], o[t]['alone']['stop'], o[t]['alone']['err'], o[t]['white']['stop'], o[t]['white']['err']) for t in ('least', 'most')), flush=True)
