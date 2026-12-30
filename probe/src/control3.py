"""control3.py: every 3-D reference: own error, how weak a mixture it judges, and planted faults (single load 6 %, one mixture 12 %, holding force 6 %): all must be a MISS, the coarser reference a pass. Whole and two-thirds cells: lines 5 / 10"""
import os, glob, numpy as np, score3
from scene3 import Scene3
r = np.random.default_rng(1); T = {k: [0, 0] for k in ('single', 'mixture', 'hold', 'coarser passes')}
for f in sorted(glob.glob(os.path.join(score3.HERE, 'scenes3/*.json'))):
    try: S = Scene3(f); z, own = score3.refer(S)
    except FileNotFoundError: print(os.path.basename(f), 'no reference'); continue
    Q = z['P']; m = [j for j, n in enumerate(S.names) if n != 'old']; G = score3.sym(Q)[np.ix_(m, m)]; d = np.sqrt(np.diag(G)); w, V = np.linalg.eigh(G/np.outer(d, d)); k = w > 1e-7*w.max(); ok = own[0] <= 1 and own[1] <= 2; print('%-28s own %.2f / %.2f, loads %d, weakest mixture %.1e: %s' % (S.name, *own, len(m), w.min()/w.max(), 'judged' if ok else 'TOLD, NOT JUDGED on whole cells' ), '' if own[0] <= .5 and own[1] <= 1 else '(half cells: not judged)')
    if not ok: continue
    v = lambda P: (lambda c: c['worst'] > 5 or c['worst_mix'] > 10)(score3.compare(S, P, Q)); n = lambda k, b: T.__setitem__(k, [T[k][0]+bool(b), T[k][1]+1])
    if 'P0' in z: n('coarser passes', not v(z['P0']))
    for j in m:
        for s in (.94, 1.06): e = np.ones(len(Q)); e[j] = s**.5; n('single', v(Q*np.outer(e, e)))
    B = d[:, None]*V[:, k]*np.sqrt(w[k])
    for _ in range(20): a = r.standard_normal(k.sum()); a /= np.linalg.norm(a); P = Q.copy(); P[np.ix_(m, m)] += r.choice([-.12, .12])*np.outer(B@a, B@a); n('mixture', v(P))
    if S.hold:
        i = m[:6]; o = S.names.index('old'); A = np.stack([S.resultant(j, 0) for j in i], 1); F = np.linalg.solve(A, score3.held(S, Q))
        for s in (.94, 1.06): P = Q.copy(); P[i, o] -= Q[np.ix_(i, i)]@F*(s-1); P[o, i] = P[i, o]; n('hold', v(P))
for k, (a, b) in T.items(): print('%-16s %d of %d' % (k, a, b))
