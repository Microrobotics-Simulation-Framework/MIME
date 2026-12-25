"""The mark by a second search, space: dense points with normals on every surface; which wall is near which comes from nearest-point trees alone.
Within the size an edge asks (taken from the rule: this one thing is shared) of that edge nothing is asked here. python look3.py NAME SET[/SET..]"""
import sys, numpy as np, rule3
from scipy.spatial import cKDTree
import run4
TOL = 1.4
def points(rule, fine=.25, h0=.12, most=1.2e6):
    A = [(i, f, la, lb) for i, q in enumerate(rule.sh) for f, la, lb in q.patches()]; P = []
    for i, f, la, lb in A: m = [max(2, int(np.ceil(l / h0))) for l in (la, lb)]; a = np.stack(np.meshgrid(*[(np.arange(k) + .5) / k for k in m], indexing='ij'), -1).reshape(-1, 2); P.append([a, np.tile([1 / m[0], 1 / m[1]], (len(a), 1))])
    O = rule3.O8 * 2 - 1.
    for it in range(8):
        Z = [f(a) for (i, f, _, _), (a, h) in zip(A, P)]; X, N = np.concatenate([z[0] for z in Z]), np.concatenate([z[1] for z in Z]); own = np.concatenate([np.full(len(p[0]), i) for (i, *_), p in zip(A, P)]); d = np.concatenate([(p[1] * [la, lb]).max(1) for (_, _, la, lb), p in zip(A, P)])
        near = np.full(len(X), np.inf); o = (N @ O.T).argmax(1)
        for k in range(8):
            I = np.flatnonzero(o == k); J = np.flatnonzero(N @ O[k] / 3**.5 < -.2)
            if len(I) and len(J): near[I] = cKDTree(X[J]).query(X[I])[0]
        big = d > np.maximum(fine * near, .02); s = 0
        if not big.any() or len(X) + 3 * big.sum() > most: break
        for q, (_, _, la, lb) in zip(P, A):
            b = big[s:s + len(q[0])]; s += len(q[0]); a, h = q; c = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)]) / 4; q[0] = np.r_[a[~b], (a[b][:, None] + c * h[b][:, None]).reshape(-1, 2)]; q[1] = np.r_[h[~b], np.repeat(h[b] / 2, 4, 0)]
    return X, N, own, d
def look(rule):
    X, N, own, d = points(rule); keep = np.ones(len(X), bool)
    for i, q in enumerate(rule.sh): m = own == i; keep[m] = ~rule.buried(i, X[m])
    X, N, own = X[keep], N[keep], own[keep]; T = cKDTree(X); n = rule.num
    def ball(D, r0=6.):
        r = np.full(len(X), r0); j = np.full(len(X), -1); live = np.arange(len(X))
        for _ in range(60):
            c = X[live] + r[live, None] * D[live]; _, i = T.query(c); w = X[i] - X[live]; a = (w * D[live]).sum(1); rr = (w * w).sum(1); v = np.where(a > 1e-7 * np.sqrt(rr), rr / np.maximum(2 * a, 1e-300), np.inf); m = v < r[live] * (1 - 1e-6); r[live[m]] = v[m]; j[live[m]] = i[m]; live = live[m]
            if not len(live): break
        return 2 * r, j
    t, j = ball(-N); face = (j >= 0) & ((N * N[j]).sum(1) < -1e-6); S = np.where(face, t, np.inf) / n['rho']; curved = np.array([not q.flat for q in rule.sh])[own]; R = np.array([q.t if not q.flat else np.inf for q in rule.sh])[own]; S = np.minimum(S, R / n['rho'])
    g, j = ball(N); ok = j >= 0; K = np.array([q.k for q in rule.sh])[own]; kk = abs(K + np.where(ok, K[j], 0)); l = np.where(kk > 1e-9, np.sqrt(2 * g / np.maximum(kk, 1e-300)), np.inf); f = np.where(ok & (own != own[j]), np.maximum(g / n['gamma'], l / n['kappa']), np.inf); S = np.minimum(S, f)
    for i, q in enumerate(rule.sh):                                  # near a tip the rule asks no more than at the tip edge's own size from it
        for e in getattr(q, 'edges', []):
            if hasattr(q, 'tips') and e[0] == 'l' and q.N[e[1]] @ q.N[e[1] - 1] < -1e-9:
                EX, ES = rule.line(i, e); I = np.flatnonzero(own == i); r, m = cKDTree(EX).query(X[I]); S[I[r < 1.02 * ES[m]]] = np.inf
    k = S < 4; s = object.__new__(rule3.Rule); s.sh, s.num, s.X, s.S, s.smin, s.smax = rule.sh, n, X[k], S[k] * TOL, 0., 1.; s.classes(); return s
if __name__ == '__main__':
    for st in sys.argv[2].split('/'):
        b, (sh, kw), cav, half = run4.build(sys.argv[1]); n, old = run4.num(st); r = rule3.Rule(sh, n, own=not old, edge=not old, tip=st[0] not in 'ox', sp=.25, **kw); S, c = rule3.tree(r, np.full(3, -half), 1., int(2 * half)); L = look(rule3.Rule(sh, n, sp=.25, **kw)); print(sys.argv[1], st, 'cells', c, 'points', L.points, 'marked', rule3.mark(L, S, np.full(3, -half), 1., int(2 * half)), flush=True)
