"""own truth check at rest: triangles fitted to the outline (graded into corners and films), quadratic speeds, linear pressure; resistance matrix. python fem.py OUT KIND GAP Q,.."""
import sys, json, math, numpy as np, scipy.sparse as sp, triangle, lean, bank, scene
def mesh(P, q):
    seg = lean.sides(P)[0]; V, lam = lean.corners(P, 1., .02); S = []; n = 0; E = []
    for Q in P: k = len(Q); E += [(n+i, n+(i+1) % k) for i in range(k)]; n += k
    def size(X):
        d = np.array([[lean._pq(*x, *s) for s in seg] for x in X]); d.sort(1); return q*np.minimum(.25, np.maximum(.35*(d[:, 0]+d[:, 1]), .2*lam.min()))
    m = triangle.triangulate(dict(vertices=np.concatenate(P), segments=np.array(E)), 'pq30a%g' % (.03*q*q))
    for _ in range(25):
        X = m['vertices'][m['triangles']]; A = abs((X[:, 1, 0]-X[:, 0, 0])*(X[:, 2, 1]-X[:, 0, 1])-(X[:, 2, 0]-X[:, 0, 0])*(X[:, 1, 1]-X[:, 0, 1]))/2; w = .45*size(X.mean(1))**2; c = X.mean(1); o = np.zeros(len(c), bool)
        for Q in P[1:]: o |= lean.inpoly(c, Q)
        w[o] = 9
        if (A <= w).all(): break
        m['triangle_max_area'] = np.maximum(w, A/6)[:, None]; m = triangle.triangulate(m, 'rpq30a')
    X = m['vertices']; T = m['triangles']; c = X[T].mean(1); o = np.zeros(len(c), bool)
    for Q in P[1:]: o |= lean.inpoly(c, Q)
    T = T[~o]; u, T = np.unique(T, return_inverse=True); return X[u], T.reshape(-1, 3)
def solve(P, ref, q):
    X, T = mesh(P, q); E = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); E, inv = np.unique(E, axis=0, return_inverse=True); n = len(X); D = np.hstack([T, n+inv.reshape(3, -1).T]); Y = np.vstack([X, X[E].mean(1)]); N = len(Y); e = X[T]; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); Ji = np.linalg.inv(J); dA = abs(np.linalg.det(J))/2; g = np.stack([-Ji.sum(1), Ji[:, 0], Ji[:, 1]], 1)
    L = np.array([[2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]]); G = np.zeros((len(T), 3, 6, 2))
    for k in range(3):
        for a in range(3): G[:, k, a] = (4*L[k, a]-1)*g[:, a]; b, c = (a+1) % 3, (a+2) % 3; G[:, k, 3+a] = 4*(L[k, b]*g[:, c]+L[k, c]*g[:, b])
    w = dA[:, None]/3; x, y = G[..., 0], G[..., 1]; op = lambda a, b: np.einsum('tk,tka,tkb->tab', np.broadcast_to(w, a.shape[:2]), a, b); r = np.repeat(D, 6, 1).ravel(); c = np.tile(D, (1, 6)).ravel(); xy = op(y, x)
    K = sp.csr_matrix((np.concatenate([(2*op(x, x)+op(y, y)).ravel(), xy.ravel(), xy.transpose(0, 2, 1).ravel(), (2*op(y, y)+op(x, x)).ravel()]), (np.r_[r, r, r+N, r+N], np.r_[c, c+N, c, c+N])), (2*N, 2*N)); B = sp.csr_matrix((np.concatenate([np.einsum('tk,ka,tkb->tab', np.broadcast_to(w, x.shape[:2]), L, z).ravel() for z in (x, y)]), (np.tile(np.repeat(T, 6, 1).ravel(), 2), np.r_[np.tile(D, (1, 3)).ravel(), np.tile(D, (1, 3)).ravel()+N])), (n, 2*N))
    own = np.full(N, -1)
    for i, Q in enumerate(P):
        for a, b in zip(Q, np.roll(Q, -1, 0)): t = b-a; l = np.hypot(*t); z = Y-a; s = z@t/l; own[(abs(z[:, 0]*t[1]-z[:, 1]*t[0])/l < 1e-9) & (s > -1e-9) & (s < l+1e-9)] = i
    m = 3*(len(P)-1); U = np.zeros((2*N, m))
    for b in range(len(P)-1): i = np.flatnonzero(own == b+1); U[i, 3*b] = 1; U[i+N, 3*b+1] = 1; U[i, 3*b+2] = -(Y[i, 1]-ref[b][1]); U[i+N, 3*b+2] = Y[i, 0]-ref[b][0]
    f = np.flatnonzero(np.tile(own < 0, 2)); A = sp.bmat([[K[f][:, f], B[:, f].T], [B[:, f], -1e-11*sp.eye(n)]], format='csr'); b = -np.vstack([(K@U)[f], B@U]); import pypardiso; s = pypardiso.PyPardisoSolver(mtype=11); z = s.solve(A, np.asfortranarray(b)); V = U.copy(); V[f] += z[:len(f)]; return V.T@(K@V), len(T)
if __name__ == '__main__':
    kind, g = sys.argv[2], float(sys.argv[3]); C, S, mv = scene.scene(kind, g)
    for q in map(float, sys.argv[4].split(',')): R, n = solve([np.array(p, float) for p in [C]+list(S)], [p.mean(0) for p in S], q); m = np.concatenate([np.arange(3*b, 3*b+3) for b in mv]); r = dict(kind=kind, g=g, q=q, tri=n, e=bank.err(R[np.ix_(m, m)], bank.REF[kind, g], kind)); open(sys.argv[1], 'a').write(json.dumps(r)+'\n'); print(r, flush=True)
