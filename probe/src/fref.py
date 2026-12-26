"""Slow viscous flow on a mesh fitted to the outlines: quadratic curved triangles for velocity, linear continuous pressure, graded to corners and gaps."""
import numpy as np, scipy.sparse as sp, triangle
from pypardiso import PyPardisoSolver
from geo import Disc, Poly
def rule():
    a, b, c, d = .063089014491502, .249286745170910, .310352451033785, .053145049844816; P, W = [], []
    for z, w in ((a, .050844906370207), (b, .116786275726379)):
        for p in ((z, z, 1-2*z), (z, 1-2*z, z), (1-2*z, z, z)): P.append(p); W.append(w)
    e = 1-c-d
    for p in ((c, d, e), (d, c, e), (c, e, d), (e, c, d), (d, e, c), (e, d, c)): P.append(p); W.append(.082851075618374)
    return np.array(P), np.array(W)
Lq, Wq = rule(); l = Lq
N2 = np.stack([l[:, 0]*(2*l[:, 0]-1), l[:, 1]*(2*l[:, 1]-1), l[:, 2]*(2*l[:, 2]-1), 4*l[:, 0]*l[:, 1], 4*l[:, 1]*l[:, 2], 4*l[:, 2]*l[:, 0]], 1)
Dl = np.zeros((len(l), 6, 3))
for i in range(3): Dl[:, i, i] = 4*l[:, i]-1
for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))): Dl[:, 3+k, i], Dl[:, 3+k, j] = 4*l[:, j], 4*l[:, i]
D2 = Dl[:, :, 1:]-Dl[:, :, :1]
def inside(b, X, tol=0.):
    """strictly inside the solid by tol"""
    if isinstance(b, Disc): r = np.hypot(*(X-b.c).T); return r > b.a+tol if b.outer else r < b.a-tol
    s = np.max([(X-V)@N*(-1 if b.outer else 1) for V, N in zip(b.V, b.N)], 0)
    return s > tol if b.outer else s < -tol
def ray(P, N, b, own):
    """distance from points along normals to the outline of b (infinite if none)"""
    d = np.full(len(P), np.inf)
    if isinstance(b, Disc):
        if own and not b.outer: return d
        D = P-b.c; B = (D*N).sum(1); q = B*B-((D*D).sum(1)-b.a**2); m = q > 0; r = np.sqrt(np.where(m, q, 0))
        for z in (-B-r, -B+r): k = m & (z > 1e-13) & (z < d); d[k] = z[k]
        return d
    for V, T, L in zip(b.V, b.T, b.L):
        n = np.array([T[1], -T[0]]); c = N@n; h = ((V-P)*n).sum(1)
        with np.errstate(all='ignore'): t = h/c; s = ((P+t[:, None]*N-V)@T); k = (t > 1e-13) & (s >= 0) & (s <= L) & (t < d)
        d[k] = t[k]
    return d
def portions(bodies, ib):
    """wet parts of each straight side of body ib: (P, Q, normal into the fluid)"""
    b = bodies[ib]; R = []
    for V, T, L, N in zip(b.V, b.T, b.L, b.N):
        c = [0., L]
        for j, a in enumerate(bodies):
            if j == ib: continue
            if isinstance(a, Disc):
                D = V-a.c; B = D@T; q = B*B-(D@D-a.a**2)
                if q > 0: c += [-B-np.sqrt(q), -B+np.sqrt(q)]
            else:
                for V2, T2, L2, N2_ in zip(a.V, a.T, a.L, a.N):
                    e = T@N2_
                    if abs(e) < 1e-12: continue
                    t = ((V2-V)@N2_)/e; s = (V+t*T-V2)@T2
                    if -1e-13 <= s <= L2+1e-13: c.append(t)
        c = np.unique(np.clip(c, 0, L))
        for u, v in zip(c[:-1], c[1:]):
            if v-u < 1e-12: continue
            m = V+T*(u+v)/2
            if not any(inside(a, m[None], 0)[0] for j, a in enumerate(bodies) if j != ib): R.append((V+T*u, V+T*v, N*(-1 if b.outer else 1)))
    J = []
    for r in R:                                            # join parts that go straight on
        if J and np.hypot(*(J[-1][1]-r[0])) < 1e-13 and np.allclose(J[-1][2], r[2], atol=1e-12): J[-1] = (J[-1][0], r[1], r[2])
        else: J.append(r)
    return J
def spaced(L, f):
    """places on [0, L] with steps about f(s)"""
    s = 1e-9*L; S = np.unique(np.concatenate([[0, L], np.geomspace(1e-9*L, L/2, 3000), L-np.geomspace(1e-9*L, L/2, 3000), np.linspace(0, L, 3001)])); d = 1/f(S); c = np.r_[0, np.cumsum(.5*(d[1:]+d[:-1])*np.diff(S))]; n = max(1, int(np.ceil(c[-1]))); return np.interp(np.linspace(0, c[-1], n+1), c, S)
def mesh(bodies, q=1., hm=.4, smin=1e-3, lay=1.6, grow=.35):
    """q scales every step"""
    P, S, arcs = [], [], []
    def add(X):
        o = []
        for x in X: P.append(x); o.append(len(P)-1)
        return o
    par = {}
    allc = np.concatenate([np.array([z for r in portions(bodies, i) for z in r[:2]]).reshape(-1, 2) for i, b in enumerate(bodies) if isinstance(b, Poly)]+[np.zeros((0, 2))])
    def size(X, N, own, t):
        g = np.full(len(X), np.inf)
        for j, a in enumerate(bodies): g = np.minimum(g, ray(X, N, a, j == own))
        d = np.min(np.hypot(X[:, None, 0]-allc[:, 0], X[:, None, 1]-allc[:, 1]), 1) if len(allc) else np.full(len(X), np.inf)
        return np.maximum(q*np.minimum(np.minimum(hm, g/lay), smin*t+grow*d), 1e-7)
    for i, b in enumerate(bodies):
        if isinstance(b, Disc):
            z = np.linspace(0, 2*np.pi, 4001); X = b.c+b.a*np.stack([np.cos(z), np.sin(z)], 1); N = (X-b.c)/b.a; s = np.minimum(size(X, N, i, 1.), q*.3*b.a)
            # let steps grow slowly along the arc
            ds = b.a*2*np.pi/4000
            for _ in range(2):
                for k in range(1, 4001): s[k] = min(s[k], s[k-1]+.3*ds)
                s[0] = s[-1] = min(s[0], s[-1])
                for k in range(3999, -1, -1): s[k] = min(s[k], s[k+1]+.3*ds)
                s[0] = s[-1] = min(s[0], s[-1])
            c = np.r_[0, np.cumsum(.5*(1/s[1:]+1/s[:-1])*ds)]; n = int(np.ceil(c[-1])); th = np.interp(np.arange(n)/n*c[-1], c, z); o = add(b.c+b.a*np.stack([np.cos(th), np.sin(th)], 1))
            for k in range(n): S.append((o[k], o[(k+1) % n])); arcs.append(i)
        else:
            for A, B, N in portions(bodies, i):
                L = np.hypot(*(B-A)); T = (B-A)/L; s = spaced(L, lambda s: size(A+np.outer(s, T), np.repeat(N[None], len(s), 0), i, b.t if not b.outer else 1.)); o = add(np.concatenate([[A], A+np.outer(s[1:-1], T), [B]]))
                S += list(zip(o[:-1], o[1:])); arcs += [-1]*(len(o)-1)
    P = np.array(P); key = np.round(P/1e-11).astype(np.int64); _, f, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); P = P[f]; S = inv[np.array(S)]; arcs = np.array(arcs); m = S[:, 0] != S[:, 1]; S, arcs = S[m], arcs[m]
    H = []
    ct = [b for b in bodies if b.outer][0]
    for b in bodies:
        if b.outer: continue
        r = np.random.default_rng(1); X = b.c+r.uniform(-1, 1, (20000, 2))@np.diag([1, 1])*(b.a if isinstance(b, Disc) else 0)
        if isinstance(b, Poly): w = r.dirichlet(np.ones(len(b.V)), 4000); X = w@b.V
        X = X[inside(b, X, 0) & ~inside(ct, X, 0)]; H.append(X[0]); H += list(X[1:6])
    r = triangle.triangulate(dict(vertices=P, segments=S, segment_markers=(np.arange(len(S))+2)[:, None], holes=np.array(H)), 'pq26a%.8fe' % (.5*(q*hm)**2)); X = r['vertices']; T = r['triangles'].astype(np.int64)
    ce = X[T].mean(1); bad = np.any([inside(b, ce) for b in bodies], 0); 
    T = T[~(bad & ~np.any([isinstance(b, Disc) and True for b in bodies]))] if bad.any() else T
    used = np.unique(T); nw = np.full(len(X), -1); nw[used] = np.arange(len(used)); X = X[used]; T = nw[T]; return X, T
def solve(bodies, **k):
    """force matrix of the unit motions, and the velocities at the integration points"""
    X, T = mesh(bodies, **k); n0 = len(X); e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); nt = len(T)
    M = .5*(X[u[:, 0]]+X[u[:, 1]]); T6 = np.concatenate([T, n0+np.stack([inv[:nt], inv[nt:2*nt], inv[2*nt:]], 1)], 1); bd = u[cnt == 1]; bm = np.where(cnt == 1)[0]; own = np.full(n0+len(u), -1)
    solids = [i for i, b in enumerate(bodies) if not b.outer]; d = np.stack([np.abs(b.dist(M[bm])) for b in bodies]); scale = np.hypot(*(X[bd[:, 0]]-X[bd[:, 1]]).T)
    near = np.full((len(bodies), len(bm)), np.inf)
    for i, b in enumerate(bodies):                         # an edge belongs to the outline that holds both its ends and its middle
        z = np.maximum(np.abs(b.dist(X[bd[:, 0]])), np.abs(b.dist(X[bd[:, 1]]))); sag = scale**2/8/b.a if isinstance(b, Disc) else 0; near[i] = z+np.maximum(d[i]-1.5*sag, 0)
    w = near.argmin(0); assert near.min(0).max() < 1e-8, near.min(0).max()
    for i in range(len(bodies)):
        for j in np.where(w == i)[0]:
            for q in (*bd[j], n0+bm[j]):
                if own[q] < 0 or not bodies[i].outer: own[q] = i
            if isinstance(bodies[i], Disc): v = M[bm[j]]-bodies[i].c; M[bm[j]] = bodies[i].c+v*bodies[i].a/np.hypot(*v)
    X = np.concatenate([X, M]); N = len(X); x = X[T6]; J = np.einsum('qar,tac->tqcr', D2, x); dt = J[..., 0, 0]*J[..., 1, 1]-J[..., 0, 1]*J[..., 1, 0]
    if not dt.min() > 0: raise RuntimeError('mesh folded')
    I = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1), np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2)/dt[..., None, None]; g = np.einsum('qar,tqrc->tqac', D2, I); W = .5*dt*Wq
    K = np.einsum('tq,tqac,tqbd->tabcd', W, g, g, optimize=True); L = K[..., 0, 0]+K[..., 1, 1]
    mat = lambda Q: sp.csr_matrix((Q.ravel(), (np.repeat(T6, 6, 1).ravel(), np.tile(T6, 6).ravel())), (N, N))
    A = sp.bmat([[mat(L+K[..., 0, 0]), mat(K[..., 1, 0])], [mat(K[..., 0, 1]), mat(L+K[..., 1, 1])]]).tocsr()
    B = sp.hstack([sp.csr_matrix((np.einsum('tq,qa,tqb->tab', W, Lq, g[..., c], optimize=True).ravel(), (np.repeat(T, 6, 1).ravel(), np.tile(T6, 3).ravel())), (n0, N)) for c in (0, 1)]).tocsr()
    U = np.zeros((2*N, 3*len(solids)))
    for k_, i in enumerate(solids): m = np.where(own == i)[0]; y = X[m]-bodies[i].c; U[m, 3*k_] = 1; U[m+N, 3*k_+1] = 1; U[m, 3*k_+2] = -y[:, 1]; U[m+N, 3*k_+2] = y[:, 0]
    F = np.where(np.r_[own, own] < 0)[0]; Mp = sp.csr_matrix((np.einsum('tq,qa,qb->tab', W, Lq, Lq).ravel(), (np.repeat(T, 3, 1).ravel(), np.tile(T, 3).ravel())), (n0, n0)); ds = 1/np.sqrt(A.diagonal()[F]); Ds = sp.diags(ds); dp = 1/np.sqrt(Mp.diagonal()); Dp = sp.diags(dp)
    Z0 = sp.bmat([[Ds@A[F][:, F]@Ds, Ds@B[:, F].T@Dp], [Dp@B[:, F]@Ds, None]]).tocsr(); nz = len(F); Z = (Z0-sp.diags(np.r_[np.zeros(nz), np.full(n0, 1e-10)])).tocsr(); Z.sort_indices(); b = np.vstack([-(ds[:, None]*(A[F]@U)), -(dp[:, None]*(B@U))])
    ps = PyPardisoSolver(mtype=11); z = ps.solve(Z, b)
    for _ in range(4): z = z+ps.solve(Z, b-Z0@z)
    ps.free_memory(everything=True); V = U.copy(); V[F] = ds[:, None]*z[:nz]; p = np.zeros((n0, U.shape[1])); p = dp[:, None]*z[nz:]
    R = V.T@(A@V); xq = np.einsum('qa,tac->tqc', N2, x).reshape(-1, 2); vq = np.stack([np.einsum('qa,tar->tqr', N2, V[T6+c*N]).reshape(-1, U.shape[1]) for c in (0, 1)], 1)
    reg = sp.csgraph.connected_components(sp.csr_matrix((np.ones(3*nt), (np.repeat(np.arange(nt), 3), T.ravel())), (nt, n0))@sp.csr_matrix((np.ones(3*nt), (T.ravel(), np.repeat(np.arange(nt), 3))), (n0, nt)), directed=False)[1]
    return R, dict(X=xq, W=W.ravel(), u=vq, reg=np.repeat(reg, len(Wq)), nt=nt, res=np.abs(b-Z0@z).max(0))
