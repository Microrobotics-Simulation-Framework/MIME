"""Truth of R7SE2: own fitted triangles, quadratic speed, linear pressure free to jump (speed exactly without divergence). Also gives the points for the sums of form.py."""
import numpy as np, scipy.sparse as sp, triangle
class Solve:                                       # factor once, solve often
    def __init__(s, A):
        try: import pypardiso; s.A = A.tocsr(); s.A.sort_indices(); s.p = pypardiso.PyPardisoSolver(); s.p.factorize(s.A); s.f = lambda b: s.p.solve(s.A, b)
        except ImportError: from scipy.sparse.linalg import splu; s.f = splu(A.tocsc()).solve
    def __call__(s, b): return s.f(np.asfortranarray(b))

def cut(P, m):                                     # closed polygon, edges at most m long
    P = np.asarray(P, float); o = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        k = max(1, int(np.ceil(np.hypot(*(b-a))/m-1e-9))); o += [a+(b-a)*i/k for i in range(k)]
    return np.array(o)
def segdist(x, P):                                 # least distance to a closed polygon
    a = P; e = np.roll(P, -1, 0)-P; L = (e*e).sum(1); d = np.full(len(x), 1e9)
    for i in range(0, len(x), 4000):
        r = x[i:i+4000, None]-a[None]; t = np.clip((r*e).sum(2)/L, 0, 1)[..., None]; d[i:i+4000] = np.sqrt((((r-t*e)**2).sum(2)).min(1))
    return d
def inpoly(x, P):
    q = np.roll(P, -1, 0); c = np.zeros(len(x), bool)
    for (a, b), (e, f) in zip(P, q):
        k = (b > x[:, 1]) != (f > x[:, 1])
        if k.any(): c[k] ^= x[k, 0] < (e-a)*(x[k, 1]-b)/(f-b)+a
    return c
def corners(P):
    a, b = P-np.roll(P, 1, 0), np.roll(P, -1, 0)-P; t = np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1)); return P[abs(t) > .3]

def mesh(polys, room, f=1., layer=None, near=()):
    """near: extra polylines whose mutual distance also counts as a gap (body facing itself): list of point sets"""
    W, Hh = room; box = np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], float); V = [box]; S = [np.array([[0, 1], [1, 2], [2, 3], [3, 0]])]; n = 4; holes = []; reg = []
    for i, P in enumerate(polys):
        V.append(P); m = len(P); S.append(np.stack([np.arange(m), (np.arange(m)+1) % m], 1)+n); n += m
    cr = np.concatenate([corners(p) for p in polys]+[np.zeros((0, 2))]); from scipy.spatial import cKDTree
    kt = cKDTree(cr) if len(cr) else None
    def size(x):
        D = [segdist(x, p) for p in polys]+[np.abs(x[:, 0]), np.abs(W-x[:, 0]), np.abs(x[:, 1]), np.abs(Hh-x[:, 1])]; D += [segdist(x, p) for p in near]
        DB = np.min(D[:len(polys)], 0); D = np.sort(np.array(D), 0); h = np.minimum(.22, .35*(D[0]+D[1])+.0002)
        if near: h = np.minimum(h, .22)
        if kt is not None: h = np.minimum(h, .004+.25*kt.query(x)[0])
        if layer: h = np.minimum(h, .8*layer+.3*DB)
        return h*f
    T = triangle.triangulate(dict(vertices=np.concatenate(V), segments=np.concatenate(S)), 'pqQ')
    for it in range(30):
        c = T['vertices'][T['triangles']]; mid = c.mean(1); a = .5*abs((c[:, 1, 0]-c[:, 0, 0])*(c[:, 2, 1]-c[:, 0, 1])-(c[:, 1, 1]-c[:, 0, 1])*(c[:, 2, 0]-c[:, 0, 0]))
        amax = .433*np.minimum(size(mid), size(c.reshape(-1, 2)).reshape(-1, 3).min(1)*1.6)**2*1.3
        if (a <= amax*1.05).all(): break
        T['triangle_max_area'] = np.where(a <= amax*1.05, a*2, np.maximum(amax, a/9)).reshape(-1, 1); T = triangle.triangulate({k: T[k] for k in ('vertices', 'triangles', 'segments', 'triangle_max_area')}, 'rpqaQ')
    X, t = T['vertices'], T['triangles']; mid = X[t].mean(1); lab = np.full(len(t), -1)
    for i, p in enumerate(polys): lab[inpoly(mid, p)] = i
    return X, t, lab

def rule(n):                                       # Gauss points on the unit triangle
    x, w = np.polynomial.legendre.leggauss(n); x = (x+1)/2; w = w/2; a, b = np.meshgrid(x, x, indexing='ij'); return np.stack([a.ravel(), (b*(1-a)).ravel()], 1), (np.outer(w, w)*(1-a)).ravel()
def points(M, n=3):
    X, t, lab = M; r, w = rule(n); a = X[t[:, 0]]; J = np.stack([X[t[:, 1]]-a, X[t[:, 2]]-a], 2); d = abs(np.linalg.det(J)); return (a[:, None]+np.einsum('tij,qj->tqi', J, r)).reshape(-1, 2), (d[:, None]*w).ravel(), np.repeat(lab, len(w))

PEN, TOL = 1e5, 1e-8
def fem(M, mus, loads, rho=0., rhob=None, uold=None, room=None):
    """loads: (body, function x -> force per area). returns power matrix P and a speed reader"""
    X, t, lab = M; n0 = len(X); X = np.concatenate([X, X[t].mean(1)]); m_ = n0+np.arange(len(t)); t = np.concatenate([np.stack([t[:, 0], t[:, 1], m_], 1), np.stack([t[:, 1], t[:, 2], m_], 1), np.stack([t[:, 2], t[:, 0], m_], 1)]); lab = np.tile(lab, 3)   # every triangle cut in three, pressure free in each: the speed then has exactly no divergence, so P can only be too low
    nt = len(t); e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel(); nv = len(X); G = np.concatenate([t, nv+inv.reshape(3, nt).T], 1); N = nv+len(u); XY = np.concatenate([X, X[u].mean(1)])
    a = X[t[:, 0]]; J = np.stack([X[t[:, 1]]-a, X[t[:, 2]]-a], 2); d = abs(np.linalg.det(J)); Ji = np.linalg.inv(J)
    def sh(r):
        x, y = r.T; l = np.stack([1-x-y, x, y], 1); g = np.array([[-1., -1], [1, 0], [0, 1]]); B = np.concatenate([l*(2*l-1), 4*np.stack([l[:, 0]*l[:, 1], l[:, 1]*l[:, 2], l[:, 2]*l[:, 0]], 1)], 1)
        D = np.concatenate([(4*l-1)[..., None]*g, 4*np.stack([l[:, i, None]*g[j]+l[:, j, None]*g[i] for i, j in ((0, 1), (1, 2), (2, 0))], 1)], 1); return B, D, l
    r, w = rule(4); B, D, l = sh(r); g = np.einsum('qia,tab->tqib', D, Ji); W = d[:, None]*w; mu = np.where(lab < 0, 1., np.array(list(mus)+[1.])[lab]); rh = np.where(lab < 0, rho, np.array(list(rhob or [rho]*len(mus))+[rho])[lab])
    gg = np.einsum('tq,tqia,tqjb->tijab', W, g, g)*mu[:, None, None, None, None]; m = np.einsum('tq,qi,qj->tij', W, B, B)*rh[:, None, None]
    lap = gg[..., 0, 0]+gg[..., 1, 1]+m; K = np.zeros((nt, 12, 12)); K[:, :6, :6] = lap+gg[..., 0, 0]; K[:, 6:12, 6:12] = lap+gg[..., 1, 1]; K[:, :6, 6:12] = gg[..., 1, 0]; K[:, 6:12, :6] = gg[..., 1, 0].transpose(0, 2, 1)   # grad u : grad v + transpose part
    dv = np.concatenate([g[..., 0], g[..., 1]], 2); pen = PEN+10*mu; K = K[:, :12, :12]+np.einsum('tq,tqi,tqj->tij', W*pen[:, None], dv, dv)   # divergence at the points; pressure by repeated push-back (no saddle point)
    I = np.concatenate([G, G+N], 1); n = 2*N; A = sp.csr_matrix((K.ravel(), (np.repeat(I, 12, 1).ravel(), np.tile(I, (1, 12)).ravel())), (n, n))
    xq = a[:, None]+np.einsum('tij,qj->tqi', J, r); F = np.zeros((n, len(loads)+(uold is not None)))
    for j, (i, f) in enumerate(loads):
        k = lab == i; fx = f(xq[k].reshape(-1, 2)).reshape(-1, len(w), 2)
        for c in (0, 1): np.add.at(F[:, j], G[k]+c*N, np.einsum('tq,qi,tq->ti', W[k], B, fx[..., c]))
    if uold is not None:
        fx = uold(xq.reshape(-1, 2)).reshape(nt, -1, 2)
        for c in (0, 1): np.add.at(F[:, -1], G+c*N, np.einsum('tq,qi,tq,t->ti', W, B, fx[..., c], rh))
    lo, hi = X.min(0), X.max(0); bd = np.flatnonzero((XY[:, 0] < lo[0]+1e-9) | (XY[:, 0] > hi[0]-1e-9) | (XY[:, 1] < lo[1]+1e-9) | (XY[:, 1] > hi[1]-1e-9)); free = np.setdiff1d(np.arange(n), np.concatenate([bd, bd+N])); z = np.zeros_like(F); Af = A[free][:, free]; p = 0.; G0 = F.copy(); S = Solve(Af); last = None
    for it in range(25):
        z[free] = S(G0[free]).reshape(len(free), -1); d_ = np.einsum('tqi,til->tql', dv, z[I]); p = p-pen[:, None, None]*d_; q = np.einsum('tq,tqi,tql->til', W, dv, p); G0 = F.copy()
        for c in range(F.shape[1]): G0[:, c] += np.bincount(I.ravel(), q[..., c].ravel(), n)
        now = (F*z).sum(0)
        if last is not None and (abs(now-last) < TOL*abs(now)).all(): break
        last = now
    fem.its = it
    P = F.T@z
    return P, z, (G, N, B, xq, W, lab, sh, a, J)
