"""Second answers from the matrix already built: some of the functions are struck out by taking every other spline line away. The coarser splines are exact sums of the finer
ones (knot removal), so the smaller matrix is P'KP and its answer can only be stiffer: the loads' work falls. No points, no new assembly."""
import time, numpy as np, scipy.sparse as sp
from scipy.interpolate import BSpline
def lines(k):
    """every other line away; lines met more than once (faces, ends) stay; counted from the body's face, or from both ends"""
    _, i, c = np.unique(np.round(k, 10), return_index=True, return_counts=True); v = np.asarray(k, float)[i]; fix = np.flatnonzero(c > 1); keep = c > 1
    for a, b in zip(fix[:-1], fix[1:]):
        i = np.arange(a + 1, b); d = np.minimum(i - a, b - i)
        if c[a] >= 4 and c[b] < 4: d = b - i
        if c[b] >= 4 and c[a] < 4: d = i - a
        keep[i] = d % 2 == 0
    return np.repeat(v[keep], c[keep])
def between(kf, kc, deg):
    """finer coefficients of every coarser spline"""
    nf, nc = len(kf) - deg - 1, len(kc) - deg - 1
    if nf == nc: return sp.identity(nf, format='csr')
    g = np.array([kf[i + 1:i + deg + 1].mean() for i in range(nf)]); g = np.clip(g, kf[0], kf[-1]); f = lambda k, n: BSpline.design_matrix(g, k, deg).toarray()
    P = np.linalg.solve(f(kf, nf), f(kc, nc)); assert np.abs(P.sum(1) - 1).max() < 1e-9 and P.min() > -1e-9, (P.min(), kf, kc); P[np.abs(P) < 1e-11] = 0; return sp.csr_matrix(P)
def solve(A, b, shift=1e-10, tol=1e-6, itmax=80):
    """A upper triangle, diagonal first in each row; as the form's own solve. Returns the works C"""
    import pypardiso; N = A.shape[0]; ip, va = A.indptr, A.data.copy(); dg = va[ip[:-1]].copy(); tiny = dg < 1e-22 * dg.max(); d = np.where(tiny, 0, 1 / np.sqrt(np.where(tiny, 1, dg))); va *= np.repeat(d, np.diff(ip)) * d[A.indices]; va[ip[:-1]] = 1. + shift
    M = sp.csr_matrix((va, A.indices, ip), (N, N)); full = lambda v: M @ v + M.T @ v - (1 + 2 * shift) * v; ps = pypardiso.PyPardisoSolver(mtype=2); ps.set_iparm(1, 1); ps.set_iparm(2, 2); ps.set_iparm(24, 0); ps.factorize(M)
    b = d[:, None] * b; x = np.zeros_like(b); r = b.copy(); z = ps.solve(M, r).reshape(b.shape); p = z.copy(); rz = (r * z).sum(0); nb = rz.copy(); it = 0; E = [0 * nb]; on = nb > 1e-20 * nb.max(); nb = np.where(nb > 0, nb, 1)
    while it < itmax and on.any():
        it += 1; q = full(p); al = np.where(on, rz / np.where(on, (p * q).sum(0), 1), 0); x += al * p; r -= al * q; z = ps.solve(M, r).reshape(b.shape); n = (r * z).sum(0); p = z + np.where(on, n / np.where(on, rz, 1), 0) * p; rz = np.where(on, n, rz); E.append((b * x).sum(0)); on &= rz > 1e-22 * nb
        if it >= 6: on &= np.abs(E[-1] - E[-7]) > tol * np.abs(E[-1])
    ps.free_memory(everything=True); return b.T @ x
class Strike:
    """made after m.build and before m.solve (which scales the matrix in place)"""
    def __init__(s, m):
        s.m = m; s.K, s.b, s.rep = [], [], []; t = time.time()
        for a, (kk, sg) in enumerate(m.new):
            i0, i1 = m.sp[a], m.sp[a + 1]; p0, p1 = m.ip[i0], m.ip[i1]; U = sp.csr_matrix((m.val[p0:p1].copy(), (m.idx[p0:p1] - i0).astype(np.int32), (m.ip[i0:i1 + 1] - p0).astype(np.int32)), (i1 - i0,) * 2); s.K.append(U); s.b.append(m.b[i0:i1].copy()); l = np.flatnonzero((kk >= 0) & (np.arange(m.N0) <= m.tw)); o = np.argsort(kk[l]); assert (kk[l][o] == np.arange(i0, i1)).all(); s.rep.append(l[o])
        s.t0 = time.time() - t
    def map(s, level):
        """level(family number, body number, tag, direction) = how often the lines are thinned"""
        m = s.m; L, off, tw, sg, dead, n = [], 0, [], [], [], 0; own = []
        for f, (b, t, ks) in enumerate(m.F):
            kc = []
            for d in range(3):
                k = ks[d]
                for _ in range(level(f, b, t, d)): k = lines(k)
                kc.append(k)
            for c in range(3):
                Q = [between(ks[d][1:-1], kc[d][1:-1], 2) if d == c else between(ks[d], kc[d], 3) for d in range(3)]; q = [v.shape[1] for v in Q]; P = sp.kron(sp.kron(Q[0], Q[1]), Q[2], format='csr'); L.append(P); i = np.arange(np.prod(q)).reshape(q); tw.append(n + (i[:, ::-1] if m.mir else i).ravel()); sg.append(np.full(i.size, 1 if c == 1 else -1)); z = np.zeros(q, bool)
                if t == 'room': z[:] = True; z[tuple(slice(2 - (d == c), q[d] - 2 + (d == c)) for d in range(3))] = False
                assert t[0] != 'w'; dead.append(z.ravel()); n += i.size
        return sp.block_diag(L, format='csc'), np.concatenate(tw), np.concatenate(sg), np.concatenate(dead)
    def works(s, level):
        t = time.time(); P, tw, sg, dead = s.map(level); n = len(tw); i = np.arange(n); own = tw == i; C = 0.; N = 0; tm = 0.
        for p, K, b, rep in zip((1, -1) if s.m.mir else (0,), s.K, s.b, s.rep):
            l = np.flatnonzero(~dead & (i <= tw) & (~own | (sg == p) | (p == 0))); X = P[:, l]
            if p: o = np.where(own[l], 0., p * sg[l]); X = X + P[:, tw[l]] @ sp.diags(o)
            X = sp.csr_matrix(X)[rep]; X = X[:, np.flatnonzero(np.asarray(np.abs(X).sum(0)).ravel() > 1e-12)]; X.data[np.abs(X.data) < 1e-13] = 0; X.eliminate_zeros()
            Y = K @ X; dg = sp.diags(K.diagonal()); G = X.T @ Y; H = sp.triu(G + G.T - X.T @ (dg @ X), format='csr'); g = H.diagonal(); g = np.flatnonzero(g > 1e-20 * g.max()); H = H[g][:, g]; H.sort_indices(); t1 = time.time(); C = C + solve(H, (X.T @ b)[g]); tm += time.time() - t1; N += len(g)
        return (C + C.T) / 2, dict(N=N, sec=round(time.time() - t, 1), solve=round(tm, 1))
own = lambda b: b > 0
KINDS = dict(none=lambda f, b, t, d: 0, own=lambda f, b, t, d: int(b > 0), room=lambda f, b, t, d: int(b == 0), all=lambda f, b, t, d: 1, all2=lambda f, b, t, d: 2, own2=lambda f, b, t, d: 2 * int(b > 0), room2=lambda f, b, t, d: 2 * int(b == 0),
             own_x=lambda f, b, t, d: int(b > 0 and d == 0), own_y=lambda f, b, t, d: int(b > 0 and d == 1), own_z=lambda f, b, t, d: int(b > 0 and d == 2))
def mixed(A, B, cut=1e-7):
    """least and greatest change of the work of any mixture of loads, % , A against B"""
    d = np.sqrt(np.diag(B)); B1 = B / d / d[:, None]; v, U = np.linalg.eigh((B1 + B1.T) / 2); k = v > cut * v.max(); U = U[:, k] / np.sqrt(v[k]); w = np.linalg.eigvalsh(U.T @ (A / d / d[:, None]) @ U); return 100 * (w[[0, -1]] - 1)
