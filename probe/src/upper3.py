"""An upper side for the resistance matrix of rigid bodies in a cavity (steady Stokes, no slip): the energy of a field u = curl A that is free of divergence and right on every wall.
A = sum_b B_b (A_b + grad phi_b) + W psi;  A_b: vector potential of the rigid motions; psi, phi_b: C1 quadratic tensor splines on the leaves of the nested cubes."""
import itertools, time, numpy as np, scipy.sparse as sp, numba as nb
import wall3, disc
from geom import Rig
O27 = np.array(list(itertools.product(range(3), repeat=3)))
P1, P2 = wall3.P1, wall3.P2
IJ = np.zeros((3, 3), int)
for m in range(6): IJ[P1[m], P2[m]] = IJ[P2[m], P1[m]] = m
eps = np.zeros((3, 3, 3))
for i in range(3): eps[i, (i + 1) % 3, (i + 2) % 3], eps[i, (i + 2) % 3, (i + 1) % 3] = 1, -1
SE = np.zeros((6, 3, 3))                                        # strain rows from d_l u_i; their squares add up to 2 |D|^2
for d in range(3): SE[d, d, d] = np.sqrt(2); j = (d + 1) % 3; SE[3 + d, d, j] = SE[3 + d, j, d] = 1
TA = np.zeros((6, 3, 6))                                        # strain rows from the second derivatives of the component k of A
for l, i, j, k in itertools.product(range(3), repeat=4): TA[:, k, IJ[l, j]] += SE[:, l, i] * eps[i, j, k]


def mul(a, b):
    o = np.empty(np.broadcast_shapes(a.shape, b.shape)); o[..., 0] = a[..., 0] * b[..., 0]
    for i in range(3): o[..., 1 + i] = a[..., 1 + i] * b[..., 0] + a[..., 0] * b[..., 1 + i]
    for m in range(6): i, j = P1[m], P2[m]; o[..., 4 + m] = a[..., 4 + m] * b[..., 0] + a[..., 0] * b[..., 4 + m] + a[..., 1 + i] * b[..., 1 + j] + a[..., 1 + j] * b[..., 1 + i]
    return o


class Points:
    """leaves and integration points of a rig"""
    def __init__(s, bodies, cavity, mid, h, L, m, orders):
        d = disc.Disc.__new__(disc.Disc); d.rig = Rig(bodies, cavity, mid, h, L, m, orders=orders); d.find_leaves(); s.rig, s.lv = d.rig, d.leaves; s.n = sum(len(l.q[1]) for l in s.lv)


class Splines:
    """a function of level k is kept if a leaf of level k is in its support and no part of its support lies in a coarser leaf"""
    def __init__(s, rig, keys):
        s.rig = rig; own = set(keys); s.fn = {}
        def dead(k, c): return any((j, tuple(i >> (k - j) for i in c)) in own for j in range(k))
        memo = {}
        for k, I in keys:
            for o in O27:
                q = (k, tuple(int(i - a) for i, a in zip(I, o)))
                if q in memo: continue
                memo[q] = ok = not any(dead(k, tuple(int(i + a) for i, a in zip(q[1], z))) for z in O27)
                if ok: s.fn[q] = len(s.fn)
        s.n = len(s.fn)

    def at(s, k, I, X):
        """numbers and jets (n, m, 10) of the functions alive on the leaf (k, I)"""
        D, J = [], []
        for j in range(k, -1, -1):
            c = np.array([i >> (k - j) for i in I]); f = [s.fn.get((j, tuple(int(v) for v in c - o)), -1) for o in O27]; a = np.flatnonzero(np.array(f) >= 0)
            if not len(a): continue
            H = s.rig.hk(j); t = (X - s.rig.org) / H - c; V = np.stack([.5 * (1 - t)**2, .5 + t - t * t, .5 * t * t], -1); V1 = np.stack([t - 1, 1 - 2 * t, t], -1) / H; V2 = np.broadcast_to(np.array([1., -2, 1]) / H**2, V.shape)
            q = 2 - O27[a]; f3 = [[Z[:, d][:, q[:, d]] for d in range(3)] for Z in (V, V1, V2)]; e = lambda x, y, z: f3[x][0] * f3[y][1] * f3[z][2]
            J.append(np.stack([e(0, 0, 0), e(1, 0, 0), e(0, 1, 0), e(0, 0, 1), e(2, 0, 0), e(0, 2, 0), e(0, 0, 2), e(1, 1, 0), e(0, 1, 1), e(1, 0, 1)], -1)); D.append(np.array(f)[a])
        return (np.concatenate(D), np.concatenate(J, 1)) if D else (np.zeros(0, int), np.zeros((len(X), 0, 10)))


def strain(J): return np.einsum('ekm,...m->...ek', TA, J[..., 4:])


class Field:
    def __init__(s, pts, fine=None, shrink=0.):
        """fine: a second set of points whose leaves are counted too when functions are chosen"""
        r = s.rig = pts.rig; s.nb = r.nb; s.nt = 6 * r.nb; s.nf = 3 + r.nb; s.S = wall3.table(r, shrink); keys = {(l.k, l.I) for l in pts.lv}
        if fine: keys |= {(l.k, l.I) for l in fine.lv}
        s.sp = Splines(r, sorted(keys))

    def rows(s, lf, X, W, solve=True):
        """spline numbers, strain rows (6 n, m nf) of the unknowns and (6 n, nt) of the lifts"""
        w = np.sqrt(W); wj, bj = wall3.jets(X, s.S, s.nb); D, J = s.sp.at(lf.k, lf.I, X); n, m = len(X), len(D); R = np.empty((n, 6, m, s.nf)); R[..., :3] = np.moveaxis(strain(mul(wj[:, None], J)), 1, 2)
        F = np.zeros((n, 6, s.nt))
        for b in range(s.nb):
            B = bj[:, b]; HB = B[:, 4:][:, IJ]; gB = B[:, 1:4]
            # d_l u_i = eps_ijk (B_lj phi_k + B_j phi_lk)
            C1 = np.einsum('eli,ijk,nlj->nek', SE, eps, HB, optimize=True); C2 = np.einsum('eli,ijk,nj->nelk', SE, eps, gB, optimize=True); C3 = np.zeros((n, 6, 6))
            for l in range(3):
                for k in range(3): C3[:, :, IJ[l, k]] += C2[:, :, l, k]
            R[..., 3 + b] = np.matmul(np.concatenate([C1, C3], 2), np.moveaxis(J[..., 1:], 1, 2))
            body = s.rig.bodies[b]; r = X - body.centre; L = body.length; o = np.zeros((n, 10))
            for t in range(3):
                for k in range(3):
                    if k == t: continue
                    m_ = 3 - k - t; a = np.zeros((n, 10)); a[:, 0] = .5 * eps[k, t, m_] * r[:, m_]; a[:, 1 + m_] = .5 * eps[k, t, m_]; F[:, :, 6 * b + t] += mul(B, a)[:, 4:] @ TA[:, k].T
                a = np.zeros((n, 10)); a[:, 0] = -.5 * (r * r).sum(1) / L; a[:, 1:4] = -r / L; a[:, 4:7] = -1 / L; F[:, :, 6 * b + 3 + t] = mul(B, a)[:, 4:] @ TA[:, t].T
        return D, (R * w[:, None, None, None]).reshape(6 * n, m * s.nf), (F * w[:, None, None]).reshape(6 * n, s.nt)

    def solve(s, pts, reg=1e-13, cut=4000):
        nf, n = s.nf, s.sp.n; E = []; B = np.zeros((n * nf, s.nt)); G = np.zeros((s.nt, s.nt))
        for lf in pts.lv:
            X, W = lf.q; K = 0
            for a in range(0, len(W), cut):
                D, R, F = s.rows(lf, X[a:a + cut], W[a:a + cut]); K = K + R.T @ R; g = (D[:, None] * nf + np.arange(nf)).ravel(); B[g] += R.T @ F; G += F.T @ F
            E.append((D, K))
        A = assemble(n, nf, E); E.clear(); s.Z, s.info = psolve(A, -B, reg); s.info.update(splines=n); return s

    def value(s, pts, cut=20000):
        M = np.zeros((s.nt, s.nt)); s.by = np.zeros((s.rig.L + 1, s.nt))
        for lf in pts.lv:
            X, W = lf.q
            for a in range(0, len(W), cut):
                D, R, F = s.rows(lf, X[a:a + cut], W[a:a + cut]); e = F + R @ s.Z[(D[:, None] * s.nf + np.arange(s.nf)).ravel()]; M += e.T @ e; s.by[lf.k] += (e * e).sum(0)
        return .5 * (M + M.T)


@nb.njit(cache=True)
def _add(ptr, ind, pos, D, K, nf, out):
    m = len(D)
    for a in range(m):
        for b in range(m):
            i, j = D[a], D[b]
            if j < i: continue
            lo, hi = ptr[i], ptr[i + 1]
            while lo < hi:
                c = (lo + hi) // 2
                if ind[c] < j: lo = c + 1
                else: hi = c
            for p in range(nf):
                for q in range(nf): out[lo, p, q] += K[a * nf + p, b * nf + q]


def assemble(n, nf, E):
    I = np.concatenate([np.repeat(D, len(D)) for D, _ in E]); J = np.concatenate([np.tile(D, len(D)) for D, _ in E]); k = J >= I; P = sp.csr_matrix((np.ones(k.sum()), (I[k], J[k])), (n, n)); P.sum_duplicates(); P.sort_indices(); V = np.zeros((P.nnz, nf, nf))
    for D, K in E: _add(P.indptr, P.indices, None, D.astype(np.int64), np.ascontiguousarray(K), nf, V)
    A = sp.bsr_matrix((V, P.indices, P.indptr), (n * nf, n * nf)).tocsr(); return sp.triu(A).tocsr()


def psolve(A, B, reg):
    """A (upper half) x = B, semi-definite: unit diagonal, a tiny shift, corrections; any x gives a true field"""
    from pypardiso import PyPardisoSolver
    d = A.diagonal(); s = 1 / np.sqrt(np.where(d > 0, d, 1)); S = sp.diags(s); U = (S @ A @ S).tocsr(); n = len(d); b = s[:, None] * B; full = lambda x: U @ x + U.T @ x - U.diagonal()[:, None] * x
    for t in range(6):
        M = (U + sp.diags(reg + (d <= 0.))).tocsr(); M.sort_indices(); P = PyPardisoSolver(mtype=2); P._check_A = lambda A: None
        for i, v in ((1, 1), (2, 2), (8, 0), (18, -1)): P.set_iparm(i, v)
        try: P.factorize(M); break
        except Exception: reg *= 10
    else: raise RuntimeError('no factor')
    x = np.zeros(b.shape); r = b
    for _ in range(6): x = x + P.solve(M, np.asfortranarray(r)).reshape(b.shape); r = b - full(x)
    nz = int(P.get_iparm(18)); P.free_memory(everything=True); return s[:, None] * x, dict(unknowns=n, matrix=int(M.nnz), factor=nz, reg=reg, left=float(abs(r).max() / abs(b).max()))
