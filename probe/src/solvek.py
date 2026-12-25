"""BUILD25 solves.  minimise 1/2 a A a - f a  subject to  B a - C p = b, some entries of a given.  Rows are scaled by the root of their mass; C is block diagonal (3 x 3 a piece), so its inverse with 1/r is exact.
direct: symmetric indefinite factorisation, refined on the unregularised system.  spd: Cholesky of A + r B'(I + r C)^-1 B, conjugate gradients on the proximal map until its own stop; same solution at convergence."""
import numpy as np, scipy.sparse as sp, warnings
from scipy.sparse.linalg import gmres, LinearOperator
warnings.filterwarnings('ignore')
from pypardiso import PyPardisoSolver
from front import Front
def tri(A): A = sp.csr_matrix(sp.triu(A, format='csr')); A.sort_indices(); A.indices = A.indices.astype(np.int32); A.indptr = A.indptr.astype(np.int32); return A
def rowdiag(E, n):
    d = np.zeros(n)
    for k, R in E: np.add.at(d, k, (R * R).sum(0))
    return d
class Fac:
    def __init__(s, A, mtype):
        P = s.P = PyPardisoSolver(mtype=mtype); P.set_iparm(1, 1); P.set_iparm(2, 2); P.set_iparm(8, 0)
        if mtype == -2: P.set_iparm(10, 13); P.set_iparm(11, 1); P.set_iparm(13, 1); P.set_iparm(21, 1); P.set_iparm(24, 0)
        s.A = tri(A); P.factorize(s.A)
    def __call__(s, b): return s.P.solve(s.A, np.asfortranarray(b))
    def free(s): s.P.free_memory(everything=True)
class System:
    def __init__(s, A, B, m, C=None, free=None, eps=1e-10, delta=1e-12, rows=None):
        n = B.shape[1]; d = A.diagonal() if A is not None else rowdiag(rows[0], n); ok = d > 0; ok = ok if free is None else ok & free; s.n, s.A, s.B, s.m = n, A, B, m; s.i = np.flatnonzero(ok); s.sc = 1 / np.sqrt(d[s.i]); s.sr = np.where(m > 0, 1 / np.sqrt(np.where(m > 0, m, 1)), 0); S = sp.diags(s.sc); s.eps, s.delta = eps, delta
        s.K = (S @ A[s.i][:, s.i] @ S).tocsr() if A is not None else None; s.G = (sp.diags(s.sr) @ B[:, s.i] @ S).tocsr(); g = np.sqrt(np.asarray(s.G.multiply(s.G).sum(1)).ravel()); s.k = np.flatnonzero(g > 0); s.g = g[s.k]; s.G = s.G[s.k]; s.C = (sp.diags(s.sr) @ C @ sp.diags(s.sr)).tocsr()[s.k][:, s.k] if C is not None and C.nnz else sp.csr_matrix((len(s.k),) * 2); s.C0 = C; s.fac = s.H = None
    def rhs(s, f, b, a0): a0 = np.zeros(f.shape) if a0 is None else a0.copy(); a0[s.i] = 0; return a0, s.sc[:, None] * (f - s.A @ a0)[s.i], (s.sr[:, None] * (b - s.B @ a0))[s.k]
    def back(s, a0, x, y): a = a0; a[s.i] += s.sc[:, None] * x; p = np.zeros((s.B.shape[0], x.shape[1])); p[s.k] = y; return a, s.sr[:, None] * p
    def direct(s, f, b, a0=None, ref=4):
        """-> a, p (multiplier: A a + B'p = f on the free unknowns)"""
        one = f.ndim == 1; f, b = [z.reshape(len(z), -1) for z in (f, b)]; a0 = a0 if a0 is None else a0.reshape(len(a0), -1); a0, r, c = s.rhs(f, b, a0); n, m = len(s.i), len(s.k); Dg = sp.diags(1 / s.g); G = Dg @ s.G; C = Dg @ s.C @ Dg; c = c / s.g[:, None]
        M = sp.bmat([[s.K, G.T], [G, -C]], format='csr')
        if s.fac is None: s.fac = Fac(M + sp.diags(np.r_[np.full(n, s.eps), np.full(m, -s.delta)]), -2)
        R = np.r_[r, c]; z = s.fac(R); s.hist = []
        e = R - M @ z; s.res = float(np.abs(e).max() / max(np.abs(R).max(), 1e-300)); s.hist = [s.res]
        for _ in range(ref):
            z2 = z + s.fac(e); e2 = R - M @ z2; q = float(np.abs(e2).max() / max(np.abs(R).max(), 1e-300)); s.hist.append(q)
            if not q < s.res: break
            z, e, s.res = z2, e2, q
        if ref > 4 and s.res > 1e-11:                                   # directions the shifted factor treats badly: Krylov on top of it
            for j in range(R.shape[1]):
                N_ = len(R); y, _ = gmres(LinearOperator((N_, N_), matvec=lambda v: s.fac((M @ v)[:, None])[:, 0]), s.fac(e[:, j:j + 1])[:, 0], rtol=1e-9, restart=40, maxiter=2); z2 = z.copy(); z2[:, j] += y; e2 = R - M @ z2; q = float(np.abs(e2).max() / max(np.abs(R).max(), 1e-300))
                if q < s.res: z, e, s.res = z2, e2, q
        a, p = s.back(a0, z[:n], z[n:] / s.g[:, None]); return (a[:, 0], p[:, 0]) if one else (a, p)
    def spd(s, b, a0=None, f=None, r=1e4, stop=1e-10, nmax=200, p0=None, rows=None):
        """SPD route.  rows: (elements, centres[, data]): the row blocks whose square sum is A, and per element the row-wise right side (minimise 1/2 |rows a - data|^2 - f a).  H = R'R (a Cholesky factor, from the rows): it exists only if H is positive definite;
        s.least: its smallest scaled pivot.  Conjugate gradients on the proximal map p -> T (B a + p / r - b), one solve with H a pass"""
        one = b.ndim == 1; b = b.reshape(len(b), -1); nr = b.shape[1]; a0 = np.zeros((s.n, nr)) if a0 is None else a0.reshape(len(a0), -1).copy(); a0[s.i] = 0; c = (s.sr[:, None] * (b - s.B @ a0)); E, x = rows[:2]; data = rows[2] if len(rows) > 2 else None; m3 = len(s.m) // 3
        if s.H is None or s.r != r:
            s.r = r; C = sp.csr_matrix((s.B.shape[0],) * 2) if s.C0 is None else sp.diags(s.sr) @ s.C0 @ sp.diags(s.sr); C = C.tocoo(); T = np.zeros((m3, 3, 3)); T[C.row // 3, C.row % 3, C.col % 3] += C.data; T[:, range(3), range(3)] += 1 / r; ev, V = np.linalg.eigh(np.linalg.inv(.5 * (T + T.transpose(0, 2, 1)))); s.L = np.sqrt(np.maximum(ev, 0))[:, :, None] * V.transpose(0, 2, 1)
            G = (sp.diags(s.sr) @ s.B).tocsr(); E2 = []
            for g in range(m3): z = G[3 * g:3 * g + 3].tocoo(); u, inv = np.unique(z.col, return_inverse=True); D = np.zeros((3, len(u))); D[z.row, inv] = z.data; E2.append((u, s.L[g] @ D))
            s.nE = len(E); s.dat = data; bc = np.ones(s.n, bool); bc[s.i] = False; s.Eg = []                                                  # of each element keep only the columns of given unknowns
            for d, R in E: q = bc[d]; q[q] = np.abs(R[:, q]).sum(0) > 0; s.Eg.append((d[q], R[:, q].copy()))
            s.H = Front(E + E2, np.concatenate([x, s.xr]), s.i, s.sc); s.least = s.H.mind; E.clear()
        H = s.H; nD = int(H.st[s.nE]); L = s.L; Lm = lambda q: np.einsum('gij,gjk->gik', L, q.reshape(m3, 3, -1)).reshape(-1, q.shape[1]); Lt = lambda q: np.einsum('gji,gjk->gik', L, q.reshape(m3, 3, -1)).reshape(-1, q.shape[1])
        top = np.concatenate([(0. if data is None else data[j]) - R @ a0[d] + np.zeros((int(H.nrow[j]), nr)) for j, (d, R) in enumerate(s.Eg)]); z0 = None if f is None else H.lower(s.sc[:, None] * f.reshape(len(f), -1)[s.i])
        def Q(p, on): z, e = H.residual(np.concatenate([top * on, Lm(c * on - p / r)]), z0 if on else None); return -Lt(e[nD:]), z, e
        p = np.zeros_like(c) if p0 is None else p0.reshape(len(p0), -1) / np.where(s.sr > 0, s.sr, 1)[:, None]; e = Q(p, 1)[0] - p; d = e.copy(); ee = (e * e).sum(0); s.iters = 1; s.ok = False; s.hist = []
        while s.iters < nmax:
            s.hist.append(float((np.sqrt(ee) / np.maximum(np.sqrt((p * p).sum(0)), 1e-300)).max()))
            if (np.sqrt(ee) <= stop * np.sqrt((p * p).sum(0)) + 1e-300).all(): s.ok = True; break
            q = d - Q(d, 0)[0]; dq = (d * q).sum(0); al = np.where(dq > 0, ee / np.where(dq > 0, dq, 1), 0); p = p + al * d; e = e - al * q; e2 = (e * e).sum(0); d = e + np.where(ee > 0, e2 / np.where(ee > 0, ee, 1), 0) * d; ee = e2; s.iters += 1
        p, z, e = Q(p, 1); a = a0; a[s.i] = s.sc[:, None] * H.upper(z); p = s.sr[:, None] * p; s.e = e[:nD]                              # s.e: data - rows a, the (negative) stresses row by row
        s.react = -(s.B.T @ p)                                                    # f - A a - B'p, from the rows: the reaction on given unknowns
        for j, (d, R) in enumerate(s.Eg): s.react[d] += R.T @ s.e[H.st[j]:H.st[j + 1]]
        if f is not None: s.react += f.reshape(len(f), -1)
        return (a[:, 0], p[:, 0]) if one else (a, p)
    def free(s):
        for z in ('fac',):
            if getattr(s, z, None) is not None: getattr(s, z).free(); setattr(s, z, None)
        s.H = None
