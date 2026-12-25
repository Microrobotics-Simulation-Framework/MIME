"""Stokes fluid with inertia on a cut-cell lattice around one solid polygon in a box; every no-slip face has a weight and a lift.
The solid's face motion enters as: share x rigid motion (3 columns) and one share for each face node (hats) x 2 components.
geo.py, space.py: copied unchanged from an earlier 2-D rig."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sl
import geo, space as Sp
from geo import jit
FL = np.array([[2., 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 2]])

@jit
def hats(P, ia, ib, nh, X):
    """face integrals of the kernel split by the hat of each face node: value and gradient"""
    A = np.zeros((len(X), nh, 3))
    for i in range(len(X)):
        for j in range(len(P)):
            px, py, qx, qy = P[j, 2], P[j, 3], P[j, 4], P[j, 5]; L = np.hypot(qx - px, qy - py); tx, ty = (qx - px) / L, (qy - py) / L; nx, ny = -ty, tx
            wx, wy = px - X[i, 0], py - X[i, 1]; d = nx * wx + ny * wy; d = 1e-15 if abs(d) < 1e-15 else d
            t1 = tx * wx + ty * wy; t2 = t1 + L; r1, r2 = np.hypot(d, t1), np.hypot(d, t2)
            f0, gx, gy = geo.seg_phi(px, py, qx, qy, X[i, 0], X[i, 1])
            u = (t2 * t2 - t1 * t1) / ((r1 + r2) * r1 * r2); f1 = d * u; dd = u + d * d * (1 / r2 ** 3 - 1 / r1 ** 3); dt = d * (t2 / r2 ** 3 - t1 / r1 ** 3)
            hx, hy = -dd * nx - dt * tx, -dd * ny - dt * ty
            a = .5 * (f1 - t1 * f0) / L; ax = .5 * (hx - t1 * gx + f0 * tx) / L; ay = .5 * (hy - t1 * gy + f0 * ty) / L
            k = ib[j]; A[i, k, 0] += a; A[i, k, 1] += ax; A[i, k, 2] += ay
            k = ia[j]; A[i, k, 0] += .5 * f0 - a; A[i, k, 1] += .5 * gx - ax; A[i, k, 2] += .5 * gy - ay
    return A

def segs(Z, own=0, rev=False):
    Z = np.asarray(Z, float); Z = Z[::-1] if rev else Z; q = np.zeros((len(Z), 8)); q[:, 1] = own; q[:, 2:4] = Z; q[:, 4:6] = np.roll(Z, -1, 0); return q

class Fluid:
    def __init__(s, Z, box, h, c=None, off=(.21, .37), top_open=True, cells=None, qtol=1e-6, ng=8, wallhats=False, keep=False):
        """Z: face nodes (counter-clockwise); box x0 x1 y0 y1; off: lattice shift in cells"""
        o = np.array(off) * h; Z = np.asarray(Z, float) + o; s.c = (np.zeros(2) if c is None else np.asarray(c, float)) + o; s.o, s.h = o, h
        x0, x1, y0, y1 = box; Bx = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float) + o
        if wallhats: Bx = np.concatenate([a + (b - a) * np.arange(m)[:, None] / m for a, b in zip(Bx, np.roll(Bx, -1, 0)) for m in [int(np.ceil(np.hypot(*(b - a)) / h))]])
        P, W = segs(Z), segs(Bx, rev=True); own = np.ones(len(W), int)
        if top_open: own[np.all(abs(np.stack([W[:, 3], W[:, 5]], 1) - y1 - o[1]) < 1e-12, 1)] = -1
        g = s.g = Sp.Geom([(P, 0), (W, -2)], [np.zeros(len(P), int), own], 2); g.bodyof = np.array([0, -9])
        lo, hi = np.floor((np.array([x0, y0]) + o) / h + 1e-9).astype(int), np.ceil((np.array([x1, y1]) + o) / h - 1e-9).astype(int)
        C = [np.stack(np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing='ij'), -1).reshape(-1, 2)] + (cells(C0=None) if cells else [])
        t = s.t = Sp.Tree(C, h); X, w, leaf, mat, F = Sp.quadrature(t, g, qtol, ng); k = leaf >= 0; s.X, s.W = X, w; N = len(X)
        s.op = op = Sp.Ops(t, X, w, leaf, mat, F, np.zeros((N, 2, 0)), np.zeros((N, 2, 2, 0))); s.n = n = t.n; s.F = F
        nf = s.nf = len(Z); i = np.arange(nf); H = hats(P, i, (i + 1) % nf, nf, X); Ph, dPh = F[0], F[1]
        S = H[:, :, 0] / Ph[:, None]; dS = [(H[:, :, k] - S * dPh[:, k - 1:k]) / Ph[:, None] for k in (1, 2)]; del H
        sh, dsh = F[2][:, 0], F[3][:, 0]; r = X - s.c; z = 0 * sh
        s.Lx, s.Ly = [np.concatenate(q, 1) for q in ((np.stack([sh, z, -r[:, 1] * sh], 1), S, 0 * S), (np.stack([z, sh, r[:, 0] * sh], 1), 0 * S, S))]
        s.G = [np.concatenate(q, 1) for q in ((np.stack([dsh[:, 0], z, -r[:, 1] * dsh[:, 0]], 1), dS[0], 0 * S), (np.stack([dsh[:, 1], z, -r[:, 1] * dsh[:, 1] - sh], 1), dS[1], 0 * S),
                                              (np.stack([z, dsh[:, 0], r[:, 0] * dsh[:, 0] + sh], 1), 0 * S, dS[0]), (np.stack([z, dsh[:, 1], r[:, 0] * dsh[:, 1]], 1), 0 * S, dS[1]))]
        p = np.concatenate([np.arange(3), 3 + np.stack([np.arange(nf), nf + np.arange(nf)], 1).ravel()])      # columns: twist, then x, y of each face node
        s.Lx, s.Ly, s.G = s.Lx[:, p], s.Ly[:, p], [q[:, p] for q in s.G]
        s.assemble()
        if not keep: s.Lx = s.Ly = s.G = s.op = s.F = None
    def tv(s, A, f):
        r = np.zeros((s.n, f.shape[1])); Sp._applyT(s.op.gp, s.op.dp, s.op.bp, s.op.D, A, np.ascontiguousarray(f), r); return r
    def assemble(s):
        op, n, N, w = s.op, s.n, len(s.X), s.W[:, None]
        def aa(cm, C): I, J, Z = Sp._stiff(op.gp, op.dp, op.bp, op.D, op.V, op.Gx, op.Gy, cm, C, n); A = sp.csr_matrix((Z, (I, J)), (2 * n, 2 * n)); return A + sp.tril(A, -1).T
        s.Maa, s.Vaa = aa(s.W, np.zeros((N, 4, 4))), aa(0 * s.W, s.W[:, None, None] * FL); G = s.G
        s.MaL = np.r_[s.tv(op.V, w * s.Lx), s.tv(op.V, w * s.Ly)]; s.MLL = s.Lx.T @ (w * s.Lx) + s.Ly.T @ (w * s.Ly); e = w * (G[1] + G[2])
        s.VaL = np.r_[s.tv(op.Gx, 2 * w * G[0]) + s.tv(op.Gy, e), s.tv(op.Gx, e) + s.tv(op.Gy, 2 * w * G[3])]; s.VLL = 2 * G[0].T @ (w * G[0]) + 2 * G[3].T @ (w * G[3]) + (G[1] + G[2]).T @ e
        s.B, s.mp = Sp.Ops.rows(op, np.zeros(N, int)); q, inv, r, nr = op.r; dv = G[0] + G[3]
        s.BL = np.stack([np.asarray(sp.csr_matrix((r[k] * s.W, (inv, np.arange(N))), (nr, N)) @ dv) for k in range(3)], 1).reshape(3 * nr, -1); s.B = s.B[:, :2 * n]; s.area = s.W.sum()
    def solve_setup(s, rho_dt, mu, T=np.float64, ref=2):
        """factor the lattice part (velocity functions and pressure) with the solid's motion given; T: working precision"""
        A = (rho_dt * s.Maa + mu * s.Vaa).tocsr(); d = A.diagonal(); s.i = np.flatnonzero(d > 0); sc = 1 / np.sqrt(d[s.i]); B = s.B[:, s.i]; S = sp.diags(sc)
        B1 = sp.diags(1 / np.sqrt(s.mp)) @ B @ S; g = np.sqrt(np.asarray(B1.multiply(B1).sum(1)).ravel()); s.k = np.flatnonzero(g > 0); sr = 1 / np.sqrt(s.mp[s.k]) / g[s.k]
        B1 = sp.diags(sr) @ B[s.k] @ S; m = len(s.k); s.sc, s.sr = sc, sr; A1 = S @ A[s.i][:, s.i] @ S
        Q = sp.bmat([[A1, B1.T], [B1, None]], format='csc'); s.Q = Q.astype(T); reg = 1e-13 if T is np.float64 else 1e-6
        s.lu = spl.splu((Q + reg * sp.diags(np.r_[np.ones(len(sc)), -np.ones(m)])).astype(T).tocsc(), permc_spec='COLAMD', options=dict(Equil=False)); s.T, s.ref = T, ref
        s.AaL = (rho_dt * s.MaL + mu * s.VaL); s.ALL = rho_dt * s.MLL + mu * s.VLL; return s
    def inner(s, r):
        r = r.astype(s.T); z = s.lu.solve(r); s.hist = []
        for _ in range(s.ref): e = r - s.Q @ z; s.hist.append(float(abs(e).max() / abs(r).max())); z = z + s.lu.solve(e)
        return z
    def dtn(s):
        """the fluid's force on (twist, face nodes) for given motion: F = A_LL - C' Q^-1 C (symmetric)"""
        T = s.T; C = np.r_[s.sc[:, None] * s.AaL[s.i], s.sr[:, None] * s.BL[s.k]].astype(T); s.C = C; Z = s.inner(C); s.Z = Z; F = s.ALL.astype(T) - C.T @ Z; s.sym = float(abs(F - F.T).max() / abs(F).max()); return (F + F.T) / T(2)
