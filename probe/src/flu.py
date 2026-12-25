"""Fluid on a fixed lattice that ends at the faces of one or two bodies: matrices, condensation to the face nodes' velocity, transport.
The tie on a narrow ring: a share a face node, plus the known field of the face's own mean turn (two fillers a body, no unknown)."""
import numpy as np, scipy.sparse as sp, geo
from pypardiso import PyPardisoSolver
class LU:
    def __init__(s, A, ref=2): s.A = A.tocsr(); s.A.sort_indices(); s.p = PyPardisoSolver(mtype=11); s.p.factorize(s.A); s.ref = ref
    def solve(s, b, B=None):
        "B: the matrix to refine against"
        B = s.A if B is None else B; b = np.asfortranarray(b); x = s.p.solve(s.A, b).reshape(b.shape)
        for _ in range(s.ref): x = x + s.p.solve(s.A, np.asfortranarray(b - B @ x)).reshape(b.shape)
        s.err = float(np.abs(b - B @ x).max() / max(np.abs(b).max(), 1e-300)); return x
    def free(s): s.p.free_memory(everything=True)
class Fluid:
    def __init__(s, mesh, rho, mu, tie=1, keep=None):
        m = s.m = mesh; s.rho, s.mu, s.tie = rho, mu, tie; nx, ny = m.nx, m.ny; Ny = 2 * ny + 1; n = s.n = (2 * nx + 1) * Ny; nf = m.nf; parts = getattr(m, 'parts', [m]); nb = len(parts); ne = nf + 2 * nb; s.N = n + ne + 1; c = m.cell; a, b = np.meshgrid(np.arange(3), np.arange(3), indexing='ij'); a, b = a.ravel(), b.ravel()
        if hasattr(m, 'K'): k = m.K[:, 0]; kk = np.stack([np.where(k < 0, ne, k), np.where(k < 0, ne, (k + 1) % nf)], 1); own = np.zeros(len(c), int)
        else: kk = np.where(m.kk == nf, ne, m.kk); own = m.own
        s.D = np.concatenate([(2 * c[:, :1] + a) * Ny + 2 * c[:, 1:] + b, n + kk, np.stack([n + nf + 2 * own, n + nf + 2 * own + 1], 1)], 1); s.I, s.J = np.repeat(s.D, 13, 1).ravel(), np.tile(s.D, 13).ravel(); z = np.zeros((1, 1, 2))
        M, R, I = geo.local(m.P, m.S, c, m.A, m.h, geo.LQ, geo.WQ, False, z, np.zeros((1, 2, 2)))
        if keep is not None: M, R, I = M * keep[:, None, None, None], R * keep[:, None, None, None], I * keep[:, None]          # only some pieces (for a preconditioner)
        U = [s.mat(M[:, q]) for q in range(4)]; g = np.arange(n); wall = (g // Ny == 0) | (g // Ny == 2 * nx) | (g % Ny == 0) | (g % Ny == Ny - 1); d = U[0].diagonal()[:n]; s.act = np.flatnonzero((d > 0) & ~wall); na = s.na = len(s.act)
        s.Tr = sp.csr_matrix((np.ones(na + ne), (np.r_[s.act, n + np.arange(ne)], np.arange(na + ne))), (s.N, na + ne))          # active functions, face nodes and fillers -> all functions
        s.Mw = (s.Tr.T @ U[0] @ s.Tr).tocsr(); K = [s.Tr.T @ q @ s.Tr for q in U[1:]]; nc = nx * ny; r = (c[:, 0] * ny + c[:, 1]) * 3; ri = np.repeat(r[:, None] + np.arange(3), 13, 1).ravel(); ci = np.tile(s.D, 3).ravel()
        B = [sp.csr_matrix((R[..., q].ravel(), (ri, ci)), (3 * nc, s.N)) @ s.Tr for q in (0, 1)]; vol = np.bincount((r[:, None] + np.arange(3)).ravel(), I[:, 13:].ravel(), 3 * nc); s.int = s.Tr.T @ np.bincount(s.D.ravel(), I[:, :13].ravel(), s.N); s.area = vol[0::3].sum()
        s.V = sp.bmat([[2 * K[0] + K[1], K[2]], [K[2].T, K[0] + 2 * K[1]]]).tocsr(); w = s.w = na + ne
        # face nodes' velocity (node, component) -> face nodes and fillers (columns of the mean velocity gradient of each body's face)
        C = np.zeros((2 * ne, 2 * nf)); C[:2 * nf] = np.eye(2 * nf); o = 0
        for i, p in enumerate(parts):
            Z = p.Z - p.Z.mean(0); k = slice(2 * o, 2 * (o + len(Z))); q0 = 2 * (nf + 2 * i); o += len(Z)
            if tie: q = np.stack([-Z[:, 1], Z[:, 0]], 1).ravel() / (Z ** 2).sum(); C[q0 + 1, k] = q; C[q0 + 2, k] = -q
        s.C_ = C; s.ia = np.r_[np.arange(na), w + np.arange(na)]; s.il = np.stack([na + np.arange(ne), w + na + np.arange(ne)], 1).ravel(); B = sp.hstack(B).tocsr(); s.Ba = B[:, s.ia]; BL = B[:, s.il].toarray() @ s.C_; s.flux = BL[0::3].sum(0); s.BLf = BL - np.outer(vol / s.area, s.flux); s.vol = vol
    def mat(s, M): return sp.csr_matrix((M.ravel(), (s.I, s.J)), (s.N, s.N))
    def setup(s, dt):
        A = (s.rho * sp.block_diag([s.Mw, s.Mw]) + dt * s.mu * s.V).tocsr(); Aa = A[s.ia]; s.Aaa = Aa[:, s.ia]; s.AaL = Aa[:, s.il].toarray() @ s.C_; s.ALL = s.C_.T @ A[s.il][:, s.il].toarray() @ s.C_; d = s.Aaa.diagonal(); s.sc = 1 / np.sqrt(d); S = sp.diags(s.sc); B1 = s.Ba @ S; g = np.sqrt(np.asarray(B1.multiply(B1).sum(1)).ravel()); k = np.flatnonzero(g > 0); k = k[k != 3 * int(np.argmax(s.vol[0::3]))]; s.k = k; s.sr = 1 / g[k]
        B1 = sp.diags(s.sr) @ B1[k]; m = len(k); Q = sp.bmat([[S @ s.Aaa @ S, B1.T], [B1, None]]).tocsr(); s.Q = Q; s.lu = LU(Q + sp.diags(np.r_[np.zeros(len(s.sc)), -1e-13 * np.ones(m)]))
        s.C = np.r_[s.sc[:, None] * s.AaL, s.sr[:, None] * s.BLf[k]]; s.Z = s.lu.solve(s.C, Q); s.err = s.lu.err; F = s.ALL - s.C.T @ s.Z; s.sym = float(np.abs(F - F.T).max() / np.abs(F).max()); s.F = .5 * (F + F.T); return s
    def load(s, bb): bL = s.C_.T @ bb[s.il]; q = np.r_[s.sc * bb[s.ia], np.zeros(len(s.k))]; s.zb = s.lu.solve(q[:, None], s.Q)[:, 0]; return bL - s.C.T @ s.zb
    def back(s, v):
        "all coefficients (functions x 2), from the face nodes' velocity"
        z = s.zb - s.Z @ v; n = len(s.sc); u = np.zeros(2 * s.w); u[s.ia] = s.sc * z[:n]; u[s.il] = s.C_ @ v; return u.reshape(2, s.w).T
    def loc(s, u): return (s.Tr @ u)[s.D]                  # per piece: 13 x 2
    def en(s, u): return .5 * s.rho * float((u * (s.Mw @ u)).sum())
    def transport(s, u, dt, v):
        "skew, with the fluid's velocity less the map's (v: at the collar's corners). Replaceable: any rule u -> u on this region that does not raise en(u)"
        m = s.m; vv = np.einsum('ted,tdi->tei', m.BC, v[m.VI]); M, _, _ = geo.local(m.P, m.S, m.cell, m.A, m.h, geo.LQ, geo.WQ, True, s.loc(u), vv); C = (s.Tr.T @ s.mat(M[:, 0]) @ s.Tr).tocsr(); C = .5 * (C - C.T); sc = 1 / np.sqrt(s.Mw.diagonal()); S = sp.diags(sc); L = LU(S @ (s.Mw + .5 * dt * C) @ S)
        d = sc[:, None] * L.solve(sc[:, None] * (-dt * (C @ u))); L.free(); s.terr = L.err; return u + d
