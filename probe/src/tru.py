"""tru.py: the scorer's own reference. min |D U|^2 - 2 F'U + D0 with B U = G; residuals, energy and rows in 64-bit-mantissa long doubles; corrections from one sparse factor of the augmented system in (D U, U, multiplier), which does not square D.
Certificate: the primal energy against the dual one, and the size of the last corrections in the energy norm."""
import numpy as np, scipy.sparse as sp
X = np.longdouble; nr = lambda v: np.sqrt((v * v).sum(0))
class Truth:
    def __init__(s, D, B, F, G, D0, one):
        s.dD, s.dB = D.tocsr(), B.tocsr(); s.D, s.B = s.dD.astype(X), s.dB.astype(X); s.Dt, s.Bt = s.D.T.tocsr(), s.B.T.tocsr(); s.F, s.G, s.D0 = F.astype(X), G.astype(X), D0.astype(X); s.o = one.astype(X); s.oo = (s.o * s.o).sum()
    def pj(s, p): return p - np.outer(s.o, s.o @ p) / s.oo
    def energy(s, U): V = s.D @ U; c = s.F.T @ U; return s.D0 - c - c.T + V.T @ V
    def rows(s, U): return s.pj(s.B @ U - s.G)
    def factor(s, shift):
        from pypardiso import PyPardisoSolver
        D, B = s.dD, s.dB; s.su = 1 / np.sqrt(np.asarray(D.multiply(D).sum(0)).ravel()); Bs = B @ sp.diags(s.su); s.sr = 1 / np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel()); Bs = sp.diags(s.sr) @ Bs; s.nd, s.n = D.shape
        M = sp.triu(sp.bmat([[-sp.identity(s.nd), D @ sp.diags(s.su), None], [None, shift[0] * sp.identity(s.n), Bs.T], [None, None, -shift[1] * sp.identity(B.shape[0])]]), format='csr'); M.sort_indices(); s.M = M; s.ps = PyPardisoSolver(mtype=-2)
        for k, v in {1: 1, 2: 2, 8: 3, 10: 13, 11: 1, 13: 1, 21: 1}.items(): s.ps.set_iparm(k, v)
        s.ps.factorize(M); s.nnz = int(s.ps.get_iparm(18)); s.pert = int(s.ps.get_iparm(14))
    def own(s, ru, rp): z = s.ps.solve(s.M, np.asfortranarray(np.vstack([np.zeros((s.nd, ru.shape[1])), s.su[:, None] * ru, s.sr[:, None] * rp]))); return s.su[:, None] * z[s.nd:s.nd + s.n], s.sr[:, None] * z[s.nd + s.n:]
    def solve(s, sol, rounds=30, U=None, P=None):
        """refinement with the last corrections kept and combined (residuals of the plain system, long double)"""
        U = np.zeros_like(s.F) if U is None else U; P = np.zeros_like(s.G) if P is None else P; h = []; fn, gn = nr(s.F), nr(s.G); fn = np.where(fn > 0, fn, np.where(gn > 0, gn, 1)); E0 = None; best = None
        for it in range(rounds + 1):
            V = s.D @ U; ru = s.F - s.Dt @ V - s.Bt @ s.pj(P); rp = -s.rows(U); E = s.energy(U); R = s.D0 - s.F.T @ U - s.G.T @ s.pj(P); nE = np.sqrt((E * E).sum()); q = dict(ru=float((nr(ru) / fn).max()), rp=float((nr(rp) / gn).max()), gap=float(np.sqrt(((E - R)**2).sum()) / nE), dE=None if E0 is None else float(np.sqrt(((E - E0)**2).sum()) / nE)); E0 = E; h.append(q); m = max(q['ru'], q['rp'])
            if best is None or m < best[0]: best = (m, U.copy(), P.copy(), E.copy(), it)
            if it == rounds or m < 1e-17 or it - best[4] > 5: break
            du, dp = sol(ru.astype(float), rp.astype(float)); q['step'] = float((nr(s.D @ du.astype(X)) / nr(s.D @ (U + du))).max()); U = U + du; P = s.pj(P + dp)
        s.U, s.P, s.E = best[1:4]; return h, best[4]
    def free(s): s.ps.free_memory(everything=True)
