"""numbers touched by the factors of each solve, one symmetric ordering and diagonal pivots for all (a fair count): 24 and 48 cells, five poses"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from cut2d import Rig, REG
def cnt(A, ref):
    lu = spl.splu(A.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); L, U = lu.L, lu.U; l = np.diff(L.tocsc().indptr) - 1; u = np.diff(U.tocsr().indptr)
    b = np.ones(A.shape[0]); x = lu.solve(A @ b); return int(L.nnz + U.nnz), float(2. * (l * u).sum()), float(np.abs(A @ x - A @ b).max())
for n in (24, 48):
    for body, (a, b) in (('disc', (.15, .15)), ('ell', (.2, .12))):
        for ph in ((0., 1.1) if n == 48 else (0., .4, 1.1)):
            s = Rig(n, a, b); dt = 2 * np.pi / 60; p = np.array([.52, .47, ph]); S = s.build(p, p); M = S['M']; u = np.zeros(s.nd); u[-1] = 1; u, _ = s.solve(dict(S, K=0 * S['K']), M @ u, 1.)
            N = s.skew(S, s.val(S, u)); i, sc = S['act'], S['sc']; D = sp.diags(sc); I = REG * sp.eye(len(i)); B = S['B'][:, i] @ D; m = B.shape[0]
            def sad(A, ev=1.): return sp.bmat([[A, B.T * ev], [B * ev, -1e-9 * ev * sp.eye(m)]], format='csc')
            T = cnt(D @ (M + dt / 2 * N)[i][:, i] @ D + I, 0); A = D @ (M / dt + S['K'])[i][:, i] @ D; C = cnt(sad(A, A.diagonal().mean()), 0); P = cnt(sad(D @ M[i][:, i] @ D + I), 0); Q = cnt(sad(D @ (M + dt / 2 * N)[i][:, i] @ D + I), 0)
            print(n, body, ph, 'unknowns', len(i), 'rows', m, '| numbers in factors: transport alone %d, solve %d, mass with rows %d, transport with rows %d' % (T[0], C[0], P[0], Q[0]), '| work ratio to the present step: TP %.2f, one symmetric transport factor %.2f' % ((Q[1] + C[1]) / (T[1] + C[1]), (P[1] / 2 + C[1] / 2) / (T[1] + C[1] / 2)), '| present step %.2e' % (T[1] + C[1]), '| back-substitution, TK5 / present %.2f, TP / present %.2f' % ((4 * P[0] + C[0]) / (T[0] + C[0]), (Q[0] + C[0]) / (T[0] + C[0])), 'residuals %.0e %.0e %.0e %.0e' % (T[2], C[2], P[2], Q[2]), flush=True)
