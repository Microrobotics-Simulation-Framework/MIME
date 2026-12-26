"""which half of the solver is slow: python spec.py SCENE GAP H 'opts' ... : span of (lattice cycle x stiffness) and of (row numbers: B K^-1 B' against the mass matrix of the row weights)"""
import sys, numpy as np, scipy.linalg as sl, vform, slv, geo
from run import opt
sn, g, h = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
for z in sys.argv[4:]:
    opt(z); sc = geo.make(sn, g); nb = len(sc['solids']); po = vform.Pose(sc, np.zeros((nb, 3)), h, np.array([.37, .21])); po.solve(np.eye(3*nb)); S = po.sp[0]; s = slv.Solver(S); n = s.n; A = s.A0.toarray(); C = s.C.toarray()
    M = np.array([s.pre(np.r_[e, np.zeros(len(C))])[:n] for e in np.eye(n)]).T; M = (M+M.T)/2; w, U = np.linalg.eigh(A); print(z, 'stiffness least %.1e' % w[0], end=' '); L = np.linalg.cholesky(A+1e-13*np.eye(n)); e = np.linalg.eigvalsh(L.T@M@L); print('cycle x stiffness: %.1e %.1e %.1e .. %.2f' % (*e[:3], e[-1]), end=' ')
    k = w > 1e-10; Z = U[:, k]*np.sqrt(w[k]); e = np.linalg.eigvalsh(Z.T@M@Z); print('| without the %d combinations under 1e-10: %.1e %.1e %.1e .. %.2f, under .1: %d of %d' % ((~k).sum(), *e[:3], e[-1], (e < .1).sum(), len(e)), end=' ')
    Y = sl.solve_triangular(L, C.T, lower=True); T = Y.T@Y; F, zz = s.rs; Q = np.triu(F[0]); Q = Q.T@Q/zz/zz[:, None]; q = np.linalg.eigvalsh((lambda D: Q*D*D[:, None])(1/np.sqrt(np.diag(Q)))); r = sl.eigh(T, Q, eigvals_only=True); print('| rows mass least %.1e ; true against mass: ' % q[0], ' '.join('%.1e' % v for v in r[:6]), '.. %.2f' % r[-1], 'under .02:', int((r < .02).sum()), 'of', len(r), flush=True)
