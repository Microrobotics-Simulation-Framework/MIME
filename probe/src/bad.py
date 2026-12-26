import sys, numpy as np, vform, slv, geo
from run import opt
opt(sys.argv[1]); sc = geo.make('plate', .1); po = vform.Pose(sc, np.zeros((1, 3)), 1., np.array([.37, .21])); po.solve(np.eye(3)); S = po.sp[0]; s = slv.Solver(S); n = s.n; A = s.A0.toarray()
M = np.array([s.pre(np.r_[e, np.zeros(s.C.shape[0])])[:n] for e in np.eye(n)]).T; M = (M+M.T)/2; L = np.linalg.cholesky(A+1e-13*np.eye(n)); w, V = np.linalg.eigh(L.T@M@L); print('eigs', ['%.1e' % v for v in w[[0, 1, 5, 20, 50, 100, 200, 400]]], 'under .1:', (w < .1).sum(), 'of', n); X = np.linalg.solve(L.T, V)
for k in (0, 1, 5, 20):
    x = np.zeros(S.N); x[S.act] = X[:, k]; o = np.argsort(-abs(x))[:7]; print('mode', k, '%.1e' % w[k], end=': ')
    for i in o:
        if i < S.n1*S.ne: q, r = divmod(i, S.n1); nd, c = divmod(r, 2); a, b = divmod(nd, S.NY); print('S%d c%d (%.2f,%.2f) %.2f;' % (q, c, *(S.off+(np.array([a, b])/2+S.i0)*S.h), x[i]), end=' ')
        else: print('phi %d %.2f;' % (i-S.n1*S.ne, x[i]), end=' ')
    print()
