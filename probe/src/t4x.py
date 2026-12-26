"""the builder's iterative solver on fresh scenes: python t4x.py KEY H OX OY A"""
import sys, time, numpy as np, fresh, vform, slv
key, h, off, a = sys.argv[1], float(sys.argv[2]), np.array([float(sys.argv[3]), float(sys.argv[4])]), float(sys.argv[5]); sc, _ = fresh.get(key); t = time.time(); n = len(sc['paths']); po = vform.Pose(sc, np.zeros((n, 3)), h, off, a); po.solve(np.eye(3*n)); S = po.sp[0]; s = slv.Solver(S); fx = np.arange(S.N, S.N+3*n); o = []
for j in range(3*n): b = np.r_[-S.sc*(S.K[S.act][:, fx].toarray()[:, j]), -(S.B[S.ok][:, fx].toarray()[:, j])/S.rn[S.ok]]; k, q = s.gmres(b, S.c[S.act, j]/S.sc); o.append(k)
print('T4', key, 'h %g lattice %s a %g' % (h, off, a), 'steps', o, 'unknowns', s.n, 'last %.0e' % q[-1], 'numbers a cell', round(s.store/len(S.cells)), 'sec', round(time.time()-t), flush=True)
