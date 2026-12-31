"""grow.py SCENE cell dt STEP [det.py's switches]: how much one step can enlarge a small change of the state, measured in energy (before: at the step's start; after: at its end), told speeds held.
Printed twice: with the carrying flow held fixed (algebra says at most 1) and with it following the state."""
import sys, numpy as np, scipy.sparse as sp, scipy.linalg as la, det, time
from det import *
def run(a):
    k = int(a[3]); o = dict(v.split('=') for v in a[4:]); dt = float(a[2]); t0 = time.time()
    def grab(q):
        if q['n'] != k: return
        s, x, xo, y, F, go, M0, M1, B, act, new, c = [q[v] for v in ('s', 'x', 'xo', 'y', 'F', 'go', 'M0', 'M1', 'B', 'act', 'new', 'c')]; P, V, t, g, gw = [q[v] for v in ('P', 'V', 't', 'g', 'gw')]; N = s.N; f = act[3:]; f = f[M0.diagonal()[f] > 0]; mk = lambda d, i: sp.csr_matrix((d.ravel(), i.ravel(), np.arange(0, i.size + 1, i.shape[1])), (i.shape[0], N)); a_, b_ = y[:N], y[N:]; R0 = [0, 0]
        for u, w in zip(g, gw):                    # how the carrying term changes with the carrying flow, at the stage's own solution
            cu, vu = P(t - dt + u * dt), V(t - dt + u * dt); zq = (1 - u) * a_ + u * b_; D = 0
            for i, G, wt in s.rows(cu, vu):
                fx, fy, xx, xy, yy = G[:5]; wt = s.rho * wt[:, None]; e = [(zq[i] * v).sum(1)[:, None] for v in (fx, fy, xx, xy, yy)]; Ux, Uy = mk(fy, i), -mk(fx, i)
                D = D + mk(wt * fy, i).T @ (sp.diags(e[3][:, 0]) @ Ux + sp.diags(e[4][:, 0]) @ Uy) + mk(wt * fx, i).T @ (sp.diags(e[2][:, 0]) @ Ux + sp.diags(e[3][:, 0]) @ Uy)
                D = D - mk(wt * xy, i).T @ (sp.diags(e[1][:, 0]) @ Ux) - mk(wt * yy, i).T @ (sp.diags(e[1][:, 0]) @ Uy) - mk(wt * xx, i).T @ (sp.diags(e[0][:, 0]) @ Ux) - mk(wt * xy, i).T @ (sp.diags(e[0][:, 0]) @ Uy)
            for j, p in enumerate((1 - u, u)): R0[j] = R0[j] + dt * w * p * D * (1 + u) / 2          # carrying flow = x + u (x - xo): 1 + u for a change of x
        fb = sp.vstack([R0[0], R0[1]]).tocsr()[F][:, f]; base = sp.vstack([M0, 0 * M0]).tocsr()[F][:, f]; h = np.array(M0[f][:, f].diagonal())**-.5; m0 = h[:, None] * M0[f][:, f].toarray() * h; L0 = la.cholesky(m0 + 1e-13 * np.eye(len(f)), lower=True); ne = new[3:]; S2 = factor(B[ne][:, ne]); L1 = M1[ne][:, ne]
        for name, C in (('carrying flow held', base), ('carrying flow follows', base - fb)):
            Y = la.solve_triangular(L0, (C.toarray() * h).T, lower=True).T; W = np.zeros((2 * N, len(f)))
            for j in range(0, len(f), 400): W[np.ix_(F, np.arange(j, min(j + 400, len(f))))] = go(Y[:, j:j + 400])
            Bb = W[N:]; e1 = la.eigvalsh(Bb.T @ (M1 @ Bb), subset_by_index=[len(f) - 1, len(f) - 1])[0]; Z = np.zeros((N, len(f))); r = (M1 @ Bb)[ne]
            for j in range(0, len(f), 400): Z[np.ix_(ne, np.arange(j, min(j + 400, len(f))))] = S2(r[:, j:j + 400])
            E = la.eigvalsh(Z.T @ (M1 @ Z), subset_by_index=[len(f) - 3, len(f) - 1])[::-1]; print('##', ' '.join(a), '|', name, '| energy of a small change grows at most x %.3g by the carrying stage, x %s by the whole step' % (e1, ' '.join('%.3g' % v for v in E)), 'sec %.0f' % (time.time() - t0), flush=True)
    det.GRAB = grab; det.main(a[:3] + a[4:] + ['T=%g' % (k * dt), 'say=1'])
run(sys.argv[1:])
