"""spread of the velocity matrix (scaled by its diagonal; and with exact solves on the 3 x 3 nodes x 2 round each lattice corner and cell) and of the rows. spec.py"""
from calm import *
import scipy.linalg as la
def spec(P):
    q = 2*P.nn; K = P.K.toarray(); d = np.diag(K); act = np.flatnonzero(d[:q] > 0); s = 1/np.sqrt(d[act]); A = K[np.ix_(act, act)]*s[:, None]*s; w = la.eigvalsh(A)
    pos = -np.ones(q, int); pos[act] = np.arange(len(act)); ny = 2*P.n[1]+1; nx = 2*P.n[0]+1; M = np.zeros_like(A)
    for i in range(0, nx, 2):
        for j in range(0, ny, 2):                                              # corner patch: the 5 x 5 nodes of the four cells round it, less the rim's outer nodes (3 x 3)
            I = [a for a in range(max(i-1, 0), min(i+2, nx))]; Jj = [b for b in range(max(j-1, 0), min(j+2, ny))]; n = np.array([2*(a*ny+b)+k for a in I for b in Jj for k in (0, 1)]); p = pos[n]; p = p[p >= 0]
            if len(p): M[np.ix_(p, p)] += la.pinvh(A[np.ix_(p, p)], rtol=1e-13)
    C = la.cholesky(M+1e-15*np.eye(len(M)), lower=True); v = la.eigvalsh(C.T@A@C)
    B = P.Bm[:, act].toarray()*s; rn = np.linalg.norm(B, axis=1); B = B[rn > 1e-13]/rn[rn > 1e-13][:, None]; e, U = la.eigh(A); k = e > 1e-12*e[-1]; Z = (B@U[:, k])/np.sqrt(e[k]); g = la.eigvalsh(Z@Z.T)
    # rows scaled by the pressure mass (diagonal): inf-sup numbers
    m = np.diag(Z@Z.T); g = la.eigvalsh((Z@Z.T)/np.sqrt(np.outer(m, m)))
    return len(act), w[0], w[-1], v[0], v[-1], g[:3], g[-1]
if __name__ == '__main__':
    import sys
    for q in sys.argv[2:]:
        kind, sn, gap, h, dx = q.split(':'); r = spec(Pose(scene(sn, float(gap)), np.array([float(dx), 0, 0]), float(h), kind=kind)); print(q, 'n', r[0], 'diag: %.1e %.1f | patches: %.1e %.1f' % r[1:5], '| rows', np.array2string(r[5], precision=2), '%.1f' % r[6], flush=True)
