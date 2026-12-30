"""condition number, solver steps and single precision, with the constants as they are or as sum and difference, and with ring blocks solved first"""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from g2 import *
h = float(sys.argv[1]); nt = int(sys.argv[2]); ne = int(sys.argv[3]); P = Prob([Disc(RR, .2, nt, ne) for _ in 'ab'], h)
def cg(A, b, pre, tol=1e-9, m=6000, ty=np.float64):
    x = np.zeros_like(b); r = b.copy(); z = pre(r); p = z.copy(); q = r@z; n0 = np.linalg.norm(b); k = 0
    while np.linalg.norm(r) > tol*n0 and k < m: Ap = A@p; a = ty(q/(p@Ap)); x += a*p; r -= a*Ap; z = pre(r); qn = r@z; p = z+ty(qn/q)*p; q = qn; k += 1
    return x, k
for q in (0., .1):
    K, M = P.mats(pair(q)); T = sp.identity(P.N, format='lil'); T[P.oc, P.oc+1] = 1; T[P.oc+1, P.oc+1] = 1; T[P.oc+1, P.oc] = -1; T = T.tocsr()      # new constants: difference (a, -a) and sum (b, b)
    for a in (0., 2000.):
        A0 = (K+a*M).tocsr(); g = np.arange(P.og, P.N); l = P.live(A0); l[g] = False; l = np.flatnonzero(l); f = solver(A0[l][:, l]); G = np.zeros((P.N, 6)); G[g, np.arange(6)] = 1; G[l] = -f(A0[l][:, g].toarray()); X0 = G.T@(A0@G); f.free()
        for nm in ('plain', 'sumdiff'):
            A = A0 if nm == 'plain' else (T.T@A0@T).tocsr(); B = A[l][:, l]; d = 1/np.sqrt(B.diagonal()); B = (sp.diags(d)@B@sp.diags(d)).tocsr(); R = -(A[l][:, g].toarray().T*d).T; fs = solver(B); n = len(l)
            w = np.sort(1/sl.eigsh(sl.LinearOperator((n, n), lambda v: fs(v.ravel())), k=6, which='LM', return_eigenvectors=False)); top = sl.eigsh(B, k=1, return_eigenvectors=False)[0]; fs.free()
            ring = np.flatnonzero(l >= P.nr); room = np.flatnonzero(l < P.nr); fr = solver(B[ring][:, ring]); I = lambda r: r
            def two(r): z = r.copy(); z[ring] = fr(r[ring].astype(float)); return z
            def err(Y): Z = np.zeros((P.N, 6)); Z[g, np.arange(6)] = 1; Z[l] = (Y.T*d).T; X = Z.T@(A@Z); return X
            o = []
            for pn, pre in (('diag', I), ('rings first', two)):
                Y, k = zip(*[cg(B, R[:, j], pre) for j in range(6)]); r0, r1 = read(X0), read(err(np.array(Y).T)); o.append('%s: steps %s err %s' % (pn, max(k), ' '.join('%s %.0e' % (s, np.linalg.norm(r1[s]-r0[s])/np.linalg.norm(r0[s])) for s in r0)))
            fr.free(); B4 = B.astype(np.float32); R4 = R.astype(np.float32); Y, k = zip(*[cg(B4, R4[:, j], I, 1e-6, 3000, np.float32) for j in range(6)]); r1 = read(err(np.array(Y, float).T)); o.append('single: steps %s err %s' % (max(k), ' '.join('%s %.0e' % (s, np.linalg.norm(r1[s]-r0[s])/np.linalg.norm(r0[s])) for s in r0)))
            Y = np.array(Y, float).T; tot = max(k)       # one correction: residual in double, solve in single
            for it in range(2): D = R-B@Y; E = [cg(B4, (D[:, j]/abs(D[:, j]).max()).astype(np.float32), I, 1e-4, 3000, np.float32) for j in range(6)]; Y = Y+np.array([e[0].astype(float)*abs(D[:, j]).max() for j, e in enumerate(E)]).T; tot += max(e[1] for e in E)
            r1 = read(err(Y)); o.append('single + 2 corrections: steps %s err %s' % (tot, ' '.join('%s %.0e' % (s, np.linalg.norm(r1[s]-r0[s])/np.linalg.norm(r0[s])) for s in r0)))
            print('q', q, 'a', a, nm, 'cond %.1e' % (top/w[0]), 'smallest', ' '.join('%.0e' % v for v in w)); [print('   ', s) for s in o]; sys.stdout.flush()
