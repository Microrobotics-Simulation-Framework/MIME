"""Solver, plane: GMRES with a block triangle: stiffness by nested lattices (coarse Q2 times the FINEST factor, exact sums), patches of one cell, one sweep down and one up; rows by their own size.
python slv.py SCENE PLACE_OR_GAP H OFFX OFFY [a]  -> steps to a root energy error of 1e-8, each motion"""
import sys, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl, scenes, vform
ROWS = 1; import os; SHIFT = int(os.environ.get('SHIFT', 0)); STAR = int(os.environ.get('STAR', 0))                                   # 1: patches round lattice corners in place of cells; 2: with every spline that touches
W1 = {0: [(0, 1.)], 1: [(0, .375), (1, .75), (2, -.125)], 2: [(1, 1.)], 3: [(0, -.125), (1, .75), (2, .375)]}
def line(i0, n):
    """fine line of n cells from cell i0 -> coarse line: nodes 2n+1 from nodes 2m+1"""
    I0 = i0//2; m = (i0+n-1)//2-I0+1; I, Jc, V = [], [], []
    for k in range(2*n+1):
        g = 2*i0+k-4*I0; c = min(g//4, m-1); r = g-4*c
        for a, v in (W1[r] if r < 4 else [(2, 1.)]): I.append(k); Jc.append(2*c+a); V.append(v)
    return sp.csr_matrix((V, (I, Jc)), (2*n+1, 2*m+1)), I0, m
def spline(i0, n):
    """fine quadratic splines from coarse ones on a line (found from their values)"""
    I0 = i0//2; m = (i0+n-1)//2-I0+1; B = lambda t: np.stack([(1-t)**2/2, .5+t-t*t, t*t/2], 1); x = (np.arange(4*n)+.37)/4; c = x.astype(int); F = np.zeros((4*n, n+2)); C = np.zeros((4*n, m+2)); b = B(x-c); X = (x+i0)/2-I0; d = np.minimum(X.astype(int), m-1); e = B(X-d)
    for a in range(3): F[np.arange(4*n), c+a] = b[:, a]; C[np.arange(4*n), d+a] = e[:, a]
    P = np.linalg.lstsq(F, C, rcond=None)[0]; P[abs(P) < 1e-12] = 0; return sp.csr_matrix(P)
class Solver:
    def __init__(s, S, coarse=4):
        """S: a solved Space (its scaled matrices A, C)"""
        n = len(S.act); s.A0, s.C = S.A.tocsr(), S.C.tocsr(); s.n = n; s.L = []; i0, nc = np.array(S.i0), np.array(S.n); s.act, s.sc = S.act, S.sc; A = S.K[:S.N, :S.N].tocsr(); g = S.nz; n3 = S.n3 if S.n2 else 0
        while True:
            NY = 2*nc[1]+1; last = nc.min() <= coarse or len(s.L) > 8; d = A.diagonal(); l = dict(A=A)
            if last: q = np.flatnonzero(d > 1e-300); z = 1/np.sqrt(d[q]); M = A[q][:, q].toarray()*z*z[:, None]; l.update(q=q, z=z, F=sl.cho_factor(M+1e-13*np.eye(len(q)))); s.L.append(l); break
            l['pat'] = []
            for i in range(nc[0]+(STAR > 0)):
                for j in range(nc[1]+(STAR > 0)):
                    ax = lambda i, n: (lambda k: k[(k >= 0) & (k <= 2*n)])(2*i-(STAR > 0)-(STAR == 3)+np.arange(3+2*(STAR == 3))); az = lambda i, n: (lambda k: k[(k >= 0) & (k < n+2)])(i+[np.arange(3), np.arange(2), np.arange(-1, 3), np.arange(-1, 3)][STAR]); nd = (ax(i, nc[0])[:, None]*NY+ax(j, nc[1])[None]).ravel(); nd = np.concatenate([nd+q*(2*nc[0]+1)*NY for q in range(S.ne)]); pn = (az(i, nc[0])[:, None]*(nc[1]+2)+az(j, nc[1])[None]).ravel(); e = np.r_[2*nd, 2*nd+1, np.concatenate([2*(2*nc[0]+1)*NY*S.ne+q*(nc[0]+2)*(nc[1]+2)+pn for q in range(n3)]) if n3 else np.zeros(0, int)].astype(int); e = e[d[e] > 1e-300]
                    if len(e): R = A[e]; z = 1/np.sqrt(d[e]); q = R[:, e].toarray()*z*z[:, None]; l['pat'].append((e, z, sl.cho_factor(q+1e-13*np.eye(len(e))), R))
            px, a, mx = line(i0[0], nc[0]); py, b, my = line(i0[1], nc[1]); P = sp.block_diag([sp.kron(sp.kron(px, py), sp.eye(2))]*S.ne+[sp.kron(spline(i0[0], nc[0]), spline(i0[1], nc[1]))]*n3+[sp.eye(g)]).tocsr(); 
            if SHIFT and S.ne > 1:                                                  # coarse S functions less their mean, node by node on the fine lattice: only the part of N x S that plain functions lack
                n1 = 2*(2*nc[0]+1)*NY; dd = A.diagonal(); Q = sp.eye(A.shape[0], format='lil'); k = np.arange(n1); a0 = np.maximum(dd[:n1], 1e-300)
                for q in range(1, S.ne): v = np.asarray(A[k, k+q*n1]).ravel()/a0; v[dd[:n1] <= 1e-300] = 0; Q[k, k+q*n1] = -v
                P = Q.tocsr()@P
            l['P'] = P; s.L.append(l); A = (P.T@A@P).tocsr(); i0, nc = np.array([a, b]), np.array([mx, my])
        # rows: mass matrix of the hats, only over fluid where the lattice acts (R5FS3)
        if ROWS:
            c = np.repeat(S.cells, np.diff(S.cut), 0); k = np.repeat(np.arange(len(S.cells)), np.diff(S.cut)); m = S.glob(S.X)[0][0]; t = (S.X-S.off)/S.h-c; f = np.stack([(1-t[:, 0])*(1-t[:, 1]), (1-t[:, 0])*t[:, 1], t[:, 0]*(1-t[:, 1]), t[:, 0]*t[:, 1]], 1); ij = c-S.i0; id = np.stack([(ij[:, 0]+p)*(S.n[1]+1)+ij[:, 1]+o for p in (0, 1) for o in (0, 1)], 1); w = S.w*(m > 0); sg = S.S[:S.nr-1]; f = np.hstack([f]+[f*u[0][:, None] for u in sg]); id = np.hstack([id+e*S.N1 for e in range(S.nr)]); nq = f.shape[1]; Q = sp.csr_matrix(((f[:, :, None]*f[:, None]*w[:, None, None]).ravel(), (np.repeat(id, nq, 1).ravel(), np.tile(id, nq).ravel())), (S.NR, S.NR))[S.ok][:, S.ok].toarray(); d = np.diag(Q).copy(); z = 1/np.sqrt(np.maximum(d, 1e-300)); s.rs = sl.cho_factor(Q*z*z[:, None]+1e-13*np.eye(len(d))), z*S.rn[S.ok]
        s.store = sum(len(p[0])**2//2 for l in s.L[:-1] for p in l['pat'])
    def cyc(s, r, k=0):
        l = s.L[k]
        if 'F' in l: x = np.zeros(len(r)); x[l['q']] = l['z']*sl.cho_solve(l['F'], l['z']*r[l['q']]); return x
        x = np.zeros(len(r))
        for e, z, F, R in l['pat']: x[e] += z*sl.cho_solve(F, z*(r[e]-R@x), check_finite=False)
        x += l['P']@s.cyc(l['P'].T@(r-l['A']@x), k+1)
        for e, z, F, R in l['pat'][::-1]: x[e] += z*sl.cho_solve(F, z*(r[e]-R@x), check_finite=False)
        return x
    def pre(s, r): n = s.n; p = -r[n:] if not ROWS else -2*s.rs[1]*sl.cho_solve(s.rs[0], s.rs[1]*r[n:]); f = np.zeros(s.L[0]['A'].shape[0]); f[s.act] = (r[:n]-s.C.T@p)/s.sc; return np.r_[s.cyc(f)[s.act]/s.sc, p]
    def gmres(s, b, ref, tol=1e-8, mx=160):
        n = s.n; op = lambda x: np.r_[s.A0@x[:n]+s.C.T@x[n:], s.C@x[:n]]; e0 = np.sqrt(ref@(s.A0@ref)); V = [b/np.linalg.norm(b)]; Z = []; H = np.zeros((mx+1, mx)); h = []
        for k in range(mx):
            z = s.pre(V[k]); Z.append(z); w = op(z)
            for _ in (0, 1):
                for i, v in enumerate(V): c = v@w; H[i, k] += c; w = w-c*v
            H[k+1, k] = np.linalg.norm(w); V.append(w/max(H[k+1, k], 1e-300)); y = np.linalg.lstsq(H[:k+2, :k+1], np.r_[np.linalg.norm(b), np.zeros(k+1)], rcond=None)[0]; d = sum(q*z_ for q, z_ in zip(y, Z))[:n]-ref; h.append(float(np.sqrt(abs(d@(s.A0@d)))/e0))
            if h[-1] < tol: return k+1, h
        return None, h
if __name__ == '__main__':
    import geo; from run import opt
    sn, g, h = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); off = np.array(eval(sys.argv[4])); a = float(sys.argv[5])
    for z in sys.argv[6:]:
        opt(z); t = time.time(); sc = geo.make(sn, g); nb = len(sc['solids']); po = vform.Pose(sc, np.zeros((nb, 3)), h, off, a); po.solve(np.eye(3*nb)); S = po.sp[0]; s = Solver(S); o = []; fx = np.arange(S.N, S.N+3*nb)
        for j in range(3): b = np.r_[-S.sc*(S.K[S.act][:, fx].toarray()[:, j]), -(S.B[S.ok][:, fx].toarray()[:, j])/S.rn[S.ok]]; k, q = s.gmres(b, S.c[S.act, j]/S.sc); o.append(k)
        print(sn, g, 'h %g a %g %s' % (h, a, z), 'steps', o, 'levels', len(s.L), 'unknowns', s.n, 'rows', s.C.shape[0], 'last %.0e' % q[-1], 'patch numbers a cell', round(s.store/len(S.cells)), 'sec', round(time.time()-t), flush=True)
