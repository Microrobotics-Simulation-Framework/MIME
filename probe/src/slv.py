"""Solver, plane: GMRES with a block triangle: stiffness by nested lattices (coarse Q2 times the FINEST factor, exact sums), patches of one cell, one sweep down and one up; rows by their own size.
python slv.py SCENE PLACE_OR_GAP H OFFX OFFY [a]  -> steps to a root energy error of 1e-8, each motion"""
import sys, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl, scenes, vform
ROWS = 1
W1 = {0: [(0, 1.)], 1: [(0, .375), (1, .75), (2, -.125)], 2: [(1, 1.)], 3: [(0, -.125), (1, .75), (2, .375)]}
def line(i0, n):
    """fine line of n cells from cell i0 -> coarse line: nodes 2n+1 from nodes 2m+1"""
    I0 = i0//2; m = (i0+n-1)//2-I0+1; I, Jc, V = [], [], []
    for k in range(2*n+1):
        g = 2*i0+k-4*I0; c = min(g//4, m-1); r = g-4*c
        for a, v in (W1[r] if r < 4 else [(2, 1.)]): I.append(k); Jc.append(2*c+a); V.append(v)
    return sp.csr_matrix((V, (I, Jc)), (2*n+1, 2*m+1)), I0, m
def level(S, y):
    """scaled rows (or their right side) less the rows' sum: what is asked when the pressure has no mean"""
    if not vform.OPT['mean']: return y
    q = S.q.toarray().ravel(); w = S.rn[S.ok]; return sp.csr_matrix(y-sp.csr_matrix(q[:, None])@sp.csr_matrix((w@y)[None]/(w@q))) if sp.issparse(y) else y-q*(w@y)/(w@q)
class Solver:
    def __init__(s, S, coarse=4):
        """S: a solved Space (its scaled matrices A, C)"""
        n = len(S.act); s.A0, s.C = S.A.tocsr(), level(S, S.C.tocsr()); s.n = n; s.L = []; i0, nc = np.array(S.i0), np.array(S.n); s.act, s.sc = S.act, S.sc; A = S.K[:S.N, :S.N].tocsr(); g = S.N-S.nl
        while True:
            NY = 2*nc[1]+1; last = nc.min() <= coarse or len(s.L) > 8; d = A.diagonal(); l = dict(A=A)
            if last: q = np.flatnonzero(d > 1e-300); z = 1/np.sqrt(d[q]); M = A[q][:, q].toarray()*z*z[:, None]; l.update(q=q, z=z, F=sl.cho_factor(M+1e-13*np.eye(len(q)))); s.L.append(l); break
            l['pat'] = []
            for i in range(nc[0]):
                for j in range(nc[1]):
                    nd = ((2*i+np.arange(3))[:, None]*NY+(2*j+np.arange(3))[None]).ravel(); e = np.r_[2*nd, 2*nd+1]; e = e[d[e] > 1e-300]
                    if len(e): R = A[e]; z = 1/np.sqrt(d[e]); q = R[:, e].toarray()*z*z[:, None]; l['pat'].append((e, z, sl.cho_factor(q+1e-13*np.eye(len(e))), R))
            px, a, mx = line(i0[0], nc[0]); py, b, my = line(i0[1], nc[1]); P = sp.block_diag([sp.kron(sp.kron(px, py), sp.eye(2)), sp.eye(g)]).tocsr(); l['P'] = P; s.L.append(l); A = (P.T@A@P).tocsr(); i0, nc = np.array([a, b]), np.array([mx, my])
        # rows: mass matrix of the hats, weighed by the lattice's share m (R5FS3 took m > 0; with the difference term stiffness and rows both go like m)
        if ROWS:
            c = np.repeat(S.cells, np.diff(S.cut), 0); k = np.repeat(np.arange(len(S.cells)), np.diff(S.cut)); S.glob(S.X); m = 1-S.T; t = (S.X-S.off)/S.h-c; f = np.stack([(1-t[:, 0])*(1-t[:, 1]), (1-t[:, 0])*t[:, 1], t[:, 0]*(1-t[:, 1]), t[:, 0]*t[:, 1]], 1); ij = c-S.i0; id = np.stack([(ij[:, 0]+p)*(S.n[1]+1)+ij[:, 1]+o for p in (0, 1) for o in (0, 1)], 1); w = S.w*m; Q = sp.csr_matrix(((f[:, :, None]*f[:, None]*w[:, None, None]).ravel(), (np.repeat(id, 4, 1).ravel(), np.tile(id, 4).ravel())), (S.NR, S.NR))[S.ok][:, S.ok].toarray(); d = np.diag(Q).copy(); z = 1/np.sqrt(np.maximum(d, 1e-300)); s.rs = sl.cho_factor(Q*z*z[:, None]+1e-13*np.eye(len(d))), z*S.rn[S.ok]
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
            H[k+1, k] = np.linalg.norm(w); V.append(w/max(H[k+1, k], 1e-300)); y = np.linalg.lstsq(H[:k+2, :k+1], np.r_[np.linalg.norm(b), np.zeros(k+1)], rcond=None)[0]; d = sum(q*z_ for q, z_ in zip(y, Z))[:n]-ref; h.append(float(np.sqrt(max(d@(s.A0@d), 0))/e0))
            if h[-1] < tol: return k+1, h
        return None, h
if __name__ == '__main__':
    sn, g, h = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); off = np.array([float(sys.argv[4]), float(sys.argv[5])]); a = float(sys.argv[6]) if len(sys.argv) > 6 else 0.; sc, P, _ = (scenes.FILM if sn in scenes.FILM else scenes.MOVE)[sn](g); t = time.time(); po = vform.Pose(sc, P, h, off, a); po.solve(np.eye(3)); S = po.sp[0]; s = Solver(S); o = []; fx = np.arange(S.N, S.N+3)
    for j in range(3): b = np.r_[-S.sc*(S.K[S.act][:, fx].toarray()[:, j]), level(S, -(S.B[S.ok][:, fx].toarray()[:, j])/S.rn[S.ok])]; k, q = s.gmres(b, S.c[S.act, j]/S.sc); o.append(k)
    print(sn, g, 'h %g lattice %s a %g' % (h, off, a), 'steps', o, 'levels', len(s.L), 'unknowns', s.n, 'rows', s.C.shape[0], 'last %.0e' % q[-1], 'patch numbers a cell', round(s.store/len(S.cells)), 'sec', round(time.time()-t), flush=True)
