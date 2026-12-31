"""E7: told cube (half width .5) in a room; potentials of split cubics round the cube, faded into a lattice of cubic splines that does NOT line up. u = curl(W A_patch + (1-W) A_lattice).
Truth: a push inside the cube, so the force on the cube is known exactly. python fd.py m [rule] [kind] [jit] [eig]"""
import numpy as np, sys, time, json, itertools
import scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as la
from wfj import *; from fl import Push, solve, PyPardisoSolver
A0, B0, ROOM = .6, 1., 2.
def step(x, kind):
    s = np.sign(x); t = np.clip((np.abs(x) - A0)/(B0 - A0), 0, 1); w = 1/(B0 - A0); i = ((t > 0) & (t < 1))*1.
    if kind == 1: return 1 - t, -i*w*s, 0*t                                               # planted: kinked ends
    if kind == 3: return 1 - t*t*(3 - 2*t), -6*t*(1 - t)*w*s, -(6 - 12*t)*i*w*w
    return 1 - t**3*(10 - 15*t + 6*t*t), -30*t*t*(1 - t)**2*w*s, -60*t*(1 - t)*(1 - 2*t)*w*w
def weight(x, kind):
    v = [step(x[:, i], kind) for i in range(3)]; g = np.zeros((len(x), 3)); h = np.zeros((len(x), 3, 3))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3; g[:, i] = v[i][1]*v[j][0]*v[k][0]; h[:, i, i] = v[i][2]*v[j][0]*v[k][0]; h[:, i, j] = h[:, j, i] = v[i][1]*v[j][1]*v[k][0]
    return v[0][0]*v[1][0]*v[2][0], g, h
def times(W, f, g, h):
    w, gw, hw = W; gg = gw[:, None, :, None]*g[:, :, None, :]
    return w[:, None]*f, w[:, None, None]*g + gw[:, None]*f[..., None], w[:, None, None, None]*h + gg + gg.swapaxes(-1, -2) + hw[:, None]*f[..., None, None]
class Lat:
    def __init__(s, h, lo, n): s.h, s.lo, s.n = h, lo, n; s.N = n + 3; s.nd = s.N**3           # function i lives on cells i-3..i
    def one(s, x, i0, i1):
        """functions i0..i1-1 at x: value, slope, bend"""
        t = (x - s.lo)/s.h; c = np.clip(np.floor(t + 1e-12).astype(int), 0, s.n - 1); r = (t - c)[:, None]; o = np.zeros((3, len(x), i1 - i0))
        B = [((1 - r)**3/6, (3*r**3 - 6*r*r + 4)/6, (-3*r**3 + 3*r*r + 3*r + 1)/6, r**3/6), (-(1 - r)**2/2, (3*r*r - 4*r)/2, (-3*r*r + 2*r + 1)/2, r*r/2), (1 - r, 3*r - 2, 1 - 3*r, r)]
        for k in range(4):
            for d in range(3): o[d, np.arange(len(x)), c + k - i0] = B[d][k][:, 0]/s.h**d
        return o
    def tab(s, x):
        t = np.clip(np.floor((x - s.lo)/s.h + 1e-12).astype(int), 0, s.n - 1); a, b = t.min(0), t.max(0) + 4; o = [s.one(x[:, i], a[i], b[i]) for i in range(3)]
        p = lambda i, j, k: np.einsum('pi,pj,pk->pijk', o[0][i], o[1][j], o[2][k]).reshape(len(x), -1)
        I = np.stack(np.meshgrid(*[np.arange(a[i], b[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3); g = np.stack([p(1, 0, 0), p(0, 1, 0), p(0, 0, 1)], -1); h = np.zeros(g.shape + (3,))
        for i in range(3):
            for j in range(3): e = [0, 0, 0]; e[i] += 1; e[j] += 1; h[..., i, j] = p(*e)
        return (I[:, 0]*s.N + I[:, 1])*s.N + I[:, 2], p(0, 0, 0), g, h
    def quasi(s, A):
        """spline numbers of A by the local rule that keeps cubics; the place of function i is lo + (i-1)h"""
        g = s.lo + (np.arange(-1, s.N + 1) - 1)*s.h; F = A(np.stack(np.meshgrid(g, g, g, indexing='ij'), -1))
        for ax in range(3):
            F = np.moveaxis(F, ax, 0); F = (8*F[1:-1] - F[:-2] - F[2:])/6; F = np.moveaxis(F, 0, ax)
        return F.reshape(-1, 3)
def crule(n):
    from numpy.polynomial.legendre import leggauss
    if n == 2: a = .1381966011250105; return np.full((4, 4), a) + np.eye(4)*(1 - 4*a), np.full(4, .25)
    t, w = leggauss(n); t = (t + 1)/2; w = w/2; a, b, c = np.meshgrid(t, t, t, indexing='ij'); W = np.einsum('i,j,k->ijk', w, w, w)*(1 - a)**2*(1 - b)*6
    y, z = (1 - a)*b, (1 - a)*(1 - b)*c; return np.stack([1 - a - y - z, a, y, z], -1).reshape(-1, 4), W.ravel()
VO = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
def strain(h):
    """second slopes (p,k,3,3) of functions -> weighted strain (p,6,3k) of curl(function e_c)"""
    g = np.einsum('ijc,pkjl->pkcil', EPS, h); o = np.stack([(g[..., i, j] + g[..., j, i])/2*(1 if i == j else 2**.5) for i, j in VO], 1); return o.reshape(len(h), 6, -1)
class Sys:
    def __init__(s, m, nq=3, kind=5, jit=.2, seed=4, shift=(.37, .37, .37)):
        rng = np.random.default_rng(seed); h = 1/m; s.kind, s.nq, s.h = kind, nq, h; n = 2*m
        V, T = kuhn(n, -1, 1, keep=lambda c: np.abs(c).max() > .5, jit=jit, rng=rng); s.M = M = Mesh(V, T); assert abs(shift[0] - shift[1]) + abs(shift[0] - shift[2]) == 0
        s.L = L = Lat(h, -ROOM + shift[0]*h, 4*m); s.np = M.nd; s.n = 3*(M.nd + L.nd); s.build()
    def pieces(s, nq=None, far=True):
        """yield points, weights, ids of functions and their value, slope, bend: patch cells, then the lattice alone"""
        M, L = s.M, s.L; P2, Pn = crule(2), crule(nq or s.nq)
        for t in range(len(M.T)):
            near = np.abs(M.V[M.T[t]]).max() <= A0 + 1e-12; LL, w = P2 if near and nq is None else Pn
            x, v, g, h = [a[0].reshape((-1,) + a.shape[3:]) for a in M.tab(LL, slice(t, t + 1))]; ww = (M.vol[t][:, None]*w).ravel()
            if near: yield x, ww, M.I[t], v, g, h; continue
            W = weight(x, s.kind); a = times(W, v, g, h); id_, v, g, h = L.tab(x); b = times((1 - W[0], -W[1], -W[2]), v, g, h)
            yield x, ww, np.concatenate([M.I[t], M.nd + id_]), *[np.concatenate([p, q], 1) for p, q in zip(a, b)]
        if not far: return
        k = L.lo + L.h*np.arange(L.n + 1); k = np.unique(np.concatenate([k, [-B0, B0]]).round(13)); tt, wt = np.polynomial.legendre.leggauss(4)
        for c in itertools.product(range(len(k) - 1), repeat=3):
            lo, hi = k[list(c)], k[np.array(c) + 1]; mid = (lo + hi)/2
            if np.abs(mid).max() < B0: continue
            x = np.stack(np.meshgrid(*[mid[i] + (hi - lo)[i]/2*tt for i in range(3)], indexing='ij'), -1).reshape(-1, 3); yield x, np.einsum('i,j,k->ijk', wt, wt, wt).ravel()*(hi - lo).prod()/8, *((lambda r: (M.nd + r[0],) + r[1:])(L.tab(x)))
    def build(s):
        K = sp.csr_matrix((s.n, s.n)); r, c, v, cnt = [], [], [], 0
        def flush(K):
            return K + sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (s.n, s.n))
        for x, w, I, f, g, h in s.pieces():
            S = strain(h)*np.sqrt(2*w)[:, None, None]; S = S.reshape(-1, S.shape[2]); J = (3*I[:, None] + np.arange(3)).ravel(); k = (S.T@S).ravel(); nz = k != 0
            r.append(np.repeat(J, len(J))[nz].astype(np.int32)); c.append(np.tile(J, len(J))[nz].astype(np.int32)); v.append(k[nz]); cnt += nz.sum()
            if cnt > 3e7: K = flush(K); r, c, v, cnt = [], [], [], 0
        K = flush(K); s.K = (K + K.T)/2
    def errors(s, q, tr, nq=4):
        Q = q.reshape(-1, 3); e = np.zeros(4); vol = 0
        for x, w, I, f, g, h in s.pieces(nq):
            G = np.einsum('ijc,pkjl,kc->pil', EPS, h, Q[I], optimize=True); u = np.einsum('ijc,pkj,kc->pi', EPS, g, Q[I], optimize=True); T = tr.G(x); D = lambda a: ((a + a.swapaxes(-1, -2))**2).sum((-1, -2))/2
            e += (w@D(G - T), w@D(T), w@((u - tr.u(x))**2).sum(-1), w@(tr.u(x)**2).sum(-1)); vol = max(vol, np.abs(np.trace(G, axis1=1, axis2=2)).max()/np.abs(T).max())
        return (e[0]/e[1])**.5, (e[2]/e[3])**.5, e[1], vol
def run(m, nq=3, kind=5, jit=.2, eig=False, shift=.37, seed=4):
    t0 = time.time(); f = np.array([.7, -.5, 1.1]); tr = Push(f, (.06, -.04, .09)); S = Sys(m, nq, kind, jit, seed, (shift,)*3); M, L = S.M, S.L
    told = np.zeros(S.n//3, bool); told[:M.nd] = M.onplane(lambda x: np.abs(x).max(1) < .5 + 1e-9); i = np.arange(L.N); e = (i < 3) | (i > L.N - 4); told[M.nd:] = (e[:, None, None] | e[None, :, None] | e[None, None]).ravel()
    g = np.zeros((S.n//3, 3)); g[:M.nd] = M.told(tr.A, tr.dA); 
    ql = L.quasi(tr.A); g[M.nd:] = np.where(told[M.nd:, None], ql, 0); t3 = np.repeat(told, 3); q = np.where(t3, g.ravel(), 0.); d = S.K.diagonal(); F = np.where(~t3 & (d > 1e-30*d.max()))[0]
    A = S.K[F][:, F]; ta = time.time() - t0; q[F] = solve(A, -(S.K@q)[F]); r = dict(m=m, nq=nq, kind=kind, jit=jit, shift=shift, cells=len(M.T), unknowns=len(F), nnz=A.nnz, patch=int((~told[:M.nd]).sum()*3), weak='%.1e' % (d[F].min()/np.median(d[F])))
    r['slope_err'], r['speed_err'], E, r['volume'] = S.errors(q, tr); r['energy_err'] = q@S.K@q/E - 1; w = []
    for e in np.eye(3):
        B = np.einsum('ikj,k->ij', EPS, e)/2; a = np.zeros((S.n//3, 3)); a[:M.nd] = M.told(lambda x: x@B.T, lambda x: np.tile(B, (len(x), 1, 1))); w.append(a.ravel())
    r['force_err'] = float(np.linalg.norm(np.array(w)@(S.K@q) - f)/np.linalg.norm(f)); S.w = np.array(w); S.F, S.q, S.f = F, q, f
    if eig:
        D = sp.diags(1/np.sqrt(A.diagonal())); C = (D@A@D).tocsr()
        if len(F) < 7000: s = la.eigvalsh(C.toarray()); r['low'] = s[:6].tolist(); r['below'] = [int((s < s[-1]*c).sum()) for c in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6)]; r['cond'] = s[-1]/s[0]
        else:
            U = sp.triu(C, format='csr'); p = PyPardisoSolver(mtype=2); p.factorize(U); op = sla.LinearOperator(C.shape, matvec=lambda b: p.solve(U, b), dtype=float)
            r['cond'] = float(sla.eigsh(op, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0]*sla.eigsh(C, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0])
        b = -(S.K@np.where(t3, g.ravel(), 0.))[F]; z = [0]; y, info = sla.cg(C, D@b, rtol=1e-8, maxiter=20000, callback=lambda x: z.__setitem__(0, z[0] + 1)); r['steps'] = z[0]; q2 = np.where(t3, g.ravel(), 0.); q2[F] = D@y; r['force_err_cg'] = float(np.linalg.norm(S.w@(S.K@q2) - f)/np.linalg.norm(f))
    r['assemble'] = ta; r['sec'] = time.time() - t0; print(json.dumps({k: (float('%.4g' % v) if isinstance(v, float) else v) for k, v in r.items()}), flush=True); return S, A, r
if __name__ == '__main__':
    a = sys.argv[1:]; [run(int(m), int(a[1]) if len(a) > 1 else 3, int(a[2]) if len(a) > 2 else 5, float(a[3]) if len(a) > 3 else .2, len(a) > 4 and a[4] == 'eig', float(a[5]) if len(a) > 5 else .37) for m in a[0].split(',')]
