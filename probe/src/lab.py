"""lab.py: the core's matrix at a told scene's moment, and helpers for conjugate gradients. Energy and answer unchanged; a helper only changes the way there."""
import sys, json, time, numpy as np, scipy.sparse as sp
import form as fo, scene10 as sc, step as st
def scene(n, p, lev, gap=None):
    """gap: faces, pair, strand with another least gap"""
    d = sc.load(n); q = np.array(d['q0'], float)
    if gap is not None:
        if n == 'faces': q[1, 1] = q[0, 1]+.6+.45+gap
        elif n == 'pair': s = np.array([-1, 1])/np.sqrt(2); c = (q[0, :2]+q[1, :2])/2; q[0, :2] = c-s*(.8+gap/2); q[1, :2] = c+s*(.8+gap/2)
        elif n == 'box-glide': q[0, 1] = .8+gap
        d['q0'] = q.tolist()
    rho = dict(d['rho'], REST=0.)[p]; F = fo.Form(d['room'], d['bodies'], rho or 1., level=lev, n=64 if p == 'HARD' else 32); return d, rho, F
def matrix(F, d, rho, t, dt=.05):
    c = F.place(sc.pose(d)(t)); M, K, _ = F.sums(c, F.pieces(c), 3); Mw, Kw = F.weakm(c); M = M+F.eps*Mw; K = K+F.eps*Kw; return (M/dt if rho else 0*M).tocsr(), K.tocsr(), c
class Lab:
    def __init__(s, n, p, lev, t=.5, dt=.05, gap=None):
        s.d, s.rho, s.F = scene(n, p, lev, gap); F = s.F; told = F.told; s.fr = fr = np.setdiff1d(np.arange(F.n), told); s.c = None; s.dt = dt
        M0, K0, s.c0 = matrix(F, s.d, s.rho, t-dt, dt); M1, K1, s.c = matrix(F, s.d, s.rho, t, dt); v = [np.ravel(sc.rate(s.d)(z)) for z in (t-dt, t)]
        A0, A1 = M0+K0, M1+K1; x = np.zeros(F.n); x[told] = v[0]; f = st.factor(A0[fr][:, fr], True); x[fr] = np.ravel(f((-A0@x)[fr])); f.free(); s.xold = x[fr].copy()
        y = np.zeros(F.n); y[told] = v[1]; s.A = A1[fr][:, fr].tocsr(); s.A.sort_indices(); s.Aold = A0[fr][:, fr].tocsr(); s.b = (M1@x-A1@y)[fr]; f = st.factor(s.A, True); s.x = np.ravel(f(s.b)); r = s.b-s.A@s.x; s.x += np.ravel(f(r)); s.direct = f; s.n = len(fr); s.E = A1[told][:, fr]; s.f0 = s.E@s.x+A1[told][:, told]@v[1]-(M1@x)[told]
        pos = np.full(F.n, -1); pos[fr] = np.arange(len(fr)); s.parts = [np.sort(pos[k[k >= 0]]) for k in F.num]; s.num = [np.where(k >= 0, pos[np.maximum(k, 0)], -1) for k in F.num]; s.rest = np.setdiff1d(np.arange(s.n), np.concatenate(s.parts)); s.dia = s.A.diagonal()
    def off(s, x): return float(abs(s.E@(x-s.x)).max()/abs(s.f0).max())
def cg(L, pre, tols=(1e-3, 1e-6, 1e-10), most=20000, x0=None, A=None, every=1):
    """steps until the error in the energy's measure is under tol x the answer's; -> {tol: (steps, force off)}"""
    A = L.A if A is None else A; b = L.b; x = np.zeros(L.n) if x0 is None else x0.copy(); r = b-A@x; z = pre(r); p = z.copy(); rz = r@z; e0 = np.sqrt(L.x@(L.A@L.x)); o = {}; T = list(tols); tm = time.perf_counter(); lost = 0.
    if not rz > 0: return dict(bad='helper not positive')
    for k in range(1, most+1):
        q = A@p; e = p@q
        if not e > 0: o['bad'] = 'no energy'; return o
        a = rz/e; x += a*p; r -= a*q
        if k % every == 0:
            tc = time.perf_counter(); d = x-L.x; en = np.sqrt(abs(d@(L.A@d)))/e0
            while T and en < T[0]: o['%g' % T.pop(0)] = (k, L.off(x), round(tc-tm-lost, 3))
            lost += time.perf_counter()-tc
            if not T: return o
        z = pre(r); g = r@z
        p = z+g/rz*p; rz = g
    o['left'] = float(en); return o
class Block:
    """one exact block"""
    def __init__(s, A, i): s.i = i; s.f = st.factor(A[i][:, i].tocsr(), True)
    def __call__(s, r): return np.ravel(s.f(r[s.i]))
def additive(L, sets, diag=True, coarse=None):
    B = [Block(L.A, i) for i in sets]; done = np.zeros(L.n, bool); [done.__setitem__(b.i, True) for b in B]; w = np.where(done, 0., 1/L.dia)
    if coarse is not None: R = coarse; f = st.factor((R.T@L.A@R).tocsr(), True)
    def pre(r):
        z = w*r
        for b in B: z[b.i] += b(r)
        if coarse is not None: z += R@np.ravel(f(R.T@r))
        return z
    return pre
def sweep(L, sets, coarse=None, back=True):
    """blocks one after the other, forth and back; a coarse grid in the middle"""
    A = L.A; B = [Block(A, i) for i in sets]; Ac = [A[:, b.i].tocsr() for b in B]; order = list(range(len(B)))
    if coarse is not None: R = coarse; AR = (A@R).tocsr(); f = st.factor((R.T@AR).tocsr(), True)
    def pre(r):
        z = np.zeros_like(r); r = r.copy()
        for k in order: y = B[k](r); z[B[k].i] += y; r -= Ac[k]@y
        if coarse is not None: y = np.ravel(f(R.T@r)); z += R@y; r -= AR@y
        for k in (order[::-1] if coarse is not None else order[-2::-1]) if back else (): y = B[k](r); z[B[k].i] += y; r -= Ac[k]@y
        return z
    return pre
def cond(L, pre_f):  # lowest and highest eigenvalues from the steps of a run, by Lanczos on the helped matrix
    pass
def touch(L, b):
    """all unknowns that live with body b's: every function that shares a piece with a function of its grid"""
    k = np.zeros(L.n); k[L.parts[b]] = 1; P = abs(L.A) ; P.data[:] = 1.; return np.flatnonzero((P@k > 0) | (k > 0))
if __name__ == '__main__':
    n, p, lev = sys.argv[1], sys.argv[2], float(sys.argv[3]); t = time.time(); L = Lab(n, p, lev); print(n, p, lev, 'n', L.n, [len(x) for x in L.parts], len(L.rest), 'nnz', L.A.nnz, 'refine check', abs(L.b-L.A@L.x).max()/abs(L.b).max(), '%.0fs' % (time.time()-t), flush=True)
    R = np.concatenate([L.rest, L.parts[0]]); R.sort(); own = [np.sort(np.concatenate([L.parts[0]]))]+L.parts[1:]; J = [touch(L, b) for b in range(1, L.F.nb)]; A = L.A
    fo_ = st.factor(L.Aold, True)
    for nm, mk in (('plain', lambda: (lambda r: r/L.dia)), ('own blocks', lambda: additive(L, own)), ('own blocks, constants in sweep', lambda: sweep(L, [L.rest]+own)), ('room + joint blocks, added', lambda: additive(L, own[:1]+J)), ('room + joint blocks, sweep', lambda: sweep(L, [R]+J)), ('last step\'s factor', lambda: (lambda r: np.ravel(fo_(r))))):
        t = time.time(); pre = mk(); t1 = time.time()-t; print('  %-34s' % nm, {k: (v if not isinstance(v, tuple) else (v[0], '%.1e' % v[1], v[2])) for k, v in cg(L, pre).items()}, 'made in %.2f s' % t1, flush=True)
