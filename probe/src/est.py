"""est.py: a number that says how much work the body's cells still miss, without a second solve.
Every function of a body's lattice falls into 5 x 5 of half its cell. For each of those not yet in the form: what one of them alone would still gain, (load - stiffness x answer)^2 / its own stiffness.
Their sum over the answer's work is the number; for mixtures of loads the largest over all of them."""
import copy, numpy as np
def rich(form, f, only=None):
    g = copy.copy(f); g.b = []; old = [np.arange(f.nr)]; at = f.nr; new = [np.zeros(f.nr, bool)]; cost = [np.ones(f.nr)]
    for b in f.b:
        c = copy.copy(b); lev = [(q[0], q[1], q[2] >= 0) for q in b.lat]; j = len(lev); cc, l, _ = lev[-1]
        off = [q.t[0]/b.hb for q in lev[0][1]]; n = [q.n for q in l]; L = [form.Line(np.arange(2*(len(q.t)-1)+1)*(q.t[1]-q.t[0])/2+q.t[0]) for q in l]; lev.append((cc/2, L, np.zeros(L[0].n*L[1].n, bool))); add = [m.copy() for _, _, m in lev]
        for i in range(j):
            m = lev[i][2].reshape(lev[i][1][0].n, lev[i][1][1].n); I, J = np.nonzero(m); w = lev[i+1][1]
            for p in range(5):
                for q in range(5): k = (2*I+p < w[0].n) & (2*J+q < w[1].n); add[i+1][((2*I+p)*w[1].n+2*J+q)[k]] = True
        n0 = 0; c.lat = []; mk = []; pos = []; co = []
        for (cc, l, was), now in zip(lev, add): mp = np.full(len(now), -1); mp[now] = n0+np.arange(now.sum()); pos.append(mp[was]); mk.append(~was[now]); co.append(np.full(now.sum(), (cc/b.hb)**-2.)); n0 += int(now.sum()); c.lat.append((cc, l, mp))
        c.nq = n0; r = len(b.lays)+(not b.rigid); c.n = 4+n0*r; pos, mk, co = map(np.concatenate, (pos, mk, co)); old.append(at+np.r_[np.arange(4), np.concatenate([4+k*n0+pos for k in range(r)])]); new.append(np.r_[np.zeros(4, bool), np.tile(mk, r)]); cost.append(np.r_[np.ones(4), np.concatenate(([] if b.rigid else [co/b.hb**2])+[(f.h/b.hb)**2*co]*len(b.lays))]); at += c.n; g.b.append(c)
    end = f.of[-1]; d = at-end; g.g = [(*z[:4], z[4]+d) for z in f.g]; old.append(np.arange(end, f.N)+d); g.N = f.N+d; new.append(np.zeros(f.N-end, bool)); cost.append(np.ones(f.N-end)); g.of = np.cumsum([f.nr]+[c.n for c in g.b]); return g, np.concatenate(old), np.concatenate(new), np.concatenate(cost)
import scipy.sparse as sp, scipy.linalg as la
def factor(f):                                       # the answer's own factor again
    i = f.idx; dg = f.K.diagonal()[i]+f.gl[i]; d = 1/np.sqrt(dg); A = f.K[i][:, i]; e = max(f.shift, 1e-14); A = sp.diags(d)@A@sp.diags(d)+sp.diags(f.gl[i]*d*d+e)
    if len(i) < 5000: L = la.cho_factor(A.toarray(), lower=True); return i, d, lambda b: la.cho_solve(L, b)
    import pypardiso; T = sp.triu(A, format='csr'); T.sort_indices(); L = pypardiso.PyPardisoSolver(mtype=2); L.factorize(T); return i, d, lambda b: L.solve(T, np.asfortranarray(b))
def number(form, f, pts, steps=(3, 10, 30)):
    """-> E: what each function alone gains, summed (loads x loads); Q[k]: work matrix after k steps of conjugate gradients in the richer room, from the answer on (never over the true one, any mixture)"""
    g, old, new, cost = rich(form, f); x = np.zeros((g.N, f.x.shape[1])); x[old] = f.x; h = np.zeros(g.N); h[old] = f.gl; h[new] = f.lift*cost[new]
    class Two:
        def __init__(s, n): s.d = np.zeros(n); s.A = []
        def add(s, A):
            A = A.tocsr(); A.sum_duplicates(); s.d += np.asarray(A.power(2).sum(0)).ravel()
            if A.nnz: c = np.unique(A.indices); q = np.zeros(A.shape[1], int); q[c] = np.arange(len(c)); B = np.zeros((A.shape[0], len(c))); B[np.repeat(np.arange(A.shape[0]), np.diff(A.indptr)), q[A.indices]] = A.data; B = la.qr(B, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)]; k = B != 0; s.A.append(sp.csr_matrix((B[k], np.broadcast_to(c, B.shape)[k], np.r_[0, np.cumsum(k.sum(1))]), (len(B), A.shape[1])))
        def done(s): return s
        def root(s): return None
    keep = form.Sum; form.Sum = Two
    if pts is not None: g.points = lambda: pts
    try: g.build()
    finally: form.Sum = keep
    A = g.K.A; K = lambda v: sum(a.T@(a@v) for a in A)+h[:, None]*v; k = new & (g.K.d > 0); D = g.K.d[k]+h[k]; r = g.F-K(x); E = r[k].T@(r[k]/D[:, None]); i, d, go = factor(f); io = old[i]; live = k.copy(); live[io] = True; r[~live] = 0
    def pre(v): y = 0*v; y[k] = v[k]/D[:, None]; y[io] = d[:, None]*go(d[:, None]*v[io]); return y
    y = pre(r); p = y; m = (r*y).sum(0); Q = {}
    for n in range(1, max(steps)+1):
        q = K(p); q[~live] = 0; pq = (p*q).sum(0); a = m/np.where(pq > 0, pq, np.inf); x = x+a*p; r = r-a*q; y = pre(r); z = (r*y).sum(0); p = y+z/np.where(m > 0, m, np.inf)*p; m = z
        if n in steps: Fx = g.F.T@x; B = Fx+Fx.T-x.T@K(x); Q[n] = (B+B.T)/2
    return E, Q, int(k.sum())
