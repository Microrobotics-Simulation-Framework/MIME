"""two.py: a second direct solve. min |D u|^2 / 2 - f.u with C u = g, as one sparse matrix in the energy rows v = D u, the unknowns and the multipliers: nothing is squared, no shift. T: other combinations of the functions, used where the plain ones are so nearly dependent that the factor fails.
[ -a D 0 ; D' 0 C' ; 0 C 0 ], v = D u / a (a only spreads the pivots; it leaves the answer as it is); one LU with matching, refined with residuals and sums in 80-bit numbers. C = R C0: independent combinations R of the stored rows C0; the residual is taken from C0."""
import numpy as np, scipy.sparse as sp
LD = np.longdouble


def mul(A, x):
    out = np.zeros((A.shape[0], x.shape[1]), LD)
    ne = np.flatnonzero(np.diff(A.indptr))
    if len(ne):
        out[ne] = np.add.reduceat(A.data.astype(LD)[:, None] * x[A.indices], A.indptr[ne], axis=0)
    return out


nr = lambda x: np.sqrt((x**2).sum(0))


def solve(D, C0, R, F, g, rounds=60, al=1., T=None):
    from pypardiso import PyPardisoSolver
    D, C0, R = D.tocsr(), C0.tocsr(), R.tocsr()
    D.eliminate_zeros()
    D = D[np.flatnonzero(np.diff(D.indptr))]
    T = sp.identity(D.shape[1], format='csr') if T is None else T.tocsr()
    Tt, Dz = T.T.tocsr(), (D @ T).tocsr()
    k, n = Dz.shape
    su = 1 / np.sqrt(np.asarray(Dz.multiply(Dz).sum(0)).ravel())
    d = sp.diags
    Ds = (Dz @ d(su)).tocsr()
    C = (R @ C0 @ T @ d(su)).tocsr()
    sb = 1 / np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel())
    C = (d(sb) @ C).tocsr()
    b = C.shape[0]
    A = (sp.bmat([[-al * sp.identity(k), Ds, None], [Ds.T, None, C.T], [None, C, None]]).tocsr() + 0 * sp.identity(k + n + b)).tocsr()
    A.sort_indices()
    ps = PyPardisoSolver(mtype=11)
    ps.factorize(A)
    Dt, Ct, Rt = D.T.tocsr(), C0.T.tocsr(), R.T.tocsr()
    c = F.shape[1]
    V, u, p, h = np.zeros((k, c), LD), np.zeros((D.shape[1], c), LD), np.zeros((b, c), LD), []
    f8 = lambda x: x.astype(float)
    Z = []
    for it in range(rounds):
        e = np.vstack([f8(al * V - mul(D, u)), su[:, None] * f8(mul(Tt, F - mul(Dt, V) - mul(Ct, mul(Rt, p)))), sb[:, None] * f8(mul(R, g - mul(C0, u)))])
        x = np.asarray(ps.solve(A, np.asfortranarray(e))).reshape(e.shape)
        q = A @ x                                                     # corrections combined to least residual, as a guard where one alone stalls
        for _ in range(2):
            for y_, p_ in Z:
                a = (p_ * q).sum(0)
                q, x = q - p_ * a, x - y_ * a
        t = nr(q)
        t = np.where(t > 0, t, 1)
        Z = (Z + [(x / t, q / t)])[-12:]
        x, w = 0 * x, e
        for y_, p_ in Z:
            a = (p_ * w).sum(0)
            x, w = x + y_ * a, w - p_ * a
        du = mul(T, (su[:, None] * x[k:k + n]).astype(LD))
        V, u, p = V + x[:k], u + du, p + sb[:, None] * x[k + n:]
        h.append(f8(nr(mul(D, du)) / nr(mul(D, u))))
        m = h[-1].max()
        if not np.isfinite(m) or m < 1e-16 or it > 20 and m > .5 * min(y.max() for y in h[:-10]):
            break
    ps.free_memory(everything=True)
    rf = su[:, None] * f8(mul(Tt, F - mul(Dt, mul(D, u)) - mul(Ct, mul(Rt, p))))
    rb = sb[:, None] * f8(mul(R, g - mul(C0, u)))
    en = nr(mul(D, u))
    return u, mul(Rt, p), dict(last=h[-1].tolist(), its=len(h), force=f8(nr(rf) / en).tolist(), rows=f8(nr(rb) / en).tolist(), nnz=int(A.nnz))


def functional(D, C0, F, g, x1, p1, x2, p2):
    """which of two answers is right, trusting neither: by load. e = x1 - x2; the force left at x (F - D'D x - C0'p) times e, over |D e|^2.
    one: from x2's residual, 1 where x1 is right and 0 where x2 is; two: from x1's, 0 where x1 is right and -1 where x2 is. lower: (J(x1) - J(x2)) / (|De|^2 / 2), with p.(rows left) taken out: -1 where x1 is right, 1 where x2 is. slip: that part alone"""
    D, C0 = D.tocsr(), C0.tocsr()
    Dt, Ct = D.T.tocsr(), C0.T.tocsr()
    x1, x2 = x1.astype(LD), x2.astype(LD)
    e = x1 - x2
    De, D1, D2 = mul(D, e), mul(D, x1), mul(D, x2)
    E = (De**2).sum(0)
    r2, r1 = F - mul(Dt, D2) - mul(Ct, p2.astype(LD)), F - mul(Dt, D1) - mul(Ct, p1.astype(LD))
    J = lambda V, x: (V**2).sum(0) / 2 - (F * x).sum(0)
    s1, s2 = (p2 * (mul(C0, x1) - g)).sum(0), (p2 * (mul(C0, x2) - g)).sum(0)
    f = lambda z: z.astype(float).tolist()
    return dict(diff=f(np.sqrt(E / (D2**2).sum(0))), one=f((r2 * e).sum(0) / E), two=f((r1 * e).sum(0) / E), lower=f((J(D1, x1) - J(D2, x2) + s1 - s2) / (E / 2)), slip=f((s1 - s2) / (E / 2)))


def settled(D, C0, R, F, g, leaf):
    """plain functions first; where that does not settle, the same matrix in directions of unit energy"""
    a = solve(D, C0, R, F, g)
    if max(a[2]['last']) < 1e-12:
        return a
    import own2
    b = solve(D, C0, R, F, g, T=own2.basis(D.tocsr(), leaf))
    b[2]['plain'] = dict(last=a[2]['last'], rows=a[2]['rows'], force=a[2]['force'])
    return b if not max(b[2]['last']) > max(a[2]['last']) else a
