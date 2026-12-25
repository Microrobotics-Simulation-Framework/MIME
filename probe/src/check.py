"""check.py: a true upper bound on the energy error of ANY vector x of  min |R x|^2 / 2 - F'x  over  B x = c, one flux row left out by count.
It only reads: "x is within E of the discrete answer in energy", or "no answer". Nothing stops or steers a solve.
E^2 = eta^2 + |v|^2: eta from one small solve a leaf (loads that sum to the residual), v a lift of the row defect.
Candidates for the rim forces, each a true bound: (1) none; (2) the 6 softest motions of each leaf, squared small problem, one factor, two corrections. E = the least of them."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
LD = np.longdouble
nr = np.linalg.norm


class SPD:
    """one symmetric factor, unit diagonal; tightness only, never validity"""
    def __init__(s, A):
        A = sp.csr_matrix(A)
        s.q = 1 / np.sqrt(A.diagonal())
        A = sp.csr_matrix(sp.diags(s.q) @ A @ sp.diags(s.q))
        U = sp.triu(A, format='csr')
        U.sort_indices()
        from pypardiso import PyPardisoSolver
        s.ps = PyPardisoSolver(mtype=-2)
        for k, v in {1: 1, 2: 2, 8: 0, 10: 13, 11: 0, 13: 0, 18: -1, 19: -1, 21: 1}.items():
            s.ps.set_iparm(k, v)
        s.ps.factorize(U)
        s.M, s.n, s.nnz, s.fill = U, A.shape[0], A.nnz, int(s.ps.get_iparm(18))
        s.mflops, s.negative = int(s.ps.get_iparm(19)), int(s.ps.get_iparm(23))

    def __call__(s, b):
        return s.q[:, None] * s.ps.solve(s.M, np.asfortranarray(s.q[:, None] * b)).reshape(b.shape)


class Groups:
    """dense leaf blocks of equal shape together; products in the type of the argument"""
    def __init__(s, blocks, idx):
        g = {}
        for c, b in enumerate(blocks):
            g.setdefault(b.shape, []).append(c)
        s.g = [(np.array(c), np.array([idx[i] for i in c]), np.array([blocks[i] for i in c])) for c in g.values()]
        s.ld = None

    def blocks(s, dt):
        if dt != LD:
            return s.g
        if s.ld is None:
            s.ld = [(a, b, x.astype(LD)) for a, b, x in s.g]
        return s.ld


class Check:
    def __init__(s, P, rim='soft', metric='plain', ns=6, rows=False, small=True):
        """P: two.P. rim 'soft': diag(K_c) times the 6 softest motions; 'seen': the 6 directions on the SHARED unknowns in which the leaf is most compliant.
        metric 'plain': multiplier and lift from the unit rows' B B'; 'energy': the same with each unknown scaled to unit energy.
        rows True: each leaf's own rows (as forces) join its rim forces: a change of the multiplier IS such a force, so the bound no longer depends on the multiplier (one of them, the root's flux row, left out by count: together they are the constant pressure, which no leaf feels)"""
        s.P, s.N, s.n, s.NS = P, P.N, P.n, ns
        s.cols = P.cols
        s.off = np.cumsum([0] + [len(c) for c in s.cols])
        s.idx = np.concatenate(s.cols)
        s.nb = nb = s.off[-1]
        loc = [np.arange(a, b) for a, b in zip(s.off[:-1], s.off[1:])]
        dg = np.concatenate([(r * r).sum(0) for r in P.R])
        s.dK = np.bincount(s.idx, dg, s.n)
        s.w = dg / s.dK[s.idx]
        s.gather = sp.csr_matrix((np.ones(nb), (np.arange(nb), s.idx)), (nb, s.n))
        O = (s.gather @ s.gather.T).tocsr()
        O.setdiag(0)
        O.eliminate_zeros()
        s.O, s.w1 = O, O @ s.w                                      # 1 - w, added up from the other leaves
        held = s.w1 > 0
        o = np.argsort(s.idx, kind='stable')
        s.ord, s.st = o, np.concatenate([[0], np.cumsum(np.bincount(s.idx, minlength=s.n))[:-1]])
        # rows: unit length; one flux row of the (one) region left out: the leaf with the largest share in the combination
        B = P.B.tocsr()
        s.rn = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel())
        s.root = int(np.argmax(np.abs(P.one[::4])))
        s.drop = 4 * s.root
        s.keep = np.setdiff1d(np.arange(4 * s.N), [s.drop])
        s.B = (sp.diags(1 / s.rn) @ B).tocsr()
        s.Bk = s.B[s.keep].tocsr()
        s.c = P.G / s.rn[:, None]
        s.Sm = np.ones(s.n) if metric == 'plain' else 1 / s.dK
        s.G = SPD(s.Bk @ sp.diags(s.Sm) @ s.Bk.T)
        # leaf tables, by singular values only
        Q, F, sv, s.least, own = [], [], [], [], 0
        fr, fc, fv, nf = [], [], [], 0
        for c, R in enumerate(P.R):
            i = slice(s.off[c], s.off[c + 1])
            z = 1 / np.sqrt(dg[i])[:, None]
            Bl = s.B[[4 * c + t for t in range(4) if not (t == 0 and c == s.root)]][:, s.cols[c]].toarray() * z.T
            Bl = Bl / nr(Bl, axis=1)[:, None]
            _, rv, Vt = np.linalg.svd(Bl)
            Zh = Vt[len(Bl):].T
            _, sg, V = np.linalg.svd(R @ (z * Zh), full_matrices=False)
            k = Zh.shape[1]
            assert len(sg) == k
            with np.errstate(all='ignore'):
                q = (V / sg[:, None]) @ (z * Zh).T
            Q.append(q)
            s.least.append((sg[-1] / sg[0], rv[-1] / rv[0]))
            if rim == 'soft':
                f = (Zh @ V[max(0, k - s.NS):].T) / z
            else:
                h = np.flatnonzero(held[i])
                m = min(s.NS, len(h))
                f = np.zeros((len(z), m))
                if m:
                    f[h] = np.linalg.svd((q * (1 / z.T))[:, h] / np.abs(q * (1 / z.T)).max(), full_matrices=False)[2][:m].T / z[h]
            if rows:
                f = np.hstack([f, Bl.T / z])
            f = f * held[i][:, None]                                # a force on an unknown nobody else holds changes nothing
            m = f.shape[1]
            fr.append(np.repeat(loc[c], m)), fc.append(np.tile(nf + np.arange(m), len(z))), fv.append(f.ravel())
            nf += m
        s.least = np.array(s.least)
        s.F = sp.csr_matrix((np.concatenate(fv), (np.concatenate(fr), np.concatenate(fc))), (nb, nf))
        s.Q = Groups(Q, loc)
        s.R = Groups(P.R, loc)
        s.Rt = Groups([r.T for r in P.R], loc)
        Bb = [s.B[4 * c:4 * c + 4][:, s.cols[c]].toarray() for c in range(s.N)]
        s.Bb = Groups(Bb, loc)
        if not small:
            s.work = dict(Q=int(sum(q.size for q in Q)), R=int(sum(r.size for r in P.R)), B=int(P.B.nnz))
            return
        # the small problem
        C = (sp.diags(s.w1) @ s.F - sp.diags(s.w) @ (O @ s.F)).tocsr()
        C.eliminate_zeros()
        s.C, s.Ct = C, C.T.tocsr()
        A = (sp.block_diag(Q, 'csr') @ C).tocsc()
        cn = np.sqrt(np.asarray(A.multiply(A).sum(0)).ravel())
        s.live = np.flatnonzero(cn > 0)
        s.nf = nf
        A = A[:, s.live]
        s.M = SPD(A.T @ A)
        s.work = dict(Q=int(sum(q.size for q in Q)), R=int(sum(r.size for r in P.R)), A=int(A.nnz), small_nnz=s.M.nnz, small_factor=s.M.fill, small_n=s.M.n, small_negative_pivots=s.M.negative, small_factor_mflops=s.M.mflops, rows_factor_mflops=s.G.mflops, gram_flops=float((np.diff(A.tocsr().indptr).astype(float)**2).sum()), rows_factor=s.G.fill, rows_nnz=s.G.nnz,
                      F=int(s.F.nnz), C=int(C.nnz), B=int(P.B.nnz), tables_flops=float(sum(r.shape[0] * r.shape[1] * q.shape[0] + 4. * min(r.shape[0], q.shape[0]) * q.shape[0]**2 + 8. * q.shape[0]**3 + q.shape[0]**2 * r.shape[1] + 9. * r.shape[1]**3 for r, q in zip(P.R, Q))),
                      broken=int(nb), n=s.n, leaves=s.N)

    # products by leaf, in the type of x
    def sum_(s, y):
        """broken list -> unknowns"""
        return np.add.reduceat(y[s.ord], s.st, axis=0)

    def lap(s, x, dt=LD):
        """K x = the sum over the leaves of R'(R x); |R x|^2"""
        X = x[s.idx]
        y = np.zeros_like(X)
        e = np.zeros(x.shape[1], dt)
        for (c, l, R), (c2, l2, Rt) in zip(s.R.blocks(dt), s.Rt.blocks(dt)):
            v = R @ X[l]
            e += (v * v).sum((0, 1))
            y[l2] = Rt @ v
        return s.sum_(y), e

    def en(s, x):
        X = np.asarray(x, LD)[s.idx]
        return np.sqrt(sum(((R @ X[l])**2).sum((0, 1)) for c, l, R in s.R.blocks(LD))).astype(float)

    def rows(s, x):
        X, d = x[s.idx], np.zeros((4 * s.N, x.shape[1]), LD)
        for c, l, B in s.Bb.blocks(LD):
            d[4 * c[:, None] + np.arange(4)] = B @ X[l]
        return d

    def rowsT(s, p):
        """p on all 4 N rows (0 on the one left out)"""
        y = np.zeros((s.nb, p.shape[1]), LD)
        for c, l, B in s.Bb.blocks(LD):
            y[l] = np.swapaxes(B, 1, 2) @ p[4 * c[:, None] + np.arange(4)]
        return s.sum_(y)

    def full(s, pk):
        p = np.zeros((4 * s.N, pk.shape[1]), LD)
        p[s.keep] = pk
        return p

    def eta(s, t, dt=LD):
        t = np.asarray(t, dt)
        return np.sqrt(sum(((Q @ t[l])**2).sum((0, 1)) for c, l, Q in s.Q.blocks(dt)))

    def qt(s, t):
        """Q'Q t in doubles"""
        y = np.zeros_like(t)
        for c, l, Q in s.Q.g:
            y[l] = np.swapaxes(Q, 1, 2) @ (Q @ t[l])
        return y

    def back(s, t, r):
        """the sum defect handed back by the shares, twice"""
        for _ in range(2):
            t = t - s.w[:, None] * (s.sum_(t) - r)[s.idx]
        return t

    def __call__(s, x, tol=1e-8, drop_leaf=None, F=None, c=None):
        x = np.asarray(x, LD).reshape(s.n, -1)
        F, c = s.P.F if F is None else F, s.c if c is None else c
        k = x.shape[1] // F.shape[1]                                 # several iterates side by side, the loads repeated
        F, c = np.tile(F, k), np.tile(c, k)
        d = s.rows(x) - c                                           # 1
        Kx, e2 = s.lap(x)
        g = Kx - F
        xK = np.sqrt(e2).astype(float)
        p = -s.G(np.asarray(s.Bk @ (s.Sm[:, None] * np.asarray(g, float))))   # 2
        r = -g - s.rowsT(s.full(p))
        a = s.w[:, None] * r[s.idx]                                 # 3
        ad = np.asarray(a, float)
        mu = np.zeros((s.nf, x.shape[1]))                           # 5
        for _ in range(3):
            mu[s.live] -= s.M((s.Ct @ s.qt(ad + s.C @ mu))[s.live])
        rn = nr(np.asarray(r, float), axis=0)
        o = dict(eta=[], void=[], sum=[])
        for t in (a, a + s.C @ mu):
            t = s.back(t, r)                                        # 6
            if drop_leaf is not None:
                t[s.off[drop_leaf]:s.off[drop_leaf + 1]] = 0
            df = nr(np.asarray(s.sum_(t) - r, float), axis=0) / np.maximum(rn, 1e-300)
            eta = s.eta(t).astype(float)                            # 7
            s.t = t
            o['sum'].append(df), o['eta'].append(eta), o['void'].append(~(df <= 1e-12) | ~np.isfinite(eta))
        dk = np.asarray(d[s.keep], float)
        v = np.zeros((s.n, x.shape[1]), LD)
        rem = d[s.keep]
        for _ in range(3):
            v = v + s.Sm[:, None] * s.rowsT(s.full(s.G(np.asarray(rem, float))))
            rem = d[s.keep] - s.rows(v)[s.keep]
        vK = s.en(v)
        eta, void = np.array(o['eta']), np.array(o['void'])
        eb = np.where(void, np.inf, eta).min(0)
        E = np.sqrt(eb**2 + vK**2)
        with np.errstate(all='ignore'):
            ok = np.isfinite(E) & (E <= tol * (xK - E))
        return dict(E=E, none=np.sqrt(eta[0]**2 + vK**2), rim=np.sqrt(eta[1]**2 + vK**2), void_none=void[0], void_rim=void[1], void=~np.isfinite(E), sum=np.array(o['sum']), lift=vK, lift_left=nr(np.asarray(rem, float), axis=0) / np.maximum(nr(dk, axis=0), 1e-300),
                    dropped=np.abs(np.asarray(d[s.drop], float)), dropped_over=np.abs(np.asarray(d[s.drop], float)) / np.maximum(nr(c, axis=0), 1e-300), xK=xK, certified=ok)

    def count(s):
        """stored numbers read in one evaluation for one load, tables and factors standing; and the bytes they take"""
        w = s.work
        solve = 2 * w['small_factor'] + 2 * w['C'] + 2 * w['Q']
        W = dict(residual=2 * w['R'] + 2 * w['B'], multiplier=2 * w['rows_factor'] + w['B'], rim=3 * solve + w['C'], leaf_pass=2 * w['Q'], lift=3 * (2 * w['rows_factor'] + 2 * w['B']) + w['R'])
        b = dict(leaf_tables=8 * w['Q'], small_factor=12 * w['small_factor'], rows_factor=12 * w['rows_factor'], forces=12 * (w['F'] + 2 * w['C']))
        return dict(numbers=W, numbers_total=sum(W.values()), bytes=b, bytes_total=sum(b.values()), build_flops=dict(tables=w['tables_flops'], small_matrix=w['gram_flops'], small_factor=1e6 * w['small_factor_mflops'], rows_factor=1e6 * w['rows_factor_mflops']))

    def cheap(s, x, p, tree, passes=3, drop_leaf=None):
        """a true bound with no factor and no small problem: the multiplier p (4 N numbers) and the lift's map (row values -> unknowns) are the SOLVER'S, the residual goes to the leaves by their shares, one leaf pass.
        -> eta, lift, what the lift leaves of the row defect (the bound holds for the defect that is met; the rest is reported)"""
        x = np.asarray(x, LD).reshape(s.n, -1)
        k = x.shape[1] // s.P.F.shape[1]
        d = s.rows(x) - np.tile(s.c, k)
        Kx, e2 = s.lap(x)
        g = Kx - np.tile(s.P.F, k)
        one = s.P.one
        p = p - np.multiply.outer(one, p[s.drop] / one[s.drop])     # the constant pressure taken out: 0 on the row left out
        r = -g - s.rowsT(np.asarray(p, LD) * s.rn[:, None])
        t = s.back(s.w[:, None] * r[s.idx], r)
        if drop_leaf is not None:
            t[s.off[drop_leaf]:s.off[drop_leaf + 1]] = 0
        df = nr(np.asarray(s.sum_(t) - r, float), axis=0) / np.maximum(nr(np.asarray(r, float), axis=0), 1e-300)
        d = d * s.rn[:, None]                                       # in the solver's scaling of the rows; it meets the net part by itself
        d = d - np.multiply.outer(one, one @ d)
        v, rem = np.zeros_like(x), d
        for _ in range(passes):
            v = v + tree(np.asarray(rem, float))
            rem = d - s.rows(v) * s.rn[:, None]
        return dict(eta=s.eta(t).astype(float), lift=s.en(v), left=nr(np.asarray(rem, float), axis=0) / np.maximum(nr(np.asarray(d, float), axis=0), 1e-300), left_size=nr(np.asarray(rem, float), axis=0), sum=df, xK=np.sqrt(e2).astype(float))

    def leaf_ld(s, c, t):
        """|leaf answer| of one leaf in long double from start to end: kernel cleaned, Householder triangle of R Z (nothing squared)"""
        R = s.P.R[c]
        z = 1 / nr(R, axis=0)
        B = s.B[[4 * c + q for q in range(4) if not (q == 0 and c == s.root)]][:, s.cols[c]].toarray()
        Bl = B * z
        Zh = np.linalg.svd(Bl / nr(Bl, axis=1)[:, None])[2][len(B):].T
        z = z.astype(LD)
        B, Z = B.astype(LD) * z, Zh.astype(LD)
        B = B / np.sqrt((B * B).sum(1))[:, None]
        for i in range(len(B)):
            for _ in range(2):
                B[i] = B[i] - (B[:i] @ B[i]) @ B[:i]
            B[i] = B[i] / np.sqrt(B[i] @ B[i])
        for _ in range(3):
            Z = Z - B.T @ (B @ Z)
        Z = Z * z[:, None]
        A = R.astype(LD) @ Z
        n = A.shape[1]
        for j in range(n):
            u = A[j:, j].copy()
            q = np.sqrt(u @ u)
            u[0] += q if u[0] >= 0 else -q
            A[j:, j:] = A[j:, j:] - np.outer(u, (2 / (u @ u)) * (u @ A[j:, j:]))
        y = Z.T @ np.asarray(t, LD)
        for i in range(n):
            y[i] = (y[i] - A[:i, i] @ y[:i]) / A[i, i]
        return np.sqrt((y * y).sum(0)).astype(float)
