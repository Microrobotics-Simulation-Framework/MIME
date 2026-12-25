"""An added coarse correction in three sparse parts, one rule for every leaf of the forest:
 1. tents: for each free vertex of the leaf mesh, the scalar leaf field nearest in energy to w * (w * tent), among the functions alive only in the leaves that touch the tent's support;
 2. their scalar matrix (one unknown a vertex, the same for the three components; twice the gradient energy, never under the true one), factored;
 3. a put-back into the rows of least energy: unit-flux carriers of the wet face parts, a graph Laplacian with one pressure a leaf (film.py), moments by the leaf's own functions.
Correction = R X A^-1 X' R', R the put-back: symmetric, not negative."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
import film

C8 = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def vertices(dc):
    """corner values: for each leaf an 8 x (free vertices) table; hanging corners take the coarser leaf's trilinear value"""
    r = dc.rig
    F = 2**r.L
    at = {(l.k,) + tuple(int(x) for x in l.I): i for i, l in enumerate(dc.leaves)}
    ks = sorted({l.k for l in dc.leaves})
    val, touch = {}, {}

    def around(p):
        """leaves whose closed cell holds the point p (units of the finest cell)"""
        o = []
        for k in ks:
            s = F >> k if k >= 0 else F << -k
            for c in {tuple((p[d] - e[d]) // s if (p[d] % s == 0) else p[d] // s for d in range(3)) for e in C8.tolist()}:
                i = at.get((k,) + c)
                if i is not None:
                    o.append(i)
        return o

    def value(p):
        if p in val:
            return val[p]
        ls = around(p)
        touch[p] = ls
        for i in sorted(ls, key=lambda i: dc.leaves[i].k):
            l = dc.leaves[i]
            s = F >> l.k
            t = [(p[d] - int(l.I[d]) * s) / s for d in range(3)]
            if any(x not in (0., 1.) for x in t):
                v = {}
                for c in C8.tolist():
                    w = np.prod([t[d] if c[d] else 1 - t[d] for d in range(3)])
                    if w:
                        for q, z in value(tuple((int(l.I[d]) + c[d]) * s for d in range(3))).items():
                            v[q] = v.get(q, 0) + w * z
                val[p] = v
                return v
        val[p] = {p: 1.}
        return val[p]
    out = []
    for l in dc.leaves:
        s = F >> l.k
        out.append([value(tuple((int(l.I[d]) + c[d]) * s for d in range(3))) for c in C8.tolist()])
    near = [set() for _ in dc.leaves]                                     # leaves that touch each leaf
    for ls in touch.values():
        for i in ls:
            near[i].update(ls)
    return out, near


class Tents:
    def __init__(s, Y, fo):
        fm = Y.sp
        s.Y, s.R = Y, film.Film(Y, fo, 'lump')
        cor, near = vertices(Y)
        supp = {}
        for i, c in enumerate(cor):
            for a, v in enumerate(c):
                for p, z in v.items():
                    supp.setdefault(p, {}).setdefault(i, np.zeros(8))[a] += z
        R, C, V, n, s.fit, s.sizes = [], [], [], 0, [], []
        for p in sorted(supp):
            L = set().union(*(near[i] for i in supp[p]))
            js = sorted({g for i in L for g in fm.incell[i] if fm.g[g].supp <= L})
            J = fm.cols(js)
            if not len(J):
                continue
            at = {int(c): k for k, c in enumerate(J)}
            A, b = [], []
            for i in sorted(L):
                q, Z, T = Y.sq[i]
                k = np.array([at.get(int(c), -1) for c in q])
                ok = k >= 0
                B = np.zeros((len(Z), len(J)))
                B[:, k[ok]] = Z[:, ok]
                A.append(B)
                b.append(T[:, :8] @ supp[p].get(i, np.zeros(8)))
            A, b = np.concatenate(A), np.concatenate(b)
            nb = np.linalg.norm(b)
            c = np.linalg.norm(A, axis=0)
            U, sv, W = np.linalg.svd(A / c, full_matrices=False)
            k = sv > 1e-12 * sv[0]
            x = W[k].T @ ((U[:, k].T @ b) / sv[k]) / c
            e = np.linalg.norm(A @ x)
            s.sizes.append(len(J))
            if not e > 1e-12 * nb:
                continue
            s.fit.append(float(np.linalg.norm(A @ x - b) / nb))
            R.append(J), C.append(np.full(len(J), n)), V.append(x / e)
            n += 1
        s.C = X = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (fm.n, n))
        ZX = sp.vstack([sp.csr_matrix(Z) @ X[q] for q, Z, _ in Y.sq]).tocsr()
        A = 2 * (ZX.T @ ZX).tocsc()
        s.f = sl.splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        s.pivot = float(s.f.U.diagonal().min())
        s.E = sp.kron(X, sp.identity(3), format='csr')
        s.Et = s.E.T.tocsr()
        s.fill, s.n, s.lumps = int(s.f.L.nnz) + s.R.fill, n, s.R.lumps
        s.parts = dict(tents=X.nnz, matrix=int(s.f.L.nnz), carriers=s.R.C.nnz, laplacian=s.R.fill)

    # the put-back of least energy and its transpose
    def back(s, x):
        Y, R = s.Y, s.R
        g = R.sd[:, None] * s.lift(R, (Y.F @ x))
        v = R.C @ g
        return x - v - Y.Q @ (Y.Bm @ (x - v))

    def lift(s, R, y):
        """scaled fluxes of least energy with the leaf sums of the part fluxes y"""
        b = (s.Y.Inc @ y)[R.keep]
        return R.g[:, None] * (R.I.T @ (R.sp_[:, None] * R.f.solve(R.sp_[:, None] * b)))

    def rest(s, f):
        Y, R = s.Y, s.R
        f = f - Y.Bmt @ (Y.Qt @ f)
        g = R.sd[:, None] * (R.Ct @ f)
        q = R.sp_[:, None] * R.f.solve(R.sp_[:, None] * (R.I @ (R.g[:, None] * (g / R.sd[:, None] * R.sd[:, None]))))
        z = np.zeros((Y.nl, f.shape[1]))
        z[R.keep] = q
        return f - R.Ft @ (R.Inct @ z)

    def __call__(s, r):
        z = s.Et @ s.rest(r)
        n, m = s.n, r.shape[1]
        z = s.f.solve(z.reshape(n, 3 * m)).reshape(3 * n, m)
        return s.back(s.E @ z)

    def bytes(s):
        return s.R.bytes() + int(s.C.nnz * 12 + 12 * (s.fill - s.R.fill))


class Joint(Tents):
    """the same tents and carriers solved together: least energy with leaf sums zero, one sparse symmetric indefinite factor"""

    def __init__(s, Y, fo):
        super().__init__(Y, fo)
        H = sp.hstack([s.E, s.R.C]).tocsr()
        H = (H - Y.Q @ (Y.Bm @ H)).tocsr()
        DH = (Y.sparse_root() @ H).tocsr()
        d = 1 / np.sqrt(np.asarray(DH.multiply(DH).sum(0)).ravel())
        s.H = (H @ sp.diags(d)).tocsr()
        DH = (DH @ sp.diags(d)).tocsr()
        G = (DH.T @ DH).tocsc()
        S = (Y.Inc @ (Y.F @ s.H)).tocsr()[s.R.keep]
        S = (sp.diags(1 / np.sqrt(np.asarray(S.multiply(S).sum(1)).ravel())) @ S).tocsr()
        S.data[abs(S.data) < 1e-14] = 0
        S.eliminate_zeros()
        m = S.shape[0]
        s.f2 = sl.splu(sp.bmat([[G, S.T], [S, sp.csr_matrix((m, m))]]).tocsc(), permc_spec='MMD_AT_PLUS_A')
        s.m, s.Ht = m, s.H.T.tocsr()
        s.fill = int(s.f2.L.nnz)
        s.parts['joint'] = s.fill

    def __call__(s, r):
        b = s.Ht @ r
        return s.H @ s.f2.solve(np.concatenate([b, np.zeros((s.m, b.shape[1]))]))[:b.shape[0]]

    def bytes(s):
        return int(12 * (s.C.nnz + s.R.C.nnz + s.fill))
