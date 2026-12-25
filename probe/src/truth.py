"""truth.py: a direct solve of the stored leaf system. Functions of one group in directions of unit energy; rows = signed flow through each cut of a widest spanning tree (one row a cut, so a closed room keeps its own balance) and the leaf moments,
each row at its own size; one symmetric indefinite factor with matching; refined with 80-bit residuals, corrections combined to least residual."""
import numpy as np, scipy.sparse as sp
LD = np.longdouble


def mul(A, x):
    out = np.zeros((A.shape[0], x.shape[1]), LD)
    ne = np.flatnonzero(np.diff(A.indptr))
    if len(ne):
        out[ne] = np.add.reduceat(A.data.astype(LD)[:, None] * x[A.indices], A.indptr[ne], axis=0)
    return out


nm = lambda x: np.sqrt((x**2).sum(0)).astype(float)


def tree(a, b, w, nl):
    """widest spanning tree of the parts a -> b; row k: which parts cross the cut made by tree part k, signed. Also the number of joined sets"""
    up = np.arange(nl)

    def f(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    adj, T = [[] for _ in range(nl)], []
    for p in np.argsort(-w, kind='stable'):
        i, j = f(a[p]), f(b[p])
        if i != j:
            up[i] = j
            adj[a[p]].append((b[p], p))
            adj[b[p]].append((a[p], p))
            T.append(p)
    side = np.full(nl, -1)
    first, last, seq, par = np.zeros(nl, int), np.zeros(nl, int), 0, {}
    sets = 0
    for r in range(nl):
        if side[r] >= 0:
            continue
        sets += 1
        side[r] = 0
        st = [(r, 0)]
        while st:
            i, e = st.pop()
            if e:
                last[i] = seq
                continue
            first[i] = seq
            seq += 1
            st.append((i, 1))
            for j, p in adj[i]:
                if side[j] < 0:
                    side[j] = 0
                    par[p] = j
                    st.append((j, 0))
    R, C, V = [], [], []
    for k, p in enumerate(T):
        j = par[p]
        ina, inb = (first[a] >= first[j]) & (first[a] < last[j]), (first[b] >= first[j]) & (first[b] < last[j])
        s = ina.astype(int) - inb.astype(int)
        q = np.flatnonzero(s)
        R.append(np.full(len(q), k)), C.append(q), V.append(s[q])
    return sp.csr_matrix((np.concatenate(V).astype(float), (np.concatenate(R), np.concatenate(C))), (len(T), len(a))), sets


class Truth:
    def __init__(s, Y, A, drop=None):
        s.Y, s.A = Y, A
        sg = Y.sg > 0
        a, b = np.where(sg, Y.pi[:, 0], Y.pi[:, 1]), np.where(sg, Y.pi[:, 1], Y.pi[:, 0])
        cap = np.sqrt(np.asarray(Y.F.multiply(Y.F).multiply(1 / Y.kd).sum(1)).ravel())
        s.W, s.sets = tree(a, b, cap, Y.nl)
        s.rowcap = np.sqrt(np.asarray((s.W @ Y.F).multiply(s.W @ Y.F).multiply(1 / Y.kd).sum(1)).ravel())
        if drop is not None:
            s.W = s.W[np.setdiff1d(np.arange(s.W.shape[0]), drop)]
        s.C = sp.vstack([(s.W @ Y.F).tocsr(), Y.Bm]).tocsr()
        s.q = 1 / np.sqrt(np.asarray(s.C.multiply(s.C).multiply(1 / Y.kd).sum(1)).ravel())
        # directions of unit energy, group by group
        Ac = A.tocsc()
        I, J, V = [], [], []
        s.least = 1.
        for j, g in enumerate(Y.sp.g):
            d = np.arange(3 * Y.sp.off[j], 3 * Y.sp.off[j + 1])
            M = Ac[:, d]
            M = M[np.unique(M.indices)].toarray()
            c = np.linalg.norm(M, axis=0)
            _, e, Vt = np.linalg.svd(np.linalg.qr(M / c, mode='r'))
            s.least = min(s.least, e[-1] / e[0])
            I.append(np.repeat(d, len(d))), J.append(np.tile(d, len(d))), V.append(((Vt.T / e) / c[:, None]).ravel())
        s.T = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (Y.n, Y.n))
        s.At, s.Tt, s.Ct = A.T.tocsr(), s.T.T.tocsr(), s.C.T.tocsr()

    def rowsize(s, x):
        """each row's miss at its own size over the field's energy: the worst"""
        return np.abs((s.q[:, None] * mul(s.C, x.astype(LD))).astype(float)).max(0) / nm(mul(s.A, x.astype(LD)))

    def solve(s, F, rounds=40, moments=True):
        """moments False: s.T spans functions that meet the leaf moments already; only the cuts are rows"""
        from pypardiso import PyPardisoSolver
        if not moments:
            s.C, s.q = s.C[:s.W.shape[0]], s.q[:s.W.shape[0]]
            s.Ct = s.C.T.tocsr()
        Az, Cz = (s.A @ s.T).tocsr(), (sp.diags(s.q) @ s.C @ s.T).tocsr()
        z = 1 / np.sqrt(np.asarray(Cz.multiply(Cz).sum(1)).ravel())
        Cz = (sp.diags(z) @ Cz).tocsr()
        q = (z * s.q)[:, None]
        n, m = Cz.shape[1], Cz.shape[0]
        K = sp.bmat([[Az.T @ Az, Cz.T], [Cz, None]]).tocsr()
        U = sp.triu(K).tocsr() + sp.identity(n + m)                 # the diagonal must be stored, zeros too
        U = U.tocsr()
        U.sort_indices()
        i = U.indptr[:-1]
        assert (U.indices[i] == np.arange(n + m)).all()
        U.data[i] = K.diagonal()
        ps = PyPardisoSolver(mtype=-2)
        for a, b in {1: 1, 2: 2, 8: 2, 10: 10, 11: 1, 13: 1}.items():
            ps.set_iparm(a, b)
        ps.factorize(U)
        ps.set_phase(33)
        u, l, h, Z = np.zeros((s.T.shape[0], F.shape[1]), LD), np.zeros((m, F.shape[1]), LD), [], []
        nr = lambda x: np.linalg.norm(x, axis=0)
        for it in range(rounds):
            r = np.vstack([mul(s.Tt, F - mul(s.At, mul(s.A, u)) - mul(s.Ct, q * l)).astype(float), (-q * mul(s.C, u)).astype(float)])
            x = ps._call_pardiso(U, np.asfortranarray(r)).reshape(r.shape)
            p = K @ x
            for _ in range(2):
                for y_, p_ in Z:
                    c = (p_ * p).sum(0)
                    p, x = p - p_ * c, x - y_ * c
            t = nr(p)
            t = np.where(t > 0, t, 1)
            Z = (Z + [(x / t, p / t)])[-12:]
            x, w = 0 * x, r
            for y_, p_ in Z:
                c = (p_ * w).sum(0)
                x, w = x + y_ * c, w - p_ * c
            du = mul(s.T, x[:n].astype(LD))
            u, l = u + du, l + x[n:]
            h.append((nm(mul(s.A, du)) / np.maximum(nm(mul(s.A, u)), 1e-300)).tolist())
            if not np.isfinite(max(h[-1])) or max(h[-1]) < 1e-16 or it > 12 and max(h[-1]) > .5 * min(max(y) for y in h[:-8]):
                break
        ps.free_memory(everything=True)
        return u, dict(last=h[-1], its=len(h))
