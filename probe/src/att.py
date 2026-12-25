"""att.py: a 2-D test model, written from nothing, for a penalty multigrid cycle used as a preconditioner with a global row map.
Geometry: N x N unit cells, each holding 0, 1 or 2 fluid boxes (ax, bx, ay, by) in cell coordinates. A piece = a box.
Field: Q2, two components, zero on the outer boundary. Energy: Dirichlet form over the boxes (mode 'cut') or over whole
cells (mode 'full'), plus sigma x mass. One row a piece: the net flux through the wet parts of its faces (the overlap of two
boxes that touch a common cell face), weight 4 (s - a)(b - s) (capacity l^3) or 1 (capacity l).
Rows are scaled so that diag(B M^-1 B') = 1 with M = diag(K)."""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spl

GX, GW = np.polynomial.legendre.leggauss(6)


def shp(s):
    return np.array([(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)])


def dshp(s):
    return np.array([4 * s - 3, 4 - 8 * s, 4 * s - 1])


def int1(a, b):
    x, w = a + (b - a) * (GX + 1) / 2, GW * (b - a) / 2
    M = sum(wi * np.outer(shp(xi), shp(xi)) for xi, wi in zip(x, w))
    S = sum(wi * np.outer(dshp(xi), dshp(xi)) for xi, wi in zip(x, w))
    return M, S


def face_fn(a, b, flat):
    s = a + (b - a) * (GX + 1) / 2
    wt = np.ones_like(s) if flat else 4 * (s - a) * (b - s)
    return (shp(s) * wt * GW * (b - a) / 2).sum(1)


def dof(n, p, q, c):
    return 2 * ((p - 1) * (2 * n - 1) + (q - 1)) + c


def interp(nc):
    I1 = np.zeros((4 * nc + 1, 2 * nc + 1))
    for e in range(nc):
        for k in range(5):
            I1[4 * e + k, 2 * e:2 * e + 3] = shp(k / 4)
    I1 = sp.csr_matrix(I1[1:-1, 1:-1])
    return sp.kron(sp.kron(I1, I1), sp.identity(2)).tocsr()


class Model:
    def __init__(s, n, boxes, energy='cut', sigma=0.0, flat=False, hang=()):
        s.n = n
        nd = 2 * (2 * n - 1)**2
        ri, ci, vv = [], [], []
        s.pieces = []
        pid = {}
        for i in range(n):
            for j in range(n):
                bl = boxes.get((i, j), [])
                for k, bx in enumerate(bl):
                    pid[i, j, k] = len(s.pieces)
                    s.pieces.append((i, j, bx))
                for bx in (bl if energy == 'cut' else [(0.0, 1.0, 0.0, 1.0)]):
                    Mx, Sx = int1(bx[0], bx[1])
                    My, Sy = int1(bx[2], bx[3])
                    Ke = np.kron(Sx, My) + np.kron(Mx, Sy) + sigma * np.kron(Mx, My)
                    nodes = [(2 * i + a, 2 * j + b) for a in range(3) for b in range(3)]
                    ok = [x for x, (p, q) in enumerate(nodes) if 0 < p < 2 * n and 0 < q < 2 * n]
                    for c in (0, 1):
                        d = np.array([dof(n, *nodes[x], c) for x in ok])
                        ri.append(np.repeat(d, len(d))), ci.append(np.tile(d, len(d))), vv.append(Ke[np.ix_(ok, ok)].ravel())
        K = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(nd, nd))
        # wet parts
        s.edges, fr, fc, fv = [], [], [], []
        for i in range(n):
            for j in range(n):
                for o, (i2, j2) in (('v', (i + 1, j)), ('h', (i, j + 1))):
                    if i2 >= n or j2 >= n:
                        continue
                    for k, b1 in enumerate(boxes.get((i, j), [])):
                        for k2, b2 in enumerate(boxes.get((i2, j2), [])):
                            if o == 'v':
                                if not (b1[1] == 1.0 and b2[0] == 0.0):
                                    continue
                                a, b = max(b1[2], b2[2]), min(b1[3], b2[3])
                            else:
                                if not (b1[3] == 1.0 and b2[2] == 0.0):
                                    continue
                                a, b = max(b1[0], b2[0]), min(b1[1], b2[1])
                            if b <= a:
                                continue
                            cf = face_fn(a, b, flat)
                            for kk in range(3):
                                p, q = (2 * i + 2, 2 * j + kk) if o == 'v' else (2 * i + kk, 2 * j + 2)
                                if 0 < p < 2 * n and 0 < q < 2 * n:
                                    fr.append(len(s.edges)), fc.append(dof(n, p, q, 0 if o == 'v' else 1)), fv.append(cf[kk])
                            s.edges.append((pid[i, j, k], pid[i2, j2, k2], o, i, j, a, b))
        Fm = sp.csr_matrix((fv, (fr, fc)), shape=(len(s.edges), nd))
        if len(hang):                                    # a hanging-face rule: listed nodes are slaved to others, dofs = C free
            Cm = sp.identity(nd, format='lil')
            for d, comb in hang:
                Cm[d, d] = 0.0
                for d2, w in comb:
                    Cm[d, d2] = w
            Cm = Cm.tocsr()
            K = (Cm.T @ K @ Cm).tocsr()
            Fm = (Fm @ Cm).tocsr()
        dg = K.diagonal()
        s.act = np.where(dg > 0)[0]
        s.K = K[s.act][:, s.act].tocsr()
        s.mi = 1 / np.sqrt(s.K.diagonal())
        s.F = Fm[:, s.act].tocsr()                       # face functionals, raw
        m = len(s.pieces)
        ne = len(s.edges)
        e0, e1 = np.array([e[0] for e in s.edges], int), np.array([e[1] for e in s.edges], int)
        s.D = sp.csr_matrix((np.r_[np.ones(ne), -np.ones(ne)], (np.r_[e0, e1], np.r_[np.arange(ne), np.arange(ne)])), shape=(m, ne))
        Braw = (s.D @ s.F).tocsr()
        s.sc = np.sqrt(np.asarray(Braw.multiply(s.mi).power(2).sum(1)).ravel())
        s.zero_rows = np.where(s.sc == 0)[0]
        s.sc[s.sc == 0] = 1.0
        s.B = (sp.diags(1 / s.sc) @ Braw).tocsr()
        # joined sets
        lab = list(range(m))

        def find(x):
            while lab[x] != x:
                lab[x] = lab[lab[x]]
                x = lab[x]
            return x
        for ed in s.edges:
            lab[find(ed[0])] = find(ed[1])
        roots = sorted({find(x) for x in range(m)})
        s.setof = np.array([roots.index(find(x)) for x in range(m)])
        s.nsets = len(roots)
        t0 = np.zeros((s.nsets, m))
        t0[s.setof, np.arange(m)] = s.sc
        s.t0 = t0 / np.linalg.norm(t0, axis=1)[:, None]

    def pj(s, v):
        return v - s.t0.T @ (s.t0 @ v)

    def cuts(s):
        """fundamental cuts of a largest-capacity spanning forest: rows = sums of face functionals crossing each cut."""
        Fd = s.F.toarray() if sp.issparse(s.F) else s.F
        cap = ((Fd * s.mi)**2).sum(1)
        m = len(s.pieces)
        lab = list(range(m))

        def find(x):
            while lab[x] != x:
                lab[x] = lab[lab[x]]
                x = lab[x]
            return x
        tree = []
        for e in np.argsort(-cap, kind='stable'):
            a, b = find(s.edges[e][0]), find(s.edges[e][1])
            if a != b:
                lab[a] = b
                tree.append(int(e))
        adj = {}
        for e in tree:
            adj.setdefault(s.edges[e][0], []).append((s.edges[e][1], e))
            adj.setdefault(s.edges[e][1], []).append((s.edges[e][0], e))
        N = np.zeros((len(tree), len(s.edges)))
        for k, e in enumerate(tree):
            side = np.zeros(m, bool)
            st = [s.edges[e][0]]
            side[st[0]] = True
            while st:
                for y, e2 in adj.get(st.pop(), ()):
                    if e2 != e and not side[y]:
                        side[y] = True
                        st.append(y)
            for e2, ed in enumerate(s.edges):
                if side[ed[0]] != side[ed[1]]:
                    N[k, e2] = 1.0 if side[ed[0]] else -1.0
        return N, tree


class RowMap:
    """least M-norm field meeting rows Bc u = v, by one Householder QR with the rank given by counting (no pivoting, no cut)."""

    def __init__(s, Bc, mi):
        s.Bc, s.mi = Bc, mi
        m = Bc.shape[0]
        Qh, R = np.linalg.qr((Bc * mi).T, mode='reduced')
        s.Qh, s.R = Qh, R
        d = np.abs(np.diag(R))
        s.least = float(d.min() / d.max()) if m else 1.0
        s.zero = bool((d == 0).any())

    def lift(s, v):
        return s.mi * (s.Qh @ sla.solve_triangular(s.R, v, trans='T', check_finite=False))

    def liftT(s, r):
        return sla.solve_triangular(s.R, s.Qh.T @ (s.mi * r), check_finite=False)

    def null(s):
        Q = np.linalg.qr((s.Bc * s.mi).T, mode='complete')[0]
        return s.mi[:, None] * Q[:, s.Bc.shape[0]:]


class GraphMap:
    """the same map by a sparse factor of S = B M^-1 B' with one anchor a joined set (the row of largest raw scale)."""

    def __init__(s, md):
        B = sp.csr_matrix(md.B)
        s.Bs, s.mi, s.md = B, md.mi, md
        S = (B.multiply(md.mi**2) @ B.T).tocsc()
        anchors = [int(np.where(md.setof == k)[0][np.argmax(md.sc[md.setof == k])]) for k in range(md.nsets)]
        s.keep = np.setdiff1d(np.arange(B.shape[0]), anchors)
        s.lu = spl.splu(S[s.keep][:, s.keep].tocsc())
        s.least = float('nan')

    def lift(s, v):
        lam = np.zeros(s.Bs.shape[0])
        lam[s.keep] = s.lu.solve(s.md.pj(v)[s.keep])
        return s.mi**2 * (s.Bs.T @ lam)

    def liftT(s, r):
        lam = np.zeros(s.Bs.shape[0])
        lam[s.keep] = s.lu.solve((s.Bs @ (s.mi**2 * r))[s.keep])
        return s.md.pj(lam)


class PG:
    """multigrid cycle for Kr = K + r B'B: vertex patches (whole solves by Cholesky), plain Q2 interpolation, last level 2 x 2."""

    def __init__(s, md, r, dtype=np.float64):
        n = md.n
        B = sp.csr_matrix(md.B)
        Kr = (md.K + r * (B.T @ B)).tocsr()
        act = md.act
        s.lev = []
        s.fail = 0
        s.cond = 0.0
        lvl = -1
        while True:
            lvl += 1
            s.lvl = lvl
            full2red = -np.ones(2 * (2 * n - 1)**2, int)
            full2red[act] = np.arange(len(act))
            if n == 2:
                A = Kr.toarray()
                s.last = s.factor(A, dtype)
                s.lev.append((Kr, None, None))
                break
            pl = []
            Kc = Kr.tocsr()
            for I in range(1, n):
                for J in range(1, n):
                    C = np.array([dof(n, p, q, c) for p in (2 * I - 1, 2 * I, 2 * I + 1) for q in (2 * J - 1, 2 * J, 2 * J + 1) for c in (0, 1)])
                    C = full2red[C]
                    C = C[C >= 0]
                    if not len(C):
                        continue
                    rows = Kc[C]
                    cols = np.unique(rows.indices)
                    Kd = rows[:, cols].toarray()
                    A = Kd[:, np.searchsorted(cols, C)]
                    pl.append((C, s.factor(A, dtype), cols, Kd))
            E = interp(n // 2)[act]
            actc = np.unique(E.indices) if E.nnz else np.array([], int)
            nzc = np.where(np.diff(E.tocsc().indptr) > 0)[0]
            E = E[:, nzc].tocsr()
            s.lev.append((Kr, pl, E))
            Kr = (E.T @ Kr @ E).tocsr()
            act, n = nzc, n // 2

    def factor(s, A, dtype):
        d = 1 / np.sqrt(np.diag(A))
        As = A * np.outer(d, d)
        try:
            L = np.linalg.cholesky(As.astype(dtype))
        except np.linalg.LinAlgError:
            s.fail += 1
            raise np.linalg.LinAlgError('not positive definite, level %d, size %d' % (s.lvl, len(A)))
        s.cond = max(s.cond, float(np.linalg.cond(As)))
        return d, L

    @staticmethod
    def fsolve(f, b):
        d, L = f
        y = sla.solve_triangular(L, (d * b).astype(L.dtype), lower=True, check_finite=False)
        return d * sla.solve_triangular(L, y, lower=True, trans='T', check_finite=False).astype(np.float64)

    def cycle(s, b, i=0):
        Kr, pl, E = s.lev[i]
        if pl is None:
            return s.fsolve(s.last, b)
        x = np.zeros_like(b)
        for C, f, cols, Kd in pl:
            x[C] += s.fsolve(f, b[C] - Kd @ x[cols])
        x += E @ s.cycle(E.T @ (b - Kr @ x), i + 1)
        for C, f, cols, Kd in pl[::-1]:
            x[C] += s.fsolve(f, b[C] - Kd @ x[cols])
        return x


def loop(K, B, g, F, U, mult, cyc, Ud=None, pj=lambda v: v, limit=100, stop=1e-10):
    """the outer loop: one direction a step, K-orthogonal to the last one, residual recomputed; rows are those of B."""
    fn = float(np.sqrt((F**2).sum() + (g**2).sum()))
    eU = float(np.sqrt(Ud @ (K @ Ud))) if Ud is not None else 1.0
    aB = abs(B)
    q = Kq = None
    H = []
    for k in range(limit + 1):
        rr = F - K @ U
        rr = rr - B.T @ mult(rr)
        gq = pj(g - B @ U)
        h = dict(whole=float(np.sqrt((rr**2).sum() + (gq**2).sum())) / fn,
                 rows=float(np.abs(gq).max() / (aB @ np.abs(U) + np.abs(g)).max()))
        if Ud is not None:
            e = U - Ud
            h['energy'] = float(np.sqrt(abs(e @ (K @ e)))) / eU
        H.append(h)
        if not np.isfinite(h['whole']) or h['whole'] < stop or k == limit:
            break
        z = cyc(rr)
        Kz = K @ z
        if q is not None:
            for _ in range(2):
                a = Kq @ z
                z, Kz = z - a * q, Kz - a * Kq
        sq = z @ Kz
        if not sq > 0:
            h['broke'] = 1
            break
        sq = np.sqrt(sq)
        q, Kq = z / sq, Kz / sq
        U = U + q * (q @ rr)
    return H, U


def summary(H):
    st = next((k for k, h in enumerate(H) if h['whole'] < 1e-8), None)
    o = dict(steps=st, run=len(H) - 1, steps10=next((k for k, h in enumerate(H) if h['whole'] < 1e-10), None), rows_worst=max(h['rows'] for h in H), rows_end=H[-1]['rows'], whole_end=H[-1]['whole'],
             broke=int('broke' in H[-1]))
    if 'energy' in H[0]:
        o.update(err_end=H[-1]['energy'], err_stop=(H[st]['energy'] if st is not None else None), err0=H[0]['energy'])
    return o
