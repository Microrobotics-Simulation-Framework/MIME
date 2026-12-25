"""2-D model of a constrained energy problem with weak flux rows, a tree of local row-restoring maps, and a symmetric cycle.
Q2 vector field on N x N unit cells (zero on the outer boundary), energy = Dirichlet form. One row a cell: its net flux through
the wet parts [a, b] of its faces, weighted by 4 (s - a)(b - s), so a short wet part of length l carries flux like l^3.
Levels by 2 x 2 merges; rows restored inside a merge by its inside functions; patches = the four cells at a vertex."""
import numpy as np

KCUT, RTOL = 1e-10, 1e-10
GX, GW = np.polynomial.legendre.leggauss(6)


def shp(s):
    return np.array([(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)])


def dshp(s):
    return np.array([4 * s - 3, 4 - 8 * s, 4 * s - 1])


def stiff1():
    x, w = (GX + 1) / 2, GW / 2
    M = sum(wi * np.outer(shp(xi), shp(xi)) for xi, wi in zip(x, w))
    S = sum(wi * np.outer(dshp(xi), dshp(xi)) for xi, wi in zip(x, w))
    return M, S


def face_coef(a, b):
    s = a + (b - a) * (GX + 1) / 2
    return (shp(s) * (4 * (s - a) * (b - s)) * GW * (b - a) / 2).sum(1)


class Mesh:
    """interior Q2 nodes of an n x n grid, two components each."""

    def __init__(s, n):
        s.n, s.m = n, 2 * n - 1
        s.nd = 2 * s.m * s.m

    def dof(s, p, q, c):
        return 2 * ((p - 1) * s.m + (q - 1)) + c

    def cell_fns(s, i, j):
        return np.array([s.dof(p, q, c) for p in range(2 * i, 2 * i + 3) for q in range(2 * j, 2 * j + 3)
                         if 0 < p < 2 * s.n and 0 < q < 2 * s.n for c in (0, 1)])

    def inside(s, cells):
        cs = set(cells)
        out = []
        for p in range(1, 2 * s.n):
            for q in range(1, 2 * s.n):
                ci = {(p - 1) // 2, p // 2} if p % 2 == 0 else {p // 2}
                cj = {(q - 1) // 2, q // 2} if q % 2 == 0 else {q // 2}
                if all((i, j) in cs for i in ci for j in cj):
                    out += [s.dof(p, q, 0), s.dof(p, q, 1)]
        return np.array(out, int)


def interp(nc):
    """Q2 interpolation from the grid of nc cells to the grid of 2 nc cells, interior nodes, both components."""
    I1 = np.zeros((4 * nc + 1, 2 * nc + 1))
    for e in range(nc):
        for k in range(5):
            I1[4 * e + k, 2 * e:2 * e + 3] = shp(k / 4)
    I1 = I1[1:-1, 1:-1]
    return np.kron(np.kron(I1, I1), np.eye(2))


def assemble(n, wet, normalise=True):
    """wet[('v', i, j)] = (a, b): the face between cells (i, j) and (i + 1, j); ('h', i, j): between (i, j) and (i, j + 1)."""
    ms = Mesh(n)
    M1, S1 = stiff1()
    Ke = np.kron(S1, M1) + np.kron(M1, S1)
    K = np.zeros((ms.nd, ms.nd))
    for i in range(n):
        for j in range(n):
            nodes = [(2 * i + a, 2 * j + b) for a in range(3) for b in range(3)]
            for x, (p, q) in enumerate(nodes):
                if not (0 < p < 2 * n and 0 < q < 2 * n):
                    continue
                for y, (r, t) in enumerate(nodes):
                    if 0 < r < 2 * n and 0 < t < 2 * n:
                        for c in (0, 1):
                            K[ms.dof(p, q, c), ms.dof(r, t, c)] += Ke[x, y]
    B = np.zeros((n * n, ms.nd))
    edges = []
    for (o, i, j), (a, b) in wet.items():
        if b <= a:
            continue
        cf = face_coef(a, b)
        c1, c2 = i * n + j, ((i + 1) * n + j if o == 'v' else i * n + j + 1)
        edges.append((c1, c2))
        for k in range(3):
            p, q = (2 * i + 2, 2 * j + k) if o == 'v' else (2 * i + k, 2 * j + 2)
            if 0 < p < 2 * n and 0 < q < 2 * n:
                d = ms.dof(p, q, 0 if o == 'v' else 1)
                B[c1, d] += cf[k]
                B[c2, d] -= cf[k]
    sc = np.linalg.norm(B, axis=1)
    assert (sc > 0).all()
    return ms, K, (B / sc[:, None] if normalise else B), sc, edges


class Level:
    def __init__(s, ms, K, G, crow, wt, edges):
        s.ms, s.K, s.G, s.crow, s.wt = ms, K, G, crow, wt
        s.adj = {}
        for i, j in edges:
            s.adj.setdefault(i, set()).add(j)
            s.adj.setdefault(j, set()).add(i)
        s.edges = edges

    def closing(s, rows):
        where = {r: i for i, r in enumerate(rows)}
        seen, T, sets = set(), [], []
        for r in rows:
            if r in seen:
                continue
            comp, st = [r], [r]
            seen.add(r)
            while st:
                for j in s.adj.get(st.pop(), ()):
                    if j in where and j not in seen:
                        seen.add(j), comp.append(j), st.append(j)
            v = np.zeros(len(rows), s.wt.dtype)
            for j in comp:
                v[where[j]] = np.sqrt(s.wt[j])
            T.append(v / np.linalg.norm(v))
            sets.append(sorted(comp))
        return np.array(T).reshape(len(T), len(rows)), sets

    def local(s, C, rows, t, restore=False):
        Kc = s.K[np.ix_(C, C)]
        c = 1 / np.sqrt(np.diag(Kc))
        w, V = np.linalg.eigh(Kc * np.outer(c, c))
        keep = w > KCUT**2 * w[-1]
        F = c[:, None] * (V[:, keep] / np.sqrt(w[keep]))
        Q = np.linalg.svd(t)[2][len(t):]
        info = dict(rk=0, least=1.0, amp=0.0)
        if len(Q) == 0:
            return F, np.zeros((len(C), len(rows))), info
        U, sv, Vm = np.linalg.svd((Q @ s.G[np.ix_(rows, C)]) @ F)
        rk = int((sv > RTOL * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
        info.update(rk=rk, short=len(Q) - rk, least=float(sv[rk - 1] / sv[0]) if rk else 0.0, amp=float(1 / sv[rk - 1]) if rk else 0.0)
        Y = F @ Vm[rk:].T
        T = F @ (Vm[:rk].T / sv[:rk]) @ (U[:, :rk].T @ Q) if restore else None
        return Y, T, info


class Solver:
    def __init__(s, n, wet):
        ms, K, B, s.rowscale, edges = assemble(n, wet)
        s.B, s.K0 = B, K
        l = Level(ms, K, B, [[i] for i in range(n * n)], s.rowscale**2, edges)
        s.lv, s.P, s.Tt, s.R, s.patch = [l], [], [], [], []
        s.stat = dict(amp=0.0, short=0, least=1.0, pamp=0.0)
        while l.ms.n > 2:
            s.patch.append(s.patches(l))
            l = s.merge(l)
            s.lv.append(l)
        rows = list(range(l.G.shape[0]))
        t, sets = l.closing(rows)
        Y, s.T0, info = l.local(np.arange(l.ms.nd), rows, t, True)
        s.note(info)
        s.Y0 = Y
        t0, s.sets = s.lv[0].closing(list(range(n * n)))
        s.t0 = t0

    def note(s, info):
        s.stat['amp'] = max(s.stat['amp'], info['amp'])
        s.stat['short'] += info.get('short', 0)
        if info['rk']:
            s.stat['least'] = min(s.stat['least'], info['least'])

    def pj(s, v):
        return v - s.t0.T @ (s.t0 @ v)

    def patches(s, l):
        n, out = l.ms.n, []
        for i in range(n - 1):
            for j in range(n - 1):
                cells = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
                C = l.ms.inside(cells)
                rows = [r for a, b in cells for r in l.crow[a * n + b]]
                t, _ = l.closing(rows)
                Y, _, info = l.local(C, rows, t)
                if Y.shape[1]:
                    out.append((C, Y))
        return out

    def merge(s, f):
        n = f.ms.n
        nc = n // 2
        cm = Mesh(nc)
        E3 = interp(nc)
        nfr = f.G.shape[0]
        Tt = np.zeros((f.ms.nd, nfr), f.G.dtype)
        Rr, crow, wt, rowof = [], [], [], np.full(nfr, -1)
        for I in range(nc):
            for J in range(nc):
                cells = [(2 * I + a, 2 * J + b) for a in (0, 1) for b in (0, 1)]
                rows = [r for a, b in cells for r in f.crow[a * n + b]]
                t, sets = f.closing(rows)
                if len(rows) > len(t):
                    C = f.ms.inside(cells)
                    _, T, info = f.local(C, rows, t, True)
                    s.note(info)
                    Tt[np.ix_(C, rows)] = T
                cr = []
                for i in range(len(t)):
                    v = np.zeros(nfr, f.G.dtype)
                    v[rows] = t[i]
                    cr.append(len(Rr))
                    for r in sets[i]:
                        rowof[r] = len(Rr)
                    Rr.append(v)
                    wt.append(sum(f.wt[r] for r in sets[i]))
                crow.append(cr)
        R = np.array(Rr)
        P = E3 - Tt @ (f.G @ E3)
        edges = sorted({(min(rowof[i], rowof[j]), max(rowof[i], rowof[j])) for i, j in f.edges if rowof[i] != rowof[j]})
        s.P.append(P), s.Tt.append(Tt), s.R.append(R)
        return Level(cm, P.T @ f.K @ P, R @ f.G @ P, crow, np.array(wt), edges)

    def maps(s, dt=np.float64, bits=None):
        """the stored maps in the loop's number type; bits: every stored entry rounded to that many bits first."""
        def cv(M):
            M = np.asarray(M, np.float64)
            if bits:
                m, e = np.frexp(M)
                M = np.ldexp(np.round(np.ldexp(m, bits)), e - bits)
            return M.astype(dt)
        return Maps(s, cv)


class Maps:
    def __init__(m, s, cv):
        m.K = [l.K.astype(cv(np.zeros(1)).dtype) for l in s.lv]
        m.G = [l.G.astype(m.K[0].dtype) for l in s.lv]
        m.P, m.Tt, m.T0, m.Y0 = [cv(P) for P in s.P], [cv(T) for T in s.Tt], cv(s.T0), cv(s.Y0)
        m.R = [R.astype(m.K[0].dtype) for R in s.R]
        m.patch = [[(C, cv(Y), m.K[i][C]) for C, Y in pl] for i, pl in enumerate(s.patch)]
        m.t0 = s.t0.astype(m.K[0].dtype)
        m.B = m.G[0]

    def pj(m, v):
        return v - m.t0.T @ (m.t0 @ v)

    def tree(m, g):
        r, xs = g, []
        for G, T, R in zip(m.G, m.Tt, m.R):
            x = T @ r
            xs.append(x)
            r = R @ (r - G @ x)
        x = m.T0 @ r
        for P, xl in zip(m.P[::-1], xs[::-1]):
            x = P @ x + xl
        return x

    def treeT(m, f):
        x, ys = f, []
        for T, P in zip(m.Tt, m.P):
            ys.append(T.T @ x)
            x = P.T @ x
        p = m.T0.T @ x
        for G, T, R, y in zip(m.G[-2::-1], m.Tt[::-1], m.R[::-1], ys[::-1]):
            p = R.T @ p
            p = p - T.T @ (G.T @ p) + y
        return p

    def start(m, g):
        x = m.tree(g)
        return x + m.tree(g - m.pj(m.B @ x))

    def cycle(m, b, i=0):
        if i == len(m.K) - 1:
            return m.Y0 @ (m.Y0.T @ b)
        x = np.zeros_like(b)
        for C, Y, KC in m.patch[i]:
            x[C] += Y @ (Y.T @ (b[C] - KC @ x))
        x += m.P[i] @ m.cycle(m.P[i].T @ (b - m.K[i] @ x), i + 1)
        for C, Y, KC in m.patch[i][::-1]:
            x[C] += Y @ (Y.T @ (b[C] - KC @ x))
        return x
