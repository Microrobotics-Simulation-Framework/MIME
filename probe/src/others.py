"""Other solvers on the same leaf system, levels, transfers and patch supports: MINRES, multiplier CG, right GMRES. All columns run side by side, each its own Krylov space."""
import numpy as np
import scipy.linalg as sla
from levels import Solver
from loop import Sys, block_cg, RAUG

CUT = 1e-12


class AL:
    """symmetric cycle for K + r B'B: whole patch solves (no row condition) on the supports, transfers and coarse meshes of the given solver"""

    def __init__(s, sv, r):
        s.sv, s.r = sv, r
        s.lv, s.patch, s.cut = [], [], 0
        for i, l in enumerate(sv.lv):
            D = []
            pos = np.full(l.n, -1)
            for e, c in enumerate(l.cols):
                if r == 0:
                    D.append(l.D[e])
                    continue
                pos[c] = np.arange(len(c))
                g = np.zeros((len(l.crow[e]), len(c)))
                for k, q in enumerate(l.crow[e]):
                    a, b = l.G.indptr[q], l.G.indptr[q + 1]
                    p = pos[l.G.indices[a:b]]
                    v = l.G.data[a:b]
                    assert (p[v != 0] >= 0).all()
                    g[k, p[p >= 0]] = v[p >= 0]
                pos[c] = -1
                D.append(np.concatenate([np.sqrt(r) * g, l.D[e]]))
            q = _L(l, D)
            s.lv.append(q)
            out = []
            for C, _, parts in sv.patch[i]:
                A = np.zeros((sum(len(D[c]) for c, _, _ in parts), len(C)))
                o = 0
                for c, lc, pc in parts:
                    A[o:o + len(D[c]), pc] = D[c][:, lc]
                    o += len(D[c])
                w = np.linalg.norm(A, axis=0)
                w = 1 / np.where(w > 0, w, 1)
                R = np.linalg.qr(A * w, mode='r')
                _, sa, Vt = np.linalg.svd(R)
                k = sa > CUT * sa[0]
                s.cut += int((~k).sum())
                out.append((C, w[:, None] * (Vt[k].T / sa[k]), parts))
            s.patch.append(out)

    def cycle(s, b, i=0, post=True):
        l = s.lv[i]
        if i == len(s.lv) - 1:
            C, Y, _ = s.patch[i][0]
            return Y @ (Y.T @ b)
        x, y = np.zeros_like(b), np.zeros((l.off[-1], b.shape[1]))
        Solver.sweep(l, s.patch[i], b, x, y)
        x += s.sv.P[i] @ s.cycle(s.sv.P[i].T @ (b - l.Dty(y)), i + 1, post)
        if post:
            y = l.Dx(x)
            Solver.sweep(l, s.patch[i][::-1], b, x, y)
        return x

    def Kr(s, x):
        return s.lv[0].Dty(s.lv[0].Dx(x))

    def cost(s, post=True):
        """numbers read in one cycle, and bytes: patch factors as kept, as triangles, roots of all levels"""
        k = 2 if post else 1
        t = 0
        for i, l in enumerate(s.lv):
            Y = sum(q.size for _, q, _ in s.patch[i])
            if i == len(s.lv) - 1:
                t += 2 * Y
                continue
            D = sum(d.size for d in l.D)
            t += k * 2 * Y + k * 2 * sum(len(l.D[c]) * len(lc) for _, _, q in s.patch[i] for c, lc, _ in q) + (2 if post else 1) * D + 2 * s.sv.P[i].nnz
        return dict(cycle=t, patch=8 * sum(q.size for p in s.patch for _, q, _ in p), triangle=4 * sum(len(C) * (len(C) + 1) for p in s.patch for C, _, _ in p), leaf_roots=sum(d.size for d in s.lv[0].D))


class _L:
    def __init__(s, l, D):
        s.D, s.cols, s.n = D, l.cols, l.n
        s.off = np.cumsum([0] + [len(d) for d in D])

    def Dx(s, x):
        return np.concatenate([D @ x[c] for D, c in zip(s.D, s.cols)])

    def Dty(s, y):
        o = np.zeros((s.n,) + y.shape[1:])
        for i, (D, c) in enumerate(zip(s.D, s.cols)):
            o[c] += D.T @ y[s.off[i]:s.off[i + 1]]
        return o


dot = lambda a, b: (a[0] * b[0]).sum(0) + (a[1] * b[1]).sum(0)


def op(S, A):
    def f(v):
        return A.Kr(v[0]) + S.BT @ v[1], S.pj(S.B @ v[0])
    return f


def minres(S, A, F, G, see, limit, drop=1e-9):
    """block-diagonal preconditioner: the cycle, and (1 + r) on the rows; started again from the true residual each time its own estimate has fallen by drop"""
    r = A.r
    f = op(S, A)
    b = (F + r * (S.BT @ G), G)
    pre = lambda v: (A.cycle(v[0]), (1 + r) * S.pj(v[1]))
    U, p = np.zeros_like(F), np.zeros_like(G)
    n, rounds = 0, 0
    see(U, p)
    while n < limit:
        t = f((U, p))
        v = (b[0] - t[0], b[1] - t[1])
        rounds += 1
        z = pre(v)
        g = np.sqrt(np.maximum(dot(z, v), 0))
        eta, eta0 = g.copy(), g.copy()
        vo = wo = w = (0 * U, 0 * p)
        go = np.ones_like(g)
        so = sn = 0 * g
        co = c = 1 + 0 * g
        while n < limit:
            gi = np.where(g > 0, 1 / np.where(g > 0, g, 1), 0)
            z = (z[0] * gi, z[1] * gi)
            q = f(z)
            de = dot(q, z)
            vn = tuple(q[i] - v[i] * (de * gi) - vo[i] * (g / go) for i in (0, 1))
            zn = pre(vn)
            gn = np.sqrt(np.maximum(dot(zn, vn), 0))
            a0 = c * de - co * sn * g
            a1 = np.sqrt(a0**2 + gn**2)
            a2 = sn * de + co * c * g
            a3 = so * g
            a1 = np.where(a1 > 0, a1, 1)
            co, so, c, sn = c, sn, a0 / a1, gn / a1
            wn = tuple((z[i] - wo[i] * a3 - w[i] * a2) / a1 for i in (0, 1))
            U, p = U + wn[0] * (c * eta), p + wn[1] * (c * eta)
            eta = -sn * eta
            wo, w, vo, v, z, go, g = w, wn, v, vn, zn, g, gn
            n += 1
            if see(U, S.pj(p)):
                return U, p, dict(steps=n, rounds=rounds)
            if (abs(eta) < drop * eta0).all():
                break
    return U, p, dict(steps=n, rounds=rounds)


def gmres(S, A, F, G, see, limit, post=True, keep=60):
    """right, flexible; block-triangular preconditioner: rows first, then the cycle; residual norm: velocity rows over the root of the diagonal"""
    r = A.r
    f = op(S, A)
    b = (F + r * (S.BT @ G), G)
    dg = np.zeros(S.l.n)
    for D, c in zip(A.lv[0].D, A.lv[0].cols):
        np.add.at(dg, c, (D**2).sum(0))
    sc = 1 / np.sqrt(dg)[:, None]

    def pre(v):
        dp = -(1 + r) * S.pj(v[1])
        return A.cycle(v[0] / sc - S.BT @ dp, post=post), dp
    U, p = np.zeros_like(F), np.zeros_like(G)
    m, n, rounds = F.shape[1], 0, 0
    see(U, p)
    while n < limit:
        t = f((U, p))
        v = (sc * (b[0] - t[0]), b[1] - t[1])
        be = np.sqrt(dot(v, v))
        V, Z = [tuple(x / be for x in v)], []
        H = np.zeros((m, keep + 1, keep))
        rounds += 1
        U0, p0 = U, p
        for k in range(keep):
            z = pre(V[-1])
            Z.append(z)
            q = f(z)
            q = (sc * q[0], q[1])
            for _ in range(2):
                for i, vi in enumerate(V):
                    h = dot(vi, q)
                    H[:, i, k] += h
                    q = tuple(q[j] - vi[j] * h for j in (0, 1))
            h = np.sqrt(dot(q, q))
            H[:, k + 1, k] = h
            V.append(tuple(x / np.where(h > 0, h, 1) for x in q))
            y, lost = np.zeros((k + 1, m)), np.zeros(m)
            for j in range(m):
                e = np.zeros(k + 2)
                e[0] = be[j]
                y[:, j], _, _, _ = np.linalg.lstsq(H[j, :k + 2, :k + 1], e, rcond=None)
                lost[j] = np.linalg.norm(e - H[j, :k + 2, :k + 1] @ y[:, j]) / be[j]
            U = U0 + sum(z[0] * y[i] for i, z in enumerate(Z))
            p = p0 + sum(z[1] * y[i] for i, z in enumerate(Z))
            n += 1
            if see(U, S.pj(p)):
                return U, p, dict(steps=n, rounds=rounds, kept=len(V))
            if n >= limit or lost.max() < 1e-9:
                break
    return U, p, dict(steps=n, rounds=rounds)


def alcg(S, A, F, G, see, limit, drop=1e-3):
    """multiplier iteration on K + r B'B, each solve by CG with the cycle until its own residual has fallen by drop"""
    r = A.r
    U, p = np.zeros_like(F), np.zeros_like(G)
    b = F + r * (S.BT @ G)
    n, rounds = 0, 0
    see(U, p)
    while n < limit:
        rounds += 1
        q = b - S.BT @ p - A.Kr(U)
        z = A.cycle(q)
        rz = rz0 = (q * z).sum(0)
        d = z
        while n < limit:
            Kd = A.Kr(d)
            a = rz / (d * Kd).sum(0)
            U, q = U + d * a, q - Kd * a
            n += 1
            if see(U, p + r * S.pj(S.B @ U - G)):
                return U, p, dict(steps=n, rounds=rounds)
            z = A.cycle(q)
            new = (q * z).sum(0)
            if (new < drop**2 * rz0).all():
                break
            d = z + d * (new / rz)
            rz = new
        p = p + r * S.pj(S.B @ U - G)
    return U, p, dict(steps=n, rounds=rounds)


class Seen:
    """the same measures for every solver: residual of the system, rows, and the 6 x 6 matrix read in three ways, against the reference"""

    def __init__(s, S, D0, Ud, Ds, stop=1e-10):
        s.S, s.D0, s.Ds, s.h, s.stop = S, D0, Ds, [], stop
        s.nD = np.linalg.norm(Ds)
        s.DUd = S.l.Dx(Ud)
        s.nU = np.linalg.norm(s.DUd, axis=0)

    def __call__(s, U, p):
        S = s.S
        F, G = S.F, S.G
        DU = S.l.Dx(U)
        w, sc, rows = type(S).resid(S, U, p, S.l.Dty(DU))
        E = s.D0 - F.T @ U
        E = E - U.T @ F + DU.T @ DU
        q = p.T @ (S.pj(S.B @ U) - G)
        e = lambda X: float(np.linalg.norm(X - s.Ds) / s.nD)
        s.h.append([w, sc, rows, e(0.5 * (E + E.T)), e(0.5 * (E + E.T) + q + q.T), e(s.D0 - F.T @ U - G.T @ p),
                    float((np.linalg.norm(DU - s.DUd, axis=0) / s.nU).max())])
        return w < s.stop


KEYS = ['whole', 'scaled', 'rows', 'energy_read', 'multiplier_read', 'reaction_read', 'energy_error']


def first(h, k, tol):
    """first step from which the measure stays under tol"""
    v = [x[k] for x in h]
    n = None
    for i in range(len(v) - 1, -1, -1):
        if not v[i] < tol:
            break
        n = i
    return n


def summary(h):
    return dict(drag_1em4=first(h, 4, 1e-4), drag_1em6=first(h, 4, 1e-6), drag_1em8=first(h, 4, 1e-8), whole_1em8=first(h, 0, 1e-8), whole_floor=min(x[0] for x in h), drag_end=h[-1][4],
                drag_floor=min(x[4] for x in h), run=len(h) - 1)


def inrows(sv, F, G, D0, Ud, Ds, block, limit):
    S = Sys(sv)
    see = Seen(S, D0, Ud, Ds)
    S.resid = lambda U, p, KU: (see(U, p), see.h[-1])[1][:3]
    block_cg(S, F, G, limit=limit, block=block, keep=False)
    return see.h
