"""Cut-lattice Stokes form: u = sum_b U_b share_b + w (Q2 lattice functions + one normal function on every wet bit of a face, zero outside the bit's own pieces;
bub: also one bubble a piece and component).
Energy = squared gradients; rows 1, x, y for each connected piece of a cell; optional tie of neighbour cells' polynomials.

tie = 'form:gam', strength of a pair times integral over both whole cells of (first polynomial - second)^2 / h^2:
  p        none
  a:gam    gam (fixed)                                                              control
  d:gam    gam x harmonic mean of the two cells' own mean energies x dry share of the two cells' area
  r:gam    d x (difference of the two wet areas / their sum)                        repair 1: nothing where no neighbour is wetter
"""
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from geom import G


def q2(x):
    return np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)], -1), np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1], -1)


def tie_matrix():
    """root of the integral over two unit cells side by side (along x) of (first Q2 - second Q2)^2; columns: 9 + 9 nodal values"""
    t, g = G[5]
    M = []
    for c in (0, 1):
        x, y = np.repeat(t, 5) + c, np.tile(t, 5)
        W = np.sqrt(np.repeat(g, 5) * np.tile(g, 5))[:, None]
        Y = q2(y)[0]
        A, B = q2(x)[0], q2(x - 1)[0]
        M.append(W * np.hstack([np.einsum('pa,pb->pab', A, Y).reshape(-1, 9), -np.einsum('pa,pb->pab', B, Y).reshape(-1, 9)]))
    return np.linalg.qr(np.vstack(M), mode='r')[:9]


MX = tie_matrix()
MY = MX[:, [0, 3, 6, 1, 4, 7, 2, 5, 8, 9, 12, 15, 10, 13, 16, 11, 14, 17]]


def rowbasis(X, Y, wt, h):
    A = wt.sum()
    cx, cy = (wt @ X) / A, (wt @ Y) / A
    return np.stack([np.ones_like(X), (X - cx) / h, (Y - cy) / h])


class Model:
    def __init__(m, sc, face=True, nq=8, rows=3, bub=False):
        h = m.h = sc.h
        m.sc, m.bub = sc, bub
        O = sc.O
        i0, i1 = int(np.floor(O[0] / h + 0)), int(np.ceil(O[1] / h - 0))
        j0, j1 = int(np.floor(O[2] / h)), int(np.ceil(O[3] / h))
        nx, ny = i1 - i0, j1 - j0
        m.shape = (nx, ny)
        m.nn = (2 * nx + 1) * (2 * ny + 1)
        fl, nf = {}, [0, 0]                                                  # for each lattice face its wet bits: reach, column, ends
        for ax in (0, 1):
            for i in range(1, (nx, ny)[ax] if face else 0):
                for j in range((nx, ny)[1 - ax]):
                    o = (i0, j0)[1 - ax]
                    fl[(ax, i, j)] = q = []
                    for l, lo, hi in sc.reach(ax, (i + (i0, j0)[ax]) * h, (j + o) * h, (j + o + 1) * h):
                        q.append((l, m.nn + nf[ax], lo, hi))
                        nf[ax] += 1
        m.nface = list(nf)
        m.bubcell = [{}, {}]
        nb = m.nb = len(sc.b)
        m.C = []
        for i in range(nx):
            for j in range(ny):
                f = [fl.get(z, []) for z in ((0, i, j), (0, i + 1, j), (1, j, i), (1, j + 1, i))]
                x0, y0 = (i + i0) * h, (j + j0) * h
                cu = [[], []]
                for k in range(4):
                    for z in f[k]:
                        cu[k // 2].append((x0, y0)[k // 2] + (z[0] / 2 if k % 2 == 0 else h - z[0] / 2))
                q = sc.cell(i + i0, j + j0, cu, nq)
                if q is None:
                    continue
                bx, ox, by, oy, wt, lab, npc, piece = q
                w, wx, wy, S = sc.fields(bx, ox, by, oy)
                x, y = ((bx - x0) + ox) / h, ((by - y0) + oy) / h
                A, dA = q2(x)
                B, dB = q2(y)
                F = np.einsum('pa,pb->pab', A, B).reshape(-1, 9)
                Fx, Fy = np.einsum('pa,pb->pab', dA, B).reshape(-1, 9) / h, np.einsum('pa,pb->pab', A, dB).reshape(-1, 9) / h
                gx, gy = wx[:, None] * F + w[:, None] * Fx, wy[:, None] * F + w[:, None] * Fy
                idx = np.array([(2 * i + a) * (2 * ny + 1) + 2 * j + b for a in range(3) for b in range(3)])
                loc = []
                sw = np.sqrt(wt)[:, None]
                for c in (0, 1):                       # component c: nodal functions + the two faces normal to c + the shares
                    X, Y, ix = [gx], [gy], list(idx)
                    for k in (2 * c, 2 * c + 1):
                        n = ((x, y)[c] - (k % 2)) * h
                        s = (y, x)[c]
                        for l, col, lo, hi in f[k]:
                            on = (np.abs(n) < l / 2) & ((lab == piece(k, lo, hi)) if npc > 1 else True)
                            v = np.where(on, 4 * s * (1 - s) * (1 - (2 * n / l) ** 2), 0)
                            vn = np.where(on, 4 * s * (1 - s) * (-8 * n / l ** 2), 0)
                            vs = np.where(on, 4 * (1 - 2 * s) / h * (1 - (2 * n / l) ** 2), 0)
                            vx, vy = (vn, vs) if c == 0 else (vs, vn)
                            X.append((wx * v + w * vx)[:, None])
                            Y.append((wy * v + w * vy)[:, None])
                            ix.append(col)
                    if bub:                            # w x (16 x (1 - x) y (1 - y))^2, zero with its slope on the cell's sides
                        u, v = 16 * x * (1 - x), y * (1 - y)
                        b, bs, bt = (u * v) ** 2, 32 * u * v * (1 - 2 * x) * v / h, 2 * u * v * u * (1 - 2 * y) / h
                        for p in range(npc):
                            on = lab == p
                            X.append(((wx * b + w * bs) * on)[:, None])
                            Y.append(((wy * b + w * bt) * on)[:, None])
                            ix.append(m.nn + nf[c])
                            m.bubcell[c][m.nn + nf[c]] = (i, j)
                            nf[c] += 1
                    X.append(np.stack([z[1] for z in S], 1))
                    Y.append(np.stack([z[2] for z in S], 1))
                    X, Y = np.hstack(X), np.hstack(Y)
                    R = np.linalg.qr(np.vstack([sw * X, sw * Y]), mode='r')
                    D = np.zeros((rows * npc, X.shape[1]))
                    for p in range(npc):
                        k = lab == p
                        r = rowbasis((x * h)[k], (y * h)[k], wt[k], h)[:rows]
                        D[rows * p:rows * p + rows] = (r * wt[k]) @ (X, Y)[c][k]
                    loc.append((np.array(ix), R, D))
                own = float(wt @ (w * w / h ** 2 + wx * wx + wy * wy))        # own energy of the cell's constant, per cell
                m.C.append(dict(ij=(i, j), area=float(wt.sum()) / h ** 2, own=own, idx=idx, loc=loc, npc=npc))
        m.rows = rows
        m.nf = nf
        m.nrow = rows * sum(c['npc'] for c in m.C)
        m.at = {c['ij']: k for k, c in enumerate(m.C)}
        m.roots()

    def roots(m):
        """sparse roots and rows for each component; unknowns = active nodal and face functions, unit-scaled energy"""
        m.R, m.B, m.L, m.LB, m.act, m.d = [], [], [], [], [], []
        for c in (0, 1):
            I, J, Z, I2, J2, Z2, r0, b0 = [], [], [], [], [], [], 0, 0
            nl = m.nn + m.nf[c]
            for q in m.C:
                ix, R, D = q['loc'][c]
                ix = np.r_[ix, nl + np.arange(m.nb)]
                a, b = R.shape
                I.append(np.repeat(np.arange(a), b) + r0)
                J.append(np.tile(ix, a))
                Z.append(R.ravel())
                I2.append(np.repeat(np.arange(len(D)), b) + b0)
                J2.append(np.tile(ix, len(D)))
                Z2.append(D.ravel())
                r0 += a
                b0 += len(D)
            f = lambda I, J, Z, n: sp.csc_matrix((np.concatenate(Z), (np.concatenate(I), np.concatenate(J))), (n, nl + m.nb))
            R, B = f(I, J, Z, r0), f(I2, J2, Z2, b0)
            n2 = np.asarray(R.multiply(R).sum(0)).ravel()[:nl]
            act = np.flatnonzero(n2 > 0)
            m.act.append(act)
            m.R.append(R[:, act])
            m.L.append(R[:, nl:].toarray())
            m.B.append(B[:, act])
            m.LB.append(B[:, nl:].toarray())

    def strengths(m, tie):
        form, g = (tie.split(':') + ['0'])[:2]
        g = float(g)
        out = []
        if form == 'p' or g == 0:
            return out
        for (i, j), a in m.at.items():
            for ax, o in ((0, (i + 1, j)), (1, (i, j + 1))):
                b = m.at.get(o)
                if b is None:
                    continue
                p, q = m.C[a], m.C[b]
                dry = max(0.0, 1 - 0.5 * (p['area'] + q['area']))
                if form == 'a':
                    s = g if dry > 1e-13 else 0.0
                else:
                    s = g * 2 * p['own'] * q['own'] / (p['own'] + q['own']) * dry
                    if form == 'r':
                        s *= abs(p['area'] - q['area']) / (p['area'] + q['area'])
                if s > 0:
                    out.append((ax, a, b, s))
        return out

    def tie_root(m, tie, c):
        pos = -np.ones(m.nn + m.nf[c], int)
        pos[m.act[c]] = np.arange(len(m.act[c]))
        I, J, Z, r0 = [], [], [], 0
        for ax, a, b, s in m.strengths(tie):
            ix = pos[np.r_[m.C[a]['idx'], m.C[b]['idx']]]
            M = np.sqrt(s) * (MX, MY)[ax]
            k = ix >= 0
            nk = int(k.sum())
            I.append(np.repeat(np.arange(9), nk) + r0)
            J.append(np.tile(ix[k], 9))
            Z.append(M[:, k].ravel())
            r0 += 9
        if not I:
            return sp.csc_matrix((0, len(m.act[c])))
        return sp.csc_matrix((np.concatenate(Z), (np.concatenate(I), np.concatenate(J))), (r0, len(m.act[c])))

    def solve(m, tie='p', dense=None, numbers=False, keep=False):
        """resistance matrix of the bodies' translations: [2 nb x 2 nb], order (body 0 x, body 0 y, body 1 x, ...)"""
        nb = m.nb
        T = [m.tie_root(tie, c) for c in (0, 1)]
        Rt = [sp.vstack([m.R[c], T[c]]).tocsc() for c in (0, 1)]
        d = [np.sqrt(np.asarray(r.multiply(r).sum(0)).ravel()) for r in Rt]
        Rs = [r @ sp.diags(1 / e) for r, e in zip(Rt, d)]
        Bs = [m.B[c] @ sp.diags(1 / d[c]) for c in (0, 1)]
        L = [np.vstack([m.L[c], np.zeros((T[c].shape[0], nb))]) for c in (0, 1)]
        dense = (max(len(q) for q in d) < 2600) if dense is None else dense
        S = 0.0
        inv, low = [], []
        for c in (0, 1):
            if dense:
                t = np.linalg.qr(Rs[c].toarray(), mode='r')
                dg = np.abs(np.diag(t))
                low.append(float(dg.min()))
                X = sl.solve_triangular(t, Bs[c].toarray().T, trans='T').T
                inv.append(lambda f, t=t: sl.solve_triangular(t, sl.solve_triangular(t, f, trans='T')))
                S = S + X @ X.T
                if numbers:
                    low[-1] = float(np.linalg.svd(t, compute_uv=False)[-1])
            else:
                K = (Rs[c].T @ Rs[c]).tocsc()
                for sh in (0.0, 1e-14, 1e-13, 1e-12):            # an untied matrix may be singular to roundoff: shift, recorded in low
                    lu = sla.splu(K + sh * sp.identity(K.shape[0], format='csc'), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
                    u = lu.U.diagonal()
                    if np.isfinite(u).all() and u.min() > 0.1 * sh and u.min() > 0 and np.isfinite(lu.solve(np.ones(len(u)))).all():
                        break
                low.append(float(np.sqrt(np.abs(u).min())) if sh == 0 else -sh)

                def iv(f, lu=lu, R=Rs[c]):
                    x = lu.solve(f)
                    return x + lu.solve(f - R.T @ (R @ x))
                inv.append(iv)
                S0 = np.zeros((m.nrow, m.nrow)) if c == 0 else S
                Bt = Bs[c].T.tocsc()
                for a in range(0, m.nrow, 400):
                    S0[:, a:a + 400] += Bs[c] @ lu.solve(Bt[:, a:a + 400].toarray())
                S = S0
        v0 = [-inv[c](Rs[c].T @ L[c]) for c in (0, 1)]                       # free minimum for each share
        rhs = np.stack([(Bs[c] @ v0[c] + m.LB[c])[:, b] for b in range(nb) for c in (0, 1)], 1)
        sc = np.sqrt(np.diag(S))
        S = 0.5 * (S + S.T)
        S /= sc[:, None]
        S /= sc
        nul = np.zeros(m.nrow)                                               # the constant pressure is no row: closed box
        nul[::m.rows] = 1
        nul = nul * sc
        nul /= np.linalg.norm(nul)
        rhs = rhs / sc[:, None]
        rhs = (rhs - np.outer(nul, nul @ rhs)) * sc[:, None]
        if dense:
            z = S @ nul
            S = S - np.outer(nul, z) - np.outer(z, nul) + (nul @ z + 1) * np.outer(nul, nul)
            w, V = np.linalg.eigh(S)
            k = w > 1e-13 * w[-1]
            p = (V[:, k] @ ((V[:, k].T @ (rhs / sc[:, None])) / w[k][:, None])) / sc[:, None]
            rcut = int((~k).sum())
            rl = np.sqrt(np.maximum(w[:12], 0))
        else:
            z = S @ nul
            nz = nul @ z + 1
            for a in range(0, m.nrow, 400):
                q = slice(a, a + 400)
                S[q] += np.outer(nul[q], nz * nul - z) - np.outer(z[q], nul)
            f = sl.cho_factor(S, overwrite_a=True, lower=True)
            p = sl.cho_solve(f, rhs / sc[:, None]) / sc[:, None]
            rcut, rl = 0, np.array([np.abs(np.diag(f[0])).min()])
        x = []                                                              # unscaled solution, component c, per load
        A = np.zeros((2 * nb, 2 * nb))
        At = np.zeros((2 * nb, 2 * nb))
        U = []
        for c in (0, 1):
            v = -inv[c](Bs[c].T @ p)
            lift = np.zeros((L[c].shape[0], 2 * nb))
            for b in range(nb):
                v[:, 2 * b + c] += v0[c][:, b]
                lift[:, 2 * b + c] = L[c][:, b]
            r = lift + Rs[c] @ v
            nR = m.R[c].shape[0]
            A += r.T @ r
            At += r[nR:].T @ r[nR:]
            U.append(v)
        res = [Bs[c] @ U[c] for c in (0, 1)]
        res = res[0] + res[1]
        for b in range(nb):
            for c in (0, 1):
                res[:, 2 * b + c] += m.LB[c][:, b]
        out = dict(A=A, tie=At, n=[len(q) for q in d], rows=m.nrow, cut=rcut, low=low, rowlow=rl.tolist(), res=float(np.abs(res).max()))
        if keep:
            out.update(Rs=Rs, Bs=Bs, U=U, d=d, L=L, p=p)
        return out
