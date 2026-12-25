"""The symmetric cycle with stored blocks rounded to single precision, and the loop around it in several arrangements."""
import numpy as np

S4 = np.float32


def units(l):
    """powers of two that bring every function's energy norm near one (exact scaling, only against overflow)."""
    d = np.zeros(l.n)
    for D, c in zip(l.D, l.cols):
        np.add.at(d, c, (D**2).sum(0))
    return np.exp2(-np.round(0.5 * np.log2(d)))


class Single:
    """single-precision copies of a solver's blocks (rounded after a set-up in doubles), functions scaled by powers of two."""

    def __init__(s, sv):
        import scipy.sparse as sp
        s.sv, s.n = sv, len(sv.lv)
        s.u = [units(l) for l in sv.lv]
        dg = [sp.diags(u) for u in s.u]
        di = [sp.diags(1 / u) for u in s.u]
        s.D = [[(d * u[c]).astype(S4) for d, c in zip(l.D, l.cols)] for l, u in zip(sv.lv, s.u)]
        s.Y = [[(Y / u[C][:, None]).astype(S4) for C, Y, _ in p] for p, u in zip(sv.patch, s.u)]
        s.P = [(di[i] @ P @ dg[i + 1]).tocsr().astype(S4) for i, P in enumerate(sv.P)]
        s.Pt = [P.T.tocsr() for P in s.P]
        s.Tt = [(di[i] @ T).tocsr().astype(S4) for i, T in enumerate(sv.Tt)]
        s.Ttt = [T.T.tocsr() for T in s.Tt]
        s.R = [R.astype(S4) for R in sv.R]
        s.Rt = [R.T.tocsr() for R in s.R]
        s.G = [(l.G @ dg[i]).tocsr().astype(S4) for i, l in enumerate(sv.lv)]
        s.Gt = [g.T.tocsr() for g in s.G]
        s.T0, s.one = (sv.T0 / s.u[-1][:, None]).astype(S4), sv.dc.one.astype(S4)
        s.u0 = s.u[0][:, None]

    def pj(s, p):
        return p - np.multiply.outer(s.one, s.one @ p)

    def Dx(s, i, x):
        return np.concatenate([D @ x[c] for D, c in zip(s.D[i], s.sv.lv[i].cols)])

    def Dty(s, i, y):
        l = s.sv.lv[i]
        out = np.zeros((l.n,) + y.shape[1:], S4)
        for j, (D, c) in enumerate(zip(s.D[i], l.cols)):
            out[c] += D.T @ y[l.off[j]:l.off[j + 1]]
        return out

    def cycle(s, b, i=0):
        l = s.sv.lv[i]
        if i == s.n - 1:
            return s.Y[i][0] @ (s.Y[i][0].T @ b)
        x = np.zeros_like(b)
        y = np.zeros((l.off[-1], b.shape[1]), S4)
        m = range(len(s.Y[i]))
        s.sweep(i, m, b, x, y)
        x += s.P[i] @ s.cycle(s.Pt[i] @ (b - s.Dty(i, y)), i + 1)
        y = s.Dx(i, x)
        s.sweep(i, reversed(m), b, x, y)
        return x

    def sweep(s, i, order, b, x, y):
        l, D, pt, YY = s.sv.lv[i], s.D[i], s.sv.patch[i], s.Y[i]
        off = l.off
        for m in order:
            C, _, parts = pt[m]
            r = b[C]
            blk = []
            for c, lc, pc in parts:
                A = D[c][:, lc]
                sl = slice(off[c], off[c + 1])
                blk.append((A, sl, pc))
                r[pc] -= A.T @ y[sl]
            dx = YY[m] @ (YY[m].T @ r)
            x[C] += dx
            for A, sl, pc in blk:
                y[sl] += A @ dx[pc]

    def tree(s, g):
        r, xs = g, []
        for G, T, R in zip(s.G, s.Tt, s.R):
            x = T @ r
            xs.append(x)
            r = R @ (r - G @ x)
        x = s.T0 @ r
        for P, xl in zip(s.P[::-1], xs[::-1]):
            x = P @ x + xl
        return x

    def treeT(s, f):
        x, ys = f, []
        for T, P in zip(s.Ttt, s.Pt):
            ys.append(T @ x)
            x = P @ x
        p = s.T0.T @ x
        for G, T, R, y in zip(s.Gt[-2::-1], s.Ttt[::-1], s.Rt[::-1], ys[::-1]):
            p = R @ p
            p = p - T @ (G @ p) + y
        return p

    def kernel(s, z):
        return z - s.tree(s.pj(s.G[0] @ z))

    def start(s, g):
        x = s.tree(g)
        return x + s.tree(g - s.pj(s.G[0] @ x))


class Images:
    """The same cycle in energy coordinates. Every patch keeps the energy images W = D Y of its kernel functions, in single; the
    sweeps touch only these. The kernels Y and the transfers stay in doubles and are used once inwards and once outwards."""

    def __init__(s, sv):
        s.sv, s.n = sv, len(sv.lv)
        D = sv.lv[0].D
        s.off, s.W, s.q = [], [], []
        for i, l in enumerate(sv.lv):
            if i:
                f, P, new, q = sv.lv[i - 1], sv.P[i - 1], [], []
                at = {}
                for j, (k, I) in enumerate(f.cells):
                    key = (k, I) if k <= l.K else (l.K, tuple(a >> (k - l.K) for a in I))
                    at.setdefault(key, []).append(j)
                for e, c in zip(l.cells, l.cols):
                    ch = at[e]
                    A = np.concatenate([D[j] @ P[f.cols[j]][:, c].toarray() for j in ch])
                    if len(A) > A.shape[1]:
                        qq, r = np.linalg.qr(A)
                        new.append(r)
                    else:
                        qq, r = None, A
                        new.append(A)
                    q.append((ch, None if qq is None else qq.astype(S4)))
                s.q.append(q)
                D = new
            s.off.append(np.cumsum([0] + [len(d) for d in D]))
            s.W.append([[(c, (D[c][:, lc] @ Y[pc]).astype(S4)) for c, lc, pc in parts] for _, Y, parts in sv.patch[i]])

    def down(s, i, v):
        o, of = s.off[i + 1], s.off[i]
        out = np.zeros((o[-1], v.shape[1]), S4)
        for e, (ch, q) in enumerate(s.q[i]):
            w = np.concatenate([v[of[j]:of[j + 1]] for j in ch])
            out[o[e]:o[e + 1]] = w if q is None else q.T @ w
        return out

    def up(s, i, y):
        o, of = s.off[i + 1], s.off[i]
        out = np.zeros((of[-1], y.shape[1]), S4)
        for e, (ch, q) in enumerate(s.q[i]):
            w = y[o[e]:o[e + 1]] if q is None else q @ y[o[e]:o[e + 1]]
            a = 0
            for j in ch:
                n = of[j + 1] - of[j]
                out[of[j]:of[j + 1]] = w[a:a + n]
                a += n
        return out

    def cycle(s, b, v=None, i=0):
        """b doubles (the residual at this level's functions), v the image of what was already corrected; returns x (doubles), its image."""
        pt, W, off = s.sv.patch[i], s.W[i], s.off[i]
        be = [(Y.T @ b[C]).astype(S4) for C, Y, _ in pt]
        t = np.zeros((off[-1], b.shape[1]), S4) if v is None else v.copy()
        v0 = t.copy()
        am = [np.zeros_like(a) for a in be]

        def sweep(order):
            for m in order:
                a = be[m].copy()
                for c, w in W[m]:
                    a -= w.T @ t[off[c]:off[c + 1]]
                for c, w in W[m]:
                    t[off[c]:off[c + 1]] += w @ a
                am[m] += a
        sweep(range(len(pt)))
        e = None
        if i < s.n - 1:
            e, y = s.cycle(s.sv.P[i].T @ b, s.down(i, t), i + 1)
            t += s.up(i, y)
            sweep(reversed(range(len(pt))))
        x = np.zeros(b.shape) if e is None else s.sv.P[i] @ e
        for (C, Y, _), a in zip(pt, am):
            x[C] += Y @ a.astype(float)
        return x, t - v0

    def numbers(s):
        return dict(images=sum(w.size for p in s.W for q in p for _, w in q), compress=sum(q.size for p in s.q for _, q in p if q is not None))


class Marked(Single):
    """a diagnosis, not a method: vectors of a level in doubles, single blocks, but the patches whose rounded kernels are off by
    more than a tenth in energy keep double blocks."""

    def __init__(s, sv, off):
        super().__init__(sv)
        s.bad = off

    def cycle(s, b, i=0):
        l = s.sv.lv[i]
        if i == s.n - 1:
            Y = s.sv.patch[i][0][1]
            return Y @ (Y.T @ b)
        x = np.zeros_like(b)
        y = np.zeros((l.off[-1], b.shape[1]))
        m = range(len(s.Y[i]))
        s.sweep(i, m, b, x, y)
        x += s.sv.P[i] @ s.cycle(s.sv.P[i].T @ (b - l.Dty(y)), i + 1)
        y = l.Dx(x)
        s.sweep(i, reversed(m), b, x, y)
        return x

    def sweep(s, i, order, b, x, y):
        l, u, pt = s.sv.lv[i], s.u[i], s.sv.patch[i]
        for m in order:
            C, Yd, parts = pt[m]
            bad = m in s.bad[i]
            r = b[C]
            blk = []
            for c, lc, pc in parts:
                A = l.D[c][:, lc] if bad else s.D[i][c][:, lc].astype(float) / u[C[pc]]
                sl = slice(l.off[c], l.off[c + 1])
                blk.append((A, sl, pc))
                r[pc] -= A.T @ y[sl]
            Y = Yd if bad else s.Y[i][m].astype(float) * u[C][:, None]
            dx = Y @ (Y.T @ r)
            x[C] += dx
            for A, sl, pc in blk:
                y[sl] += A @ dx[pc]


class Watch:
    """true residuals and errors, always in doubles."""

    def __init__(s, S, dc, Ud):
        s.S, s.dc = S, dc
        S.norms(dc.F, dc.G)
        s.DUd = S.l.Dx(Ud)
        s.nU = np.linalg.norm(s.DUd, axis=0)
        s.Ds = s.drag(Ud, s.DUd)
        s.nD = np.linalg.norm(s.Ds)

    def drag(s, U, DU):
        c = s.dc.F.T @ U
        return s.dc.D0 - c - c.T + DU.T @ DU

    def __call__(s, U, p, **k):
        U, p = np.asarray(U, float), np.asarray(p, float)
        DU = s.S.l.Dx(U)
        w, sc, rows = s.S.resid(U, p, s.S.l.Dty(DU))
        return dict(whole=w, scaled=sc, rows=rows, energy=float((np.linalg.norm(DU - s.DUd, axis=0) / s.nU).max()),
                    drag=float(np.linalg.norm(s.drag(U, DU) - s.Ds) / s.nD), **k)


def new_block(Z, DZ, Q, DQ, rr):
    if Q is not None:
        for _ in range(2):
            a = DQ.T @ DZ
            Z, DZ = Z - Q @ a, DZ - DQ @ a
    s = np.linalg.norm(DZ, axis=0)
    q, r = np.linalg.qr(DZ / s)
    Q = np.linalg.solve(r.T, (Z / s).T).T
    return Q, q, Q @ (Q.T @ rr)


def loop(S, W, cyc, limit=45, stop=1e-10, sg=None, one=''):
    """block CG in doubles; cyc(rr) is the correction in any arrangement. one: the single part of the loop done in single precision
    ('residual', 'projection' of the residual by the transposed start map, 'image' of the correction, 'solution' as stored)."""
    F, G, sv = W.dc.F, W.dc.G, S.sv
    U = sv.start(G)
    Q = DQ = t0 = None
    H, out = [], None
    for k in range(limit + 1):
        if one == 'residual':
            rr = ((sg.u0 * F).astype(S4) - sg.Dty(0, sg.Dx(0, (U / sg.u0).astype(S4)))).astype(float) / sg.u0
        else:
            rr = F - S.K(U)
        if one == 'projection':
            c = np.abs(sg.u0 * rr).max(0)
            p = S.pj(sg.treeT((sg.u0 * rr / c).astype(S4)).astype(float) * c)
        else:
            p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        H.append(W(U, p))
        if H[-1]['whole'] < stop or k == limit:
            break
        Z = cyc(rr)
        t = (rr * Z).sum(0)
        t0 = t if t0 is None else t0
        if out is None and (t < 1e-24 * t0).all():
            out = k
        try:
            DZ = S.l.Dx(Z)
            if one == 'image':
                c = np.linalg.norm(DZ, axis=0)
                DZ = sg.Dx(0, (Z / sg.u0 / c).astype(S4)).astype(float) * c
            Q, DQ, dU = new_block(Z, DZ, Q, DQ, rr)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(dU).all():
            break
        U = U + dU
        if one == 'solution':
            U = (U / sg.u0).astype(S4) * sg.u0
    return dict(H=H, energy_rule_at=out)


def scaled(rr):
    c = np.abs(rr).max(0)
    c[c == 0] = 1
    return (rr / c).astype(S4), c


def naive(sg):
    def f(rr):
        b, c = scaled(rr * sg.u0)
        return sg.cycle(b).astype(float) * c * sg.u0
    return f


def repaired(sg, S):
    """arrangement 1: the correction put back in the rows by the start map, in doubles."""
    c1 = sg.cycle if isinstance(sg, Marked) else naive(sg)

    def f(rr):
        z = c1(rr)
        return z - S.sv.tree(S.pj(S.B @ z))
    return f


def repaired_images(im, sg, S):
    """arrangement 2 with the repair done in single."""
    f2 = images(im)

    def f(rr):
        z = f2(rr)
        g = S.pj(S.B @ z)
        c = np.abs(g).max(0)
        return z - sg.tree((g / c).astype(S4)).astype(float) * c * sg.u0
    return f


def images(im, sg=None, one=''):
    """arrangement 2: energy images in single, kernels and transfers in doubles (one = 'kernels': those stored in single too;
    'correction': the result stored in single)."""
    if one == 'kernels':
        import copy
        im = copy.copy(im)
        im.sv = copy.copy(im.sv)
        im.sv.patch = [[(C, Y.astype(float) * u[C][:, None], q) for (C, _, q), Y in zip(p, Y4)] for p, Y4, u in zip(sg.sv.patch, sg.Y, sg.u)]

    def f(rr):
        c = np.abs(rr).max(0)
        c[c == 0] = 1
        z = im.cycle(rr / c)[0]
        if one == 'correction':
            z = (z / sg.u0).astype(S4) * sg.u0
        return z * c
    return f


def outer(sg, S, W, limit=45, stop=1e-10, fall=1e-3, inner=0):
    """arrangement 3: inner solve wholly in single, restarted from the whole residual in doubles (after 'inner' steps, or when the energy measure has fallen)."""
    F, G = W.dc.F, W.dc.G
    U, p = np.zeros_like(F), np.zeros_like(G)
    H, k, rounds = [], 0, 0
    while True:
        r1 = F - S.K(U) - S.BT @ p
        r2 = S.pj(G - S.B @ U)
        c = np.maximum(np.abs(sg.u0 * r1).max(0), np.abs(r2).max(0))
        f, g = (sg.u0 * r1 / c).astype(S4), (r2 / c).astype(S4)
        u = sg.start(g)
        Q = DQ = t0 = None
        rounds += 1
        j = 0
        while True:
            rr = f - sg.Dty(0, sg.Dx(0, u))
            q = sg.pj(sg.treeT(rr))
            rr = rr - sg.Gt[0] @ q
            H.append(W(U + sg.u0 * u.astype(float) * c, p + q.astype(float) * c, round=rounds))
            if H[-1]['whole'] < stop or k == limit or not np.isfinite(H[-1]['whole']):
                return dict(H=H, rounds=rounds)
            Z = sg.kernel(sg.cycle(rr))
            t = (rr * Z).sum(0)
            t0 = t if t0 is None else t0
            j += 1
            if (t < fall**2 * t0).all() or (inner and j > inner):
                break
            try:
                Q, DQ, du = new_block(Z, sg.Dx(0, Z), Q, DQ, rr)
            except np.linalg.LinAlgError:
                return dict(H=H, rounds=rounds)
            u = u + du
            k += 1
        U = U + sg.u0 * u.astype(float) * c
        p = S.pj(p + q.astype(float) * c)
        H.pop()


def all_single(sg, S, W, limit=45, stop=1e-10):
    F, G = (sg.u0 * W.dc.F).astype(S4), W.dc.G.astype(S4)
    U = sg.start(G)
    Q = DQ = None
    H = []
    for k in range(limit + 1):
        rr = F - sg.Dty(0, sg.Dx(0, U))
        p = sg.pj(sg.treeT(rr))
        rr = rr - sg.Gt[0] @ p
        H.append(W(sg.u0 * U.astype(float), p))
        if H[-1]['whole'] < stop or k == limit or not np.isfinite(H[-1]['whole']):
            break
        Z = sg.kernel(sg.cycle(rr))
        try:
            Q, DQ, dU = new_block(Z, sg.Dx(0, Z), Q, DQ, rr)
        except np.linalg.LinAlgError:
            break
        U = U + dU
        assert U.dtype == S4
    return dict(H=H)


def rounding(sg):
    """a level: energy norm of (rounded kernel block - block), of (rounded roots - roots) on the block, rows of the rounded block."""
    out = []
    for i, (l, pt) in enumerate(zip(sg.sv.lv, sg.sv.patch)):
        a, b, big = [], [], []
        for (C, Y, parts), Y4 in zip(pt, sg.Y[i]):
            uC = sg.u[i][C][:, None]
            d = Y4.astype(float) * uC - Y
            nk = Y.shape[1]
            M, N = np.zeros((nk, nk)), np.zeros((nk, nk))
            for c, lc, pc in parts:
                A = l.D[c][:, lc]
                x = A @ d[pc]
                M += x.T @ x
                x = (sg.D[i][c][:, lc].astype(float) / sg.u[i][C[pc]] - A) @ Y[pc]
                N += x.T @ x
            a.append(max(np.linalg.eigvalsh(M)[-1], 0)**.5)
            b.append(max(np.linalg.eigvalsh(N)[-1], 0)**.5)
            big.append(float(np.abs(Y4).max()))
        a, b = np.array(a), np.array(b)
        off = set(np.nonzero(np.maximum(a, b) > .1)[0].tolist())
        out.append(dict(K=l.K, off=sorted(off), patches=len(a), kernel_max=a.max(), kernel_over_tenth=int((a > .1).sum()), kernel_over_1e3=int((a > 1e-3).sum()),
                        kernel_median=float(np.median(a)), root_max=b.max(), root_over_tenth=int((b > .1).sum()), largest_entry=max(big)))
    return out
