"""Block CG, single CG, measures, direct solve."""
import math
import numpy as np
import scipy.sparse as sp

RAUG = 100.0


class Sys:
    def __init__(s, sv):
        s.sv, s.l, s.B, s.pj = sv, sv.lv[0], sv.lv[0].G, sv.dc.pj
        s.BT = s.B.T.tocsr()

    def K(s, x):
        return s.l.Dty(s.l.Dx(x))

    def norms(s, F, G):
        l = s.l
        s.aD = [abs(d) for d in l.D]
        s.aB, s.aBT = abs(s.B), abs(s.BT)
        s.F, s.G = F, G
        s.fn = np.sqrt(((F + RAUG * (s.BT @ G))**2).sum(0) + (G**2).sum(0))

    def resid(s, U, p, KU):
        l, F, G = s.l, s.F, s.G
        BU = s.B @ U
        q0 = F - KU - s.BT @ s.pj(p)
        q = q0 + RAUG * (s.BT @ (G - BU))
        gq = G - s.pj(BU)
        whole = np.sqrt((q**2).sum(0) + (gq**2).sum(0)) / s.fn
        aU, t = abs(U), np.zeros_like(U)
        for D, c in zip(s.aD, l.cols):
            t[c] += D.T @ (D @ aU[c])
        sc = np.linalg.norm(q0, axis=0) / np.linalg.norm(t + s.aBT @ abs(p) + abs(F), axis=0)
        gn = np.linalg.norm(G, axis=0)
        rows = np.linalg.norm(gq, axis=0) / np.where(gn > 0, gn, 1)
        return float(whole.max()), float(sc.max()), float(rows.max())


def block_cg(S, F, G, limit=30, block=True, stop=1e-10, keep=True, log=None, clean=False):
    sv = S.sv
    S.norms(F, G)
    U = sv.start(G)
    Q = DQ = None
    H = []
    t0 = None
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        E = -F.T @ U
        E = E + E.T + DU.T @ DU
        H.append(dict(whole=w, scaled=sc, rows=rows, E=E, R=-F.T @ U - G.T @ p, U=U.copy() if keep else None))
        if log:
            log('  step %2d whole %.2e scaled %.2e rows %.1e' % (k, w, sc, rows))
        if w < stop or k == limit:
            break
        Z = sv.cycle(rr)
        if clean:                                                     # take what the cycle leaves in the rows out again (zero in exact arithmetic)
            Z = Z - sv.tree(S.pj(S.B @ Z))
        t = (rr * Z).sum(0)
        t0 = t if t0 is None else t0
        if (t < 1e-24 * t0).all():
            break
        DZ = S.l.Dx(Z)
        if block:
            if Q is not None:
                for _ in range(2):
                    a = DQ.T @ DZ
                    Z = Z - Q @ a
                    DZ = DZ - DQ @ a
            s = np.linalg.norm(DZ, axis=0)
            q, r = np.linalg.qr(DZ / s)
            Q = np.linalg.solve(r.T, (Z / s).T).T
            DQ = q
            U = U + Q @ (Q.T @ rr)
        else:
            if Q is not None:
                a = (DQ * DZ).sum(0)
                Z, DZ = Z - Q * a, DZ - DQ * a
            s = np.linalg.norm(DZ, axis=0)
            Q, DQ = Z / s, DZ / s
            U = U + Q * (Q * rr).sum(0)
    return U, p, H


def count(H, key, tol=1e-8):
    for k, h in enumerate(H):
        if h[key] < tol:
            return k
    return None


def least_value(S, seed, limit=200):
    """Lanczos ends of the cycle against K on the kernel."""
    sv = S.sv
    zu = np.random.default_rng(10 + seed).standard_normal(S.l.n) / np.sqrt(sv.dc.diag)
    f = S.K(zu[:, None])
    x, d, al, be = np.zeros_like(f), None, [], []
    rz0 = rzo = None
    for k in range(limit):
        rr = f - S.K(x)
        rr = rr - S.BT @ S.pj(sv.treeT(rr))
        z = sv.cycle(rr)
        rz = float((rr * z).sum())
        rz0 = rz if rz0 is None else rz0
        if rz < 1e-14 * rz0:
            break
        if d is not None:
            be.append(rz / rzo)
            d = z + be[-1] * d
        else:
            d = z
        al.append(rz / float((S.l.Dx(d)**2).sum()))
        x = x + al[-1] * d
        rzo = rz
    n = len(al)
    be = be[:n - 1]
    T = np.diag([1 / al[i] + (be[i - 1] / al[i - 1] if i else 0) for i in range(n)])
    for i in range(n - 1):
        T[i, i + 1] = T[i + 1, i] = math.sqrt(be[i]) / al[i]
    e = np.linalg.eigvalsh(T)
    return dict(least=float(e[0]), top=float(e[-1]), steps=n)


def rebase(l, tol=1e-4):
    """Block change of unknowns for the direct solve: where the functions on a point's cells are nearly dependent
    (scaled singular value under tol), the functions that take part are made orthonormal in energy, group by group.
    Every direction is kept (only below 1e-14 is left out). tol only says where the change is made, not the answer."""
    Sc = l.S.tocsc()
    Sc.sort_indices()
    sup = sorted({tuple(Sc.indices[Sc.indptr[j]:Sc.indptr[j + 1]].tolist()) for j in range(l.n)})
    par = {}

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    least = 1.0
    for q in sup:
        C = l.inside(q)
        A = l.root(C, q)[0]
        A = A / np.linalg.norm(A, axis=0)
        w, V = np.linalg.eigh(A.T @ A)
        if w[0] > tol**2:
            continue
        s_, Vt = np.linalg.svd(np.linalg.qr(A, mode='r') if len(A) > len(C) else A)[1:]
        least = min(least, s_[-1])
        for v in Vt[s_ < tol]:
            g = [int(c) for c in C[np.abs(v) > 1e-6 * np.abs(v).max()]]
            for c in g:
                par.setdefault(c, c)
            for c in g[1:]:
                par[find(c)] = find(g[0])
    groups = {}
    for c in par:
        groups.setdefault(find(c), []).append(c)
    I, J, V, col = [], [], [], 0
    rest = np.setdiff1d(np.arange(l.n), np.fromiter(par, int) if par else np.zeros(0, int))
    I.append(rest), J.append(np.arange(len(rest))), V.append(np.ones(len(rest)))
    col, cut, big = len(rest), 0, 0
    for g in groups.values():
        C = np.sort(np.array(g))
        cs = np.nonzero(np.asarray(l.S[:, C].sum(1)).ravel())[0]
        A = l.root(C, cs)[0]
        c = np.linalg.norm(A, axis=0)
        s_, Vt = np.linalg.svd(np.linalg.qr(A / c, mode='r'))[1:]
        k = s_ > 1e-14 * s_[0]
        cut += int((~k).sum())
        big = max(big, len(C))
        T = (Vt[k].T / s_[k]) / c[:, None]
        I.append(np.repeat(C, T.shape[1])), J.append(np.tile(np.arange(col, col + T.shape[1]), len(C))), V.append(T.ravel())
        col += T.shape[1]
    T = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (l.n, col))
    return T, dict(groups=len(groups), biggest=big, functions=len(par), left_out=cut, least_scaled=float(least))


def direct(S, F, G, log=print):
    """Symmetric indefinite factor (MKL Pardiso, weighted matching) of the shifted, scaled system in the unknowns z, U = T z;
    refined with the unshifted operator through the root. Stops when the correction's energy stops falling."""
    from pypardiso import PyPardisoSolver
    l, pj = S.l, S.pj
    T, info = rebase(l)
    n, m = T.shape[1], S.B.shape[0]
    Bz = (S.B @ T).tocsr()
    I, J, V = [], [], []
    for D, c in zip(l.D, l.cols):
        q = T[c]
        cj = np.unique(q.indices)
        Dz = D @ q[:, cj].toarray()
        I.append(np.repeat(cj, len(cj)).astype(np.int32)), J.append(np.tile(cj, len(cj)).astype(np.int32)), V.append((Dz.T @ Dz).ravel())
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)) + RAUG * (Bz.T @ Bz)
    del I, J, V
    su = 1 / np.sqrt(A.diagonal())
    Bs = Bz @ sp.diags(su)
    sr = 1 / np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
    Bs = sp.diags(sr) @ Bs
    M = sp.triu(sp.bmat([[sp.diags(su) @ A @ sp.diags(su), Bs.T], [Bs, -1e-9 * sp.identity(m)]]), format='csr')
    M.sort_indices()
    del A
    ps = PyPardisoSolver(mtype=-2)
    for i, v in {1: 1, 2: 2, 8: 2, 10: 13, 11: 1, 13: 1, 21: 1}.items():
        ps.set_iparm(i, v)
    ps.factorize(M)
    f, g = F + RAUG * (S.BT @ G), G
    U, p = np.zeros((l.n, F.shape[1])), np.zeros((m, F.shape[1]))
    fn = np.sqrt((f**2).sum(0) + (g**2).sum(0))
    hist, corr = [], []
    for it in range(26):
        BU = S.B @ U
        r1 = f - S.K(U) - RAUG * (S.BT @ BU) - S.BT @ pj(p)
        r2 = pj(g - BU)
        hist.append(float((np.sqrt((r1**2).sum(0) + (r2**2).sum(0)) / fn).max()))
        if it == 25 or (len(corr) > 2 and min(corr[-2:]) > 0.5 * min(corr[:-2])):
            break
        z = ps.solve(M, np.asfortranarray(np.concatenate([su[:, None] * (T.T @ r1), sr[:, None] * r2])))
        dU = T @ (su[:, None] * z[:n])
        U = U + dU
        p = pj(p + sr[:, None] * z[n:])
        corr.append(float((np.linalg.norm(l.Dx(dU), axis=0) / np.linalg.norm(l.Dx(U), axis=0)).max()))
    ps.free_memory(everything=True)
    log('direct', info, 'residual', ' '.join('%.1e' % e for e in hist), 'correction', ' '.join('%.1e' % e for e in corr))
    return U, p, dict(solver='mkl pardiso, symmetric indefinite', residual=hist[-1], rounds=len(hist) - 1, last_corrections=corr[-3:], **info)


def leaks(S, log=print):
    """for each solver level: a random right side, that level's patches (and the rest below) only; what the result leaves in the leaf rows,
    relative to the size of the terms that cancel there; the worst row's leaf."""
    sv = S.sv
    out = []
    aB = abs(S.B)
    b0 = np.random.default_rng(5).standard_normal((S.l.n, 1)) * np.sqrt(sv.dc.diag)[:, None]
    b0 = b0 - S.BT @ S.pj(sv.treeT(b0))
    for i, l in enumerate(sv.lv):
        b = b0
        for P in sv.P[:i]:
            b = P.T @ b
        x = np.zeros_like(b)
        if i == len(sv.lv) - 1:
            Y = sv.patch[i][0][1]
            x = Y @ (Y.T @ b)
        else:
            y = np.zeros((l.off[-1], 1))
            sv.sweep(l, sv.patch[i], b, x, y)
        own = float((abs(l.G @ x).ravel() / np.maximum((abs(l.G) @ abs(x)).ravel(), 1e-300)).max())
        for P in sv.P[:i][::-1]:
            x = P @ x
        e, sz = abs(S.pj(S.B @ x)).ravel(), (aB @ abs(x)).ravel()
        k = int(e.argmax())
        out.append(dict(level=l.K, leaf_rows=float(np.linalg.norm(e)), against_energy=float(np.linalg.norm(e) / np.linalg.norm(S.l.Dx(x))),
                        worst_row=k % 4, worst_cell=repr(sv.dc.cells[k // 4]), worst_share=float(e[k] / np.linalg.norm(e)),
                        cancel=float(sz[k] / max(e[k], 1e-300)), box=[q.tolist() for q in sv.dc.box[k // 4]]))
        log('leak', out[-1])
    return out
