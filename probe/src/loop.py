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


def block_cg(S, F, G, limit=30, block=True, stop=1e-10, keep=True, log=None):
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


def direct(S, F, G, log=print):
    """Symmetric indefinite factor (MKL Pardiso, Bunch-Kaufman with weighted matching) of the shifted, scaled system,
    refined with the unshifted operator through the root."""
    l, B, BT, pj = S.l, S.B, S.BT, S.pj
    n, m = l.n, B.shape[0]
    I, J, V = [], [], []
    for D, c in zip(l.D, l.cols):
        I.append(np.repeat(c, len(c)).astype(np.int32)), J.append(np.tile(c, len(c)).astype(np.int32)), V.append((D.T @ D).ravel())
    K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n))
    del I, J, V
    A = K + RAUG * (BT @ B)
    su = 1 / np.sqrt(A.diagonal())
    Bs = B @ sp.diags(su)
    sr = 1 / np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
    As = sp.diags(su) @ A @ sp.diags(su)
    Bs = sp.diags(sr) @ Bs
    M = sp.bmat([[As, Bs.T], [Bs, -1e-9 * sp.identity(m)]], format='csr')
    f, g = F + RAUG * (BT @ G), G
    U, p = np.zeros((n, F.shape[1])), np.zeros((m, F.shape[1]))
    try:
        from pypardiso import PyPardisoSolver
        ps = PyPardisoSolver(mtype=-2)
        T = sp.triu(M, format='csr')
        T.sort_indices()
        for i, v in {1: 1, 2: 2, 8: 2, 10: 13, 11: 1, 13: 1, 21: 1}.items():
            ps.set_iparm(i, v)
        ps.factorize(T)
        solve = lambda r: ps.solve(T, np.asfortranarray(r))
        name = 'mkl pardiso, symmetric indefinite'
    except ImportError:
        from scipy.sparse.linalg import splu
        lu = splu(M.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.01, options=dict(SymmetricMode=True))
        solve = lu.solve
        name = 'superlu'
    fn = np.sqrt((f**2).sum(0) + (g**2).sum(0))
    hist, best = [], None
    for it in range(26):
        BU = B @ U
        r1 = f - S.K(U) - RAUG * (BT @ BU) - BT @ pj(p)
        r2 = pj(g - BU)
        e = float((np.sqrt((r1**2).sum(0) + (r2**2).sum(0)) / fn).max())
        hist.append(e)
        if best is None or e < best[0]:
            best = (e, U.copy(), p.copy())
        if e < 1e-14 or (it > 6 and best[0] > 0.7 * min(hist[:-4])):
            break
        z = solve(np.concatenate([su[:, None] * r1, sr[:, None] * r2]))
        U = U + su[:, None] * z[:n]
        p = pj(p + sr[:, None] * z[n:])
    log('direct', name, ' '.join('%.1e' % e for e in hist))
    return best[1], best[2], dict(solver=name, residual=best[0], rounds=len(hist) - 1)
