"""use.py: the leaf system, its load in row form, CG inside the rows."""
import numpy as np, scipy.sparse as sp, lf, mg, refs, split as splitmod
def balance(S, Lf):
    """Net rows whose sum over all leaves is zero for every function (the volume quadrature leaves a remainder: it is not a sum of face fluxes). The remainder of a function
    is taken off the leaves that carry it, in proportion to their volume. Returns the size of what was taken off, against each function's own energy."""
    v = S.piv[:, 0]; nl = len(v); D = Lf.D[:Lf.nk].tocoo(); P = sp.csr_matrix((np.ones(D.nnz), (D.row // 81, D.col)), (nl, Lf.n)); P.sum_duplicates(); P.data[:] = 1; w = sp.diags(np.sqrt(v)); C = Lf.B.tocsr()[::4]
    e = np.asarray(C.T @ np.sqrt(v)); V = np.asarray(P.T @ v); X = (sp.diags(np.sqrt(v)) @ P @ sp.diags(e / V)).tocoo(); B = (Lf.B - sp.csr_matrix((X.data, (4 * X.row, X.col)), Lf.B.shape)).tocsr()
    C = B[::4]; e2 = np.asarray(C.T @ np.sqrt(v)); X = (sp.diags(np.sqrt(v)) @ P @ sp.diags(e2 / V)).tocoo(); B = (B - sp.csr_matrix((X.data, (4 * X.row, X.col)), B.shape)).tocsr()
    Lf.B = B; Lf.Bt = B.T.tocsr(); Lf.D = sp.vstack([Lf.D[:Lf.nk], np.sqrt(Lf.r) * B]).tocsc(); Lf.D.sort_indices(); Lf.Dt = Lf.D.T; Lf.diag = np.asarray(Lf.D.multiply(Lf.D).sum(0)).ravel(); q = np.abs(e) / np.sqrt(V * Lf.kdiag); return [float(np.median(q)), float(q.max())]
class Sys:
    def __init__(s, pose, L, m, h, ecc, tol=1e-10, ng=4, depth=99, log=None, mgon=True, patch='star', every=False, split=False, null='keep', bal=False):
        s.S, _, s.d = lf.build(pose, L, m, 100., (0, 0, 0), h, ecc, two=False); s.Lf, s.pieces = splitmod.split(s.S, s.d, ng) if split else (lf.Leaf(s.S, s.d, ng=ng), []); s.eps0 = balance(s.S, s.Lf) if bal else None; s.nk = s.Lf.nk; s.Dk = s.Lf.D[:s.nk].tocsr(); s.Dkt = s.Dk.T.tocsr(); s.B = s.Lf.B; s.aB = abs(s.B); s.g = s.S.ge; s.ref = refs.drag(3, 7, ecc)
        if mgon: s.M = mg.MG(s.S, s.Lf, tol=tol, depth=depth, log=log, patch=patch, every=every, null=null)
    def rowerr(s, u, g): e = s.S.proj(s.B @ u) - g; n = np.linalg.norm; return dict(over_g=float(n(e) / n(g)) if n(g) else None, natural=float(n(e) / n(s.aB @ abs(u) + abs(g))))
def cg(M, b, steps, y0=None, coarse=True, tol=1e-12, x0=None, cb=None):
    """load D'b, start y0 = D x0. Energy-stable CG with the cycle; returns x, y, Ritz values, r'z history. All vectors in the row space (y) and the unknowns (x)."""
    y = np.zeros_like(b) if y0 is None else y0.copy(); x = 0. if x0 is None else x0.copy(); r = b - y; xz, z = M.cycle(r, coarse); p, xp = z.copy(), xz.copy(); rz = r @ z; h = [rz]; al = []; be = []; hist = []
    for k in range(steps):
        pp = p @ p; a = rz / pp; y += a * p; x = x + a * xp; r = r - a * p; xz, z = M.cycle(r, coarse); rn = r @ z; al.append(a); be.append(rn / rz); h.append(rn); hist.append(a * rz)
        if cb: cb(k + 1, x, y)
        if not rn > tol**2 * h[0]: break
        p = z + rn / rz * p; xp = xz + rn / rz * xp; rz = rn
    n = len(al); J = np.zeros((n, n))
    for i in range(n):
        J[i, i] = 1 / al[i] + (be[i - 1] / al[i - 1] if i else 0)
        if i + 1 < n: J[i, i + 1] = J[i + 1, i] = np.sqrt(max(be[i], 0)) / al[i]
    return x, y, np.linalg.eigvalsh(J), np.array(h), np.array(hist)

def lanczos(M, nk, steps, seed=0, coarse=True):
    """extreme Ritz pairs of the cycle on its own range, full reorthogonalisation twice; returns values and vectors in the row space"""
    v = np.random.default_rng(seed).standard_normal(nk); v = M.cycle(v, coarse, False)[1]; v = M.cycle(v, coarse, False)[1]; v /= np.linalg.norm(v); V = [v]; al = []; be = []
    for k in range(steps):
        w = M.cycle(V[-1], coarse, False)[1]; al.append(w @ V[-1]); A = np.array(V)
        for _ in range(2): w = w - A.T @ (A @ w)
        b = np.linalg.norm(w)
        if b < 1e-12: break
        be.append(b); V.append(w / b)
    n = len(al); ev, U = np.linalg.eigh(np.diag(al) + np.diag(be[:n - 1], 1) + np.diag(be[:n - 1], -1)); res = np.abs(U[-1]) * be[n - 1] if len(be) >= n else np.zeros(n); return ev, np.array(V[:n]).T @ U[:, :6], res
def where(Y, v):
    """where a field (row space) lives: shares of its energy by leaf"""
    S = Y.S; e = (v**2).reshape(-1, 81).sum(1); e /= e.sum(); lv = np.array([k for k, x in S.leaf]); rel = S.piv[:, 0] / (S.h0 / 2.**lv)**3; o = np.argsort(-e)
    return dict(level=[float(e[lv == k].sum()) for k in range(S.L + 1)], small=float(e[rel < 1e-3].sum()), leaves_half=int(np.searchsorted(np.cumsum(e[o]), .5) + 1), leaves_90=int(np.searchsorted(np.cumsum(e[o]), .9) + 1), top=[[float(e[i]), int(lv[i]), float(rel[i])] for i in o[:4]])
def load(Y):
    """b with D_K' b = f: leaf by leaf from the leaf's own load, b = (its root)^-T (its load), minimum norm"""
    return Y.Lf.bload
