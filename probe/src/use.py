"""use.py: the leaf system, its load in row form, CG inside the rows."""
import numpy as np, lf, mg, refs
class Sys:
    def __init__(s, pose, L, m, h, ecc, tol=1e-10, ng=4, depth=99, log=None, mgon=True, patch='star', every=False):
        s.S, _, s.d = lf.build(pose, L, m, 100., (0, 0, 0), h, ecc, two=False); s.Lf = lf.Leaf(s.S, s.d, ng=ng); s.nk = s.Lf.nk; s.Dk = s.Lf.D[:s.nk].tocsr(); s.Dkt = s.Dk.T.tocsr(); s.B = s.Lf.B; s.aB = abs(s.B); s.g = s.S.ge; s.ref = refs.drag(3, 7, ecc)
        if mgon: s.M = mg.MG(s.S, s.Lf, tol=tol, depth=depth, log=log, patch=patch, every=every)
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
