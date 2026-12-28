"""Null-space count and solver: film numbers exactly, overlapping patches forward and backward, half lattice exactly."""
import numpy as np, numba as nb, scipy.sparse as sp, scipy.linalg as sl, scipy.sparse.linalg as spl
from concurrent.futures import ThreadPoolExecutor


def listed(S, tol=1e-9):
    """Predicted null vectors on the live unknowns; and which of them the matrix really sends to nought."""
    Z = S.null()[S.act].tocsc(); Z.eliminate_zeros(); Z = Z[:, np.diff(Z.indptr) > 0]; d = S.K.diagonal()
    n = np.sqrt(np.asarray(Z.multiply(Z.multiply(d[:, None])).sum(0)).ravel()); Z = (Z @ sp.diags(1 / n)).tocsc()
    e = np.abs(np.asarray(Z.multiply(S.K @ Z).sum(0)).ravel())
    return Z, e < tol, e


def dense(S):
    d = 1 / np.sqrt(S.K.diagonal()); A = S.K.toarray() * d[:, None] * d[None]; w = sl.eigvalsh(A, overwrite_a=True, driver="evd"); Z, ok, e = listed(S)
    G = (Z.toarray() / d[:, None]); r = np.linalg.matrix_rank(G, tol=1e-9)
    Zl = S.null()[S.act].tocsc()[:, :S.nf * S.M ** 3]; Zl.eliminate_zeros(); Zl = Zl[:, np.diff(Zl.indptr) > 0].toarray(); rl = np.linalg.matrix_rank(Zl / np.linalg.norm(Zl, axis=0), tol=1e-9)
    return w, r, Z.shape[1], e.max(), int(rl)


@nb.njit(cache=True, nogil=True)
def patchfac(th, nth, ptr, idx, dat, dg, pp, pd, zp, zi, zv, rp, ri, ok, ip, fac, ridge, low):
    """Cholesky factor of each patch's own block (scaled; listed vectors inside made stiff; plus the local ridge), rows packed."""
    n = len(dg); nz = len(zp) - 1; pos = np.full(n, -1); seen = np.full(nz, -1)
    for p in range(th, len(pp) - 1, nth):
        d = pd[pp[p]:pp[p + 1]]; m = len(d); A = np.zeros((m, m)); s = np.empty(m)
        for i in range(m): pos[d[i]] = i; s[i] = 1 / np.sqrt(dg[d[i]])
        for i in range(m):
            for q in range(ptr[d[i]], ptr[d[i] + 1]):
                j = pos[idx[q]]
                if j >= 0: A[i, j] = dat[q] * s[i] * s[j]
        for i in range(m):
            for q in range(rp[d[i]], rp[d[i] + 1]):
                z = ri[q]
                if seen[z] == p: continue
                seen[z] = p
                if not ok[z]: continue
                full = True
                for k in range(zp[z], zp[z + 1]):
                    if pos[zi[k]] < 0: full = False; break
                if not full: continue
                for k in range(zp[z], zp[z + 1]):
                    a = pos[zi[k]]
                    for l in range(zp[z], zp[z + 1]):
                        b = pos[zi[l]]; A[a, b] += zv[k] * zv[l] / s[a] / s[b]
        for i in range(m): A[i, i] += ridge
        L = np.linalg.cholesky(A); o = ip[p]
        for i in range(m):
            if L[i, i] ** 2 < 2 * ridge: low[p] += 1
            for j in range(i + 1): fac[o] = L[i, j]; o += 1
        for i in range(m): pos[d[i]] = -1


@nb.njit(cache=True, fastmath=True)
def sweep(ptr, idx, dat, b, x, pp, pd, ip, fac, sc, back):
    n = len(pp) - 1; r = np.empty(30000)
    for q in range(n):
        p = n - 1 - q if back else q; m = pp[p + 1] - pp[p]; d = pd[pp[p]:pp[p + 1]]; o = ip[p]
        for i in range(m):
            v = 0.
            for k in range(ptr[d[i]], ptr[d[i] + 1]): v += dat[k] * x[idx[k]]
            r[i] = (b[d[i]] - v) * sc[d[i]]
        for i in range(m):
            v = 0.
            for j in range(i): v += fac[o + j] * r[j]
            r[i] = (r[i] - v) / fac[o + i]; o += i + 1
        for i in range(m - 1, -1, -1):
            o -= i + 1; r[i] /= fac[o + i]; v = r[i]
            for j in range(i): r[j] -= fac[o + j] * v
        for i in range(m): x[d[i]] += r[i] * sc[d[i]]


class Fact:
    """Exact solve of a symmetric matrix made definite by the penalties on its known null vectors."""
    def __init__(s, A, Z=None, ridge=1e-11):
        s.s = 1 / np.sqrt(A.diagonal()); B = (sp.diags(s.s) @ A @ sp.diags(s.s)).tocsr()
        if Z is not None: Y = (sp.diags(1 / s.s) @ Z).tocsr(); B = B + Y @ Y.T
        B = (B + ridge * sp.identity(B.shape[0])).toarray(order="F"); s.L = sl.cholesky(B, lower=True, overwrite_a=True, check_finite=False)
    def __call__(s, b): t = s.s if b.ndim == 1 else s.s[:, None]; return t * sl.cho_solve((s.L, True), t * b, check_finite=False)


class Solver:
    def __init__(s, S, wide=3, stride=1, ridge=1e-9, by='place', coarse=True):
        K = S.K; s.K, s.S = K, S; nf, nl, M = S.nf, S.nl, S.M; s.d = K.diagonal(); s.sc = 1 / np.sqrt(s.d); Z, ok, _ = listed(S); s.listed = (len(ok), int(ok.sum()))
        ph = np.nonzero(S.act >= nf * nl)[0]; s.ph = ph; A = K[ph][:, ph].tocsr()
        g = S.act[ph] - nf * nl; key = g // S.na * S.ns + S.asol[g % S.na]; o = np.argsort(-A.diagonal(), kind='stable'); pin = o[np.unique(key[o], return_index=True)[1]]; dd = np.zeros(len(ph)); dd[pin] = A.diagonal()[pin]
        s.F = Fact((A + sp.diags(dd)).tocsr(), None, ridge)
        # patches: unknowns of all fields met by the gradients of wide^3 neighbouring scalars
        P = S.null()[S.act].tocsc()[:, :nf * M ** 3]; I = np.arange(M ** 3).reshape(M, M, M); lists = []; seenk = set()
        for i in np.ndindex(*[len(range(1 - wide - 4 * S.two, M + 2 * S.two, stride))] * 3):
            w0 = 1 - wide - 4 * S.two; a = [np.arange(w0 + k * stride, w0 + wide + k * stride) for k in i]; n, n2 = [I[np.ix_(*[q[(q >= 0) & (q < M)] for q in (a[k] + o[k] for k in range(3))])].ravel() for o in (np.zeros(3, int), np.round(S.s2 / S.h).astype(int))]; n = np.concatenate([(n2 if S.fg[f] else n) + f * M ** 3 for f in range(nf)])
            if not len(n): continue
            for n in ([n] if by == 'place' else np.split(n, nf)):
                c = np.unique(np.concatenate([P.indices[P.indptr[q]:P.indptr[q + 1]] for q in n]))
                if len(c) and c.tobytes() not in seenk: seenk.add(c.tobytes()); lists.append(c)
        s.pp = np.r_[0, np.cumsum([len(c) for c in lists])]; s.pd = np.concatenate(lists); m = np.diff(s.pp); s.ip = np.r_[0, np.cumsum(m * (m + 1) // 2)]
        s.inv = np.empty(s.ip[-1]); bad = np.zeros(len(m), np.int64); R = Z.tocsr()
        with ThreadPoolExecutor(S.threads) as ex: list(ex.map(lambda t: patchfac(t, S.threads, K.indptr, K.indices, K.data, s.d, s.pp, s.pd, Z.indptr, Z.indices, Z.data, R.indptr, R.indices, ok, s.ip, s.inv, ridge, bad), range(S.threads)))
        free = np.ones(S.nd, bool); free[s.pd] = False; s.lost = int(free[S.act < nf * nl].sum()); assert s.lost == 0, s.lost; s.npatch, s.big, s.bad = len(m), int(m.max()), int(bad.sum())
        s.C = None
        if coarse:
            Mc = M; idx = np.arange(Mc ** 3).reshape(Mc, Mc, Mc); Wb = sp.lil_matrix((M, Mc)); Wm = sp.lil_matrix((M, Mc))
            for c in range(Mc):
                for k, v in enumerate((.25, .75, .75, .25)):
                    if 0 <= 2 * c - 2 + k < M: Wb[2 * c - 2 + k, c] = v
                for k, v in enumerate((.5, 1., .5)):
                    if 0 <= 2 * c - 2 + k < M: Wm[2 * c - 2 + k, c] = v
            Wb, Wm = Wb.tocsr(), Wm.tocsr(); one = sp.block_diag([sp.kron(sp.kron(Wm if a == 0 else Wb, Wm if a == 1 else Wb), Wm if a == 2 else Wb) for a in range(3)])
            Pc = sp.block_diag([one] * nf + [sp.identity(nf * S.na)]).tocsr()[S.act].tocsc(); keep = np.diff(Pc.indptr) > 0; s.P = Pc[:, keep].tocsr(); Kc = (s.P.T @ K @ s.P).tocsr()
            Zc = S.null(2 * S.h)[keep].tocsc(); Zc.eliminate_zeros(); Zc = Zc[:, np.diff(Zc.indptr) > 0]; dc = Kc.diagonal(); lv = dc > 0; assert lv.all()
            n = np.sqrt(np.asarray(Zc.multiply(Zc.multiply(dc[:, None])).sum(0)).ravel()); Zc = (Zc @ sp.diags(1 / n)).tocsc(); e = np.abs(np.asarray(Zc.multiply(Kc @ Zc).sum(0)).ravel())
            s.cl = float(e.max()); s.nc = Kc.shape[0]; s.C = Fact(Kc, Zc[:, e < 1e-9], ridge)

    def film(s, b, x): x[s.ph] += s.F((b - s.K @ x)[s.ph])

    def M(s, b):
        K = s.K; x = np.zeros(len(b)); s.film(b, x); a = (K.indptr, K.indices, K.data, b, x, s.pp, s.pd, s.ip, s.inv, s.sc); sweep(*a, False)
        if s.C is not None: x += s.P @ s.C(s.P.T @ (b - K @ x))
        sweep(*a, True); s.film(b, x); return x

    def cg(s, b, tol=1e-8, most=300):
        x = np.zeros(len(b)); r = b.copy(); z = s.M(r); p = z.copy(); rz = r @ z; r0 = rz; al, be = [], []; it = 0; hist = [1.]
        while it < most:
            q = s.K @ p; a = rz / (p @ q); x += a * p; r -= a * q; z = s.M(r); rn = r @ z; it += 1; al.append(a); be.append(rn / rz); hist.append(float(np.sqrt(abs(rn / r0))))
            if hist[-1] < tol: break
            p = z + rn / rz * p; rz = rn
        al, be = np.array(al), np.array(be); T = np.diag(1 / al + np.r_[0, be[:-1] / al[:-1]]); k = np.arange(len(al) - 1); T[k, k + 1] = T[k + 1, k] = np.sqrt(np.abs(be[:-1])) / al[:-1]; w = np.linalg.eigvalsh(T)
        return x, it, float(w[0]), float(w[-1]), hist


def direct(S, B, big=16000, ridge=1e-11, more=4):
    """Exact answers for the columns of B: dense factor with the listed vectors made stiff, else a sparse factor with a tiny ridge; residual returned."""
    if S.nd <= big: Z, ok, _ = listed(S); f = Fact(S.K, Z[:, ok], ridge)
    else:
        from pypardiso import PyPardisoSolver
        d = 1 / np.sqrt(S.K.diagonal()); U = sp.triu(S.K, format="csr"); U.data *= np.repeat(d, np.diff(U.indptr)) * d[U.indices]; U.setdiag(1 + 1e-11); U.sort_indices(); P = PyPardisoSolver(mtype=-2); P.factorize(U); P.set_phase(33)
        f = lambda b: d[:, None] * P._call_pardiso(U, np.asfortranarray(d[:, None] * b)).reshape(b.shape, order="A")
        f.P, f.U = P, U; S.factor = P.get_iparm(18) if hasattr(P, "get_iparm") else 0
    x = f(B)
    for _ in range(more): x = x + f(B - S.K @ x)
    return x, float(np.max(np.linalg.norm(S.K @ x - B, axis=0) / np.linalg.norm(B, axis=0)))


def solve(V, b, xs, BB, sc, en, etol=1e-6, ftol=1e-3, most=150, x0=None, stop=None, tight=0.):
    """Conjugate directions; at each step the true energy of the error over en and the largest force error over sc. Steps to each line."""
    x = np.zeros(len(b)) if x0 is None else x0.copy(); r = b - V.K @ x; it = 0; H = []; p = None
    while True:
        e = xs - x; H.append((float(abs(e @ r) / en), float(np.max(np.abs(BB.T @ e) / sc)))); z = V.M(r); rz = r @ z; H[-1] += (float(abs(rz) / en),)
        if tight and H[-1][2] < tight: break
        if it >= most or (H[-1][0] < etol and H[-1][1] < ftol) if stop is None else (it >= most or H[-1][0] < stop): break
        p = z if p is None else z + rz / ro * p; q = V.K @ p; a = rz / (p @ q); x += a * p; r -= a * q; ro = rz; it += 1
    e = [h[0] for h in H]; f = [h[1] for h in H]; ie = next((i for i, v in enumerate(e) if v < etol), -1); fi = next((i for i in range(len(f)) if max(f[i:]) < ftol), -1)
    return x, dict(energy=ie, force=fi, last=H[-1], hist=[[float("%.2e" % v) for v in h] for h in H[:: max(1, len(H) // 30)]])


def spread(V, m=40, seed=0):
    """Smallest and largest value of the preconditioned matrix, from m steps with a random load."""
    b = V.K @ np.random.default_rng(seed).normal(size=len(V.d)); r = b.copy(); z = V.M(r); p = z.copy(); rz = r @ z; r0 = rz; al, be = [], []
    for _ in range(m):
        q = V.K @ p; a = rz / (p @ q); r = r - a * q; z = V.M(r); rn = r @ z; al.append(a); be.append(rn / rz); p = z + rn / rz * p; rz = rn
        if abs(rz / r0) < 1e-20: break
    al, be = np.array(al), np.array(be); T = np.diag(1 / al + np.r_[0, be[:-1] / al[:-1]]); k = np.arange(len(al) - 1); T[k, k + 1] = T[k + 1, k] = np.sqrt(np.abs(be[:-1])) / al[:-1]; w = np.linalg.eigvalsh(T); return float(w[0]), float(w[-1]), len(al)
