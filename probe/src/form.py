"""Whole room, potential form: assembly on a lattice of flat-topped cells, patches, levels, conjugate steps. Function lists as (degrees of the 14 gap factors, degree of the film scalar)."""
import itertools, time
import numpy as np, numba as nb, scipy.linalg as sl
from scipy.linalg import lapack
import cell3
from cell3 import comp, EX, IX, PAIR, lin, grad, rec, monos, leg

jit = nb.njit(cache=False, fastmath=True)
PI = np.array([(i, j, k) for k in range(20) for i, j in PAIR[k]]); CUTN = {n: int((PI[:, 2] < n).sum()) for n in (10, 20)}


@jit
def _mul(a, b, c, P):
    for q in range(len(P)):
        i, j, k = P[q]
        for t in range(a.shape[1]): c[k, t] += a[i, t] * b[j, t]


def mul(a, b, n=20):
    sh = np.broadcast_shapes(a.shape[1:], b.shape[1:]); c = np.zeros((n,) + sh); f = lambda q: np.ascontiguousarray(np.broadcast_to(q[:n], (n,) + sh)).reshape(n, -1); r = c.reshape(n, -1); _mul(f(a), f(b), r, PI[:CUTN[n]]); return c


cell3.mul = mul
x_, o_ = -1, 0
LISTS = {'50': ((2,) + (x_,) * 13, 3), '53': ((2,) + (x_,) * 11 + (o_, x_), 3), '90': ((2, 1, 1, 1) + (o_,) * 8 + (x_, x_), -1), '110': ((2, 1, 1, 1) + (o_,) * 8 + (x_, x_), 3), '80': ((3,) + (x_,) * 13, 3), '59': ((2, o_, o_, o_) + (x_,) * 10, 3), '86': ((2, 1, 1, 1) + (x_,) * 10, 3), '53z': ((2, x_, x_, x_, o_) + (x_,) * 9, 3), '53t': ((2,) + (x_,) * 7 + (o_,) + (x_,) * 5, 3), '65': ((2,) + (x_,) * 13, 4)}


def local(sc, X, full, win=None, wt='s'):
    """lifts for six motions (10, 3, 6, n), gap factors x square weight (10, 14 or 1, n), film vector (10, 3, n)."""
    w, p = sc.pot(X); it = rec(w + p); nm = getattr(sc, 'nm', 6); sp, sw = mul(p, it), mul(w, it); s2 = mul(sp, sp); H3 = 3 * s2 - 2 * mul(s2, sp); H = H3[:10]; L = np.zeros((10, 3, nm, len(X))); x = [lin(X, d, sc.c[d])[:10] for d in range(3)]; R = sum(mul(q, q, 10) for q in x)
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3; L[:, i, k] = -.5 * mul(H, x[j], 10); L[:, j, k] = .5 * mul(H, x[i], 10); L[:, k, 3 + k] = -.5 * mul(H, R, 10)
    if nm > 6: q = sc.loop(X); L[:, :, 6] = np.stack([mul(H, v, 10) for v in q], 1)       # the free number of a loop inside the solid
    b = mul(sp, sw, 10) if wt == 's' else it[:10]; B = mul(b, b, 10);      # 's': shares s (1 - s); 'd': 1 / (sum of the wall fields), slope 1 at every wall, no decay far from the body
    V = np.stack(grad(H3), 1); one = np.zeros((10, len(X))); one[0] = 1; F = [one]
    if win:      # film vector times a smooth window in the sum of the two distances
        z3 = np.zeros((20, 1)); z3[0] = 1; g = rec(mul(mul(p, sw), z3))[:10]; u = np.clip((g[0] - win[0]) / (win[1] - win[0]), 0, 1); i = (u > 0) & (u < 1); V = mul(V, comp(g, [1 - 3 * u ** 2 + 2 * u ** 3, (-6 * u + 6 * u ** 2) / (win[1] - win[0]) * i, (-3 + 6 * u) / (win[1] - win[0]) ** 2 * i], 10)[:, None], 10)
    if full:
        z3 = np.zeros((20, 1)); z3[0] = 1; G = rec(mul(mul(p, sw), z3)); n = grad(rec(p)); gg = sum(mul(q, q, 10) for q in grad(G)); q1 = gg.copy(); q1[0] += 1; T = mul(gg, rec(q1, 10), 10); z = sp[:10] - sw[:10]; g = G[:10]; Gn = [mul(g, q, 10) for q in n]; ig = rec(g, 10)
        F = [one] + Gn + [z] + [mul(z, q, 10) for q in Gn] + [T] + [mul(T, q, 10) for q in Gn] + [ig, mul(z, ig, 10)]
    return L, np.stack([mul(f, B, 10) for f in F], 1), V


@jit
def prod2(f, m, H):
    H[0] = 2 * (f[0] * m[4] + f[4] * m[0] + f[1] * m[1]); H[1] = f[0] * m[5] + f[5] * m[0] + f[1] * m[2] + f[2] * m[1]; H[2] = f[0] * m[6] + f[6] * m[0] + f[1] * m[3] + f[3] * m[1]
    H[3] = 2 * (f[0] * m[7] + f[7] * m[0] + f[2] * m[2]); H[4] = f[0] * m[8] + f[8] * m[0] + f[2] * m[3] + f[3] * m[2]; H[5] = 2 * (f[0] * m[9] + f[9] * m[0] + f[3] * m[3])


@jit
def addrow(D, r0, c, k, H, w):
    """strain rows of curl(phi e_k): 2 e : e = sum of squares."""
    xx, xy, xz, yy, yz, zz = H[0], H[1], H[2], H[3], H[4], H[5]; r = 1.4142135623730951 * w
    if k == 0: D[r0 + 1, c] += r * yz; D[r0 + 2, c] -= r * yz; D[r0 + 3, c] += w * xz; D[r0 + 4, c] -= w * xy; D[r0 + 5, c] += w * (zz - yy)
    elif k == 1: D[r0, c] -= r * xz; D[r0 + 2, c] += r * xz; D[r0 + 3, c] -= w * yz; D[r0 + 4, c] += w * (xx - zz); D[r0 + 5, c] += w * xy
    else: D[r0, c] += r * xy; D[r0 + 1, c] -= r * xy; D[r0 + 3, c] += w * (yy - xx); D[r0 + 4, c] += w * yz; D[r0 + 5, c] -= w * xz


@jit
def one_d(x, c, h, T):
    """T[e, i]: Taylor coefficients of (weight) x ((x - c) / h)^e."""
    u = (x - c) / h; a = abs(u); t = min(max((.75 - a) * 2, 0.), 1.); s = -2 * np.sign(u) / h; i = 1. if .25 < a < .75 else 0.
    T[0, 0] = 3 * t * t - 2 * t ** 3; T[0, 1] = (6 * t - 6 * t * t) * s * i; T[0, 2] = (3 - 6 * t) * 4 / (h * h) * i
    for e in range(1, T.shape[0]): T[e, 0] = u * T[e - 1, 0]; T[e, 1] = u * T[e - 1, 1] + T[e - 1, 0] / h; T[e, 2] = u * T[e - 1, 2] + T[e - 1, 1] / h


@jit
def mono(T, e, E2, m):
    for q in range(10): m[q] = T[0, e[0], E2[q, 0]] * T[1, e[1], E2[q, 1]] * T[2, e[2], E2[q, 2]]


@jit
def rows(X, r, L, FB, V, cen, h, tf, te, ve, E2, D, D0):
    """D: strain rows of all functions of the cells `cen`; D0: of the lifts."""
    n, ns, nv = len(r), len(tf), len(ve); m = 3 * ns + nv; T = np.zeros((3, 6, 3)); M = np.empty(10); H = np.empty(6)
    for p in range(n):
        for k in range(3):
            for j in range(L.shape[2]): prod2(L[:, k, j, p], ONE, H); addrow(D0, 6 * p, j, k, H, r[p])
        for a in range(len(cen)):
            for d in range(3): one_d(X[p, d], cen[a, d], h, T[d])
            for i in range(ns):
                mono(T, te[i], E2, M); prod2(FB[:, tf[i], p], M, H)
                for k in range(3): addrow(D, 6 * p, a * m + k * ns + i, k, H, r[p])
            for i in range(nv):
                mono(T, ve[i], E2, M)
                for k in range(3): prod2(V[:, k, p], M, H); addrow(D, 6 * p, a * m + 3 * ns + i, k, H, r[p])


ONE = np.array([1.] + [0.] * 9)


@jit
def curls(X, L, FB, V, cen, h, tf, te, ve, E2, D, D0):
    """speeds of the same functions: first derivatives of the potentials."""
    n, ns, nv = len(X), len(tf), len(ve); m = 3 * ns + nv; T = np.zeros((3, 6, 3)); M = np.empty(10); g = np.empty(3)
    def put(D, p, c, k, g):
        i, j = (k + 1) % 3, (k + 2) % 3; D[3 * p + i, c] += g[j]; D[3 * p + j, c] -= g[i]
    for p in range(n):
        for k in range(3):
            for j in range(L.shape[2]): put(D0, p, j, k, L[1:4, k, j, p])
        for a in range(len(cen)):
            for d in range(3): one_d(X[p, d], cen[a, d], h, T[d])
            for i in range(ns):
                mono(T, te[i], E2, M); f = FB[:, tf[i], p]
                for d in range(3): g[d] = f[0] * M[1 + d] + f[1 + d] * M[0]
                for k in range(3): put(D, p, a * m + k * ns + i, k, g)
            for i in range(nv):
                mono(T, ve[i], E2, M)
                for k in range(3):
                    f = V[:, k, p]
                    for d in range(3): g[d] = f[0] * M[1 + d] + f[1 + d] * M[0]
                    put(D, p, a * m + 3 * ns + i, k, g)


OFF = [o for o in itertools.product((-1, 0, 1), repeat=3) if o >= (0, 0, 0)]; OI = {o: i for i, o in enumerate(OFF)}


OWN = False


class Level:
    """cells (integers), blocks K[i, o] = K(cell i, cell i + OFF[o])."""
    def __init__(s, cells, m, nm=6):
        s.cells = cells; s.ix = {c: i for i, c in enumerate(cells)}; s.m = m; n = len(cells); s.nbr = np.array([[s.ix.get(tuple(np.add(c, o)), -1) for o in OFF] for c in cells]); s.K = np.zeros((n, 14, m, m)); s.nm = nm; s.b = np.zeros((n, m, nm))

    def orth(s, rho=1e-10):
        """each function of size one (OWN: each cell's functions orthonormal, ridge inside); s.T[i] turns new unknowns into old: old = T new."""
        n, m = len(s.cells), s.m; s.T = np.empty((n, m, m))
        for i in range(n):
            if not OWN: d = np.diag(s.K[i, 0]); s.T[i] = np.diag(np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.)); continue
            A = s.K[i, 0]; d = 1 / np.sqrt(np.maximum(np.diag(A), 1e-300)); d[np.diag(A) <= 0] = 0; A = A * d * d[:, None]; A[np.diag_indices(m)] += np.where(d > 0, rho, 1.); L = np.linalg.cholesky((A + A.T) / 2); s.T[i] = d[:, None] * sl.solve_triangular(L, np.eye(m), lower=True).T
        for i in range(n):
            for o in range(14):
                j = s.nbr[i, o]
                if j >= 0: s.K[i, o] = s.T[i].T @ s.K[i, o] @ s.T[j]
            A = s.K[i, 0]; s.K[i, 0] = (A + A.T) / 2 + rho * np.eye(m); s.b[i] = s.T[i].T @ s.b[i]

    def patches(s, bits=32):
        s.half = bits == 16; s.C = np.array([sl.solve_triangular(np.linalg.cholesky(s.K[i, 0]), np.eye(s.m), lower=True).T for i in range(len(s.cells))]) if s.half else None; s.pt = []; c = np.array(s.cells); m = s.m; lo, hi = c.min(0), c.max(0); seen = set()
        for q in itertools.product(*[range(lo[d], max(hi[d], lo[d] + 1)) for d in range(3)]):
            g = tuple(s.ix[x] for x in itertools.product(*[(k, k + 1) for k in q]) if x in s.ix)
            if not g or g in seen: continue
            seen.add(g); A = np.zeros((len(g) * m,) * 2)
            for a, i in enumerate(g):
                for b, j in enumerate(g):
                    o = OI.get(tuple(np.subtract(s.cells[j], s.cells[i])))
                    if o is not None: A[a * m:(a + 1) * m, b * m:(b + 1) * m] = s.K[i, o]; A[b * m:(b + 1) * m, a * m:(a + 1) * m] = s.K[i, o].T
            
            if bits == 16:                  # the patch in each cell's own orthonormal functions, a ridge of 1e-5: it only steers
                C = s.C[list(g)]; k = len(g)
                for u in range(k):
                    for v in range(k): A[u * m:(u + 1) * m, v * m:(v + 1) * m] = C[u].T @ A[u * m:(u + 1) * m, v * m:(v + 1) * m] @ C[v]
                A = (A + A.T) / 2; A[np.diag_indices(len(A))] += 1e-5
            L = np.linalg.cholesky(A); f = L.astype(np.float32, order='F') if bits == 32 else L.astype(np.float16).astype(np.float32, order='F'); R, info = lapack.strttf(f, uplo='L'); assert info == 0; s.pt.append((np.array(g), R))
        s.bytes = dict(matrix=int((s.nbr >= 0).sum()) * m * m * 8, patches=sum(r.nbytes for _, r in s.pt) * bits // 32, transfers=s.T.nbytes + (s.C.nbytes if s.half else 0))

    def sweep(s, r, x, back):
        m = s.m
        for g, R in (s.pt[::-1] if back else s.pt):
            y = (np.einsum('iab,iak->ibk', s.C[g], r[g]) if s.half else r[g]).reshape(len(g) * m, -1); q = np.abs(y).max(0); q[q == 0] = 1; z, info = lapack.spftrs(len(y), R, np.asfortranarray((y / q).astype(np.float32)), uplo='L'); z = (z.astype(float) * q).reshape(len(g), m, -1); z = np.einsum('iab,ibk->iak', s.C[g], z) if s.half else z; x[g] += z; push(s.K, s.nbr, s.rev, g, z, r)

    def close(s):
        s.rev = np.full((len(s.cells), 14), -1)
        for i in range(len(s.cells)):
            for o in range(1, 14):
                if s.nbr[i, o] >= 0: s.rev[s.nbr[i, o], o] = i

    def apply(s, x): y = np.zeros_like(x); push(s.K, s.nbr, s.rev, np.arange(len(x)), np.ascontiguousarray(x), y); return -y


@jit
def push(K, nbr, rev, g, z, r):
    """r -= K[:, g] z"""
    m, q = z.shape[1], z.shape[2]
    for a in range(len(g)):
        i = g[a]
        for o in range(14):
            j = rev[i, o] if o else i
            if j >= 0:                      # row j, block K[j, o] stands left of column i
                A = K[j, o]
                for u in range(m):
                    for v in range(m):
                        f = A[u, v]
                        for k in range(q): r[j, u, k] -= f * z[a, v, k]
            if o and nbr[i, o] >= 0:
                j = nbr[i, o]; A = K[i, o]
                for v in range(m):
                    for u in range(m):
                        f = A[v, u]
                        for k in range(q): r[j, u, k] -= f * z[a, v, k]


class Room:
    def __init__(s, sc, h, org, lst='50', n=5, beta=3., eps=.3, log=print, win=None, wt='s'):
        t0 = time.time(); deg, vec = LISTS[lst]; s.wt = wt; s.sc, s.h, s.org = sc, h, np.array(org, float); s.win = win and (win[0] * h, win[1] * h); s.full = max(deg[1:]) >= 0
        lo, hi = np.floor((sc.r0 - s.org) / h - .5).astype(int) - 1, np.ceil((sc.r1 - s.org) / h + .5).astype(int) + 1
        cells = [c for c in itertools.product(*[range(lo[d], hi[d] + 1) for d in range(3)]) if sc.vol(s.org + h * (np.array(c) - .25), s.org + h * (np.array(c) + 1.25)) > 1e-12]
        term = [(f, e) for f in range(14) for e in monos(deg[f])] if max(deg) >= 0 else []; s.tf = np.array([f for f, _ in term], int); s.te = np.array([e for _, e in term], int).reshape(-1, 3); s.ve = np.array(monos4(vec), int).reshape(-1, 3); s.ns, s.nv = len(s.tf), len(s.ve); m = s.m = 3 * s.ns + s.nv; s.E2 = np.array(EX[:10])
        nm = getattr(sc, 'nm', 6); A = s.lv0 = Level(cells, m, nm); s.e0 = np.zeros((nm, nm)); s.pts = np.zeros(len(cells)); s.np = 0; s.tpot = 0.; s.vol = 0.
        for q in itertools.product(*[range(2 * lo[d] - 1, 2 * hi[d] + 2) for d in range(3)]):
            a, b = s.org + h * (np.array(q) / 2 + .25), s.org + h * (np.array(q) / 2 + .75)
            if sc.vol(a, b) <= 1e-14: continue
            act = [A.ix[c] for c in itertools.product(*[(k // 2,) if k % 2 == 0 else (k // 2, k // 2 + 1) for k in q]) if c in A.ix]; P, W = sc.rule(a, b, n, beta, eps)
            if not len(W): continue
            s.np += len(W); s.vol += W.sum(); s.pts[act] += len(W) / len(act); cen = s.org + h * (np.array([cells[i] for i in act]) + .5); N = len(act) * m; KK = np.zeros((N, N)); bb = np.zeros((N, nm)); ch = 400
            for i in range(0, len(W), ch):
                X = P[i:i + ch]; r = np.sqrt(W[i:i + ch]); t = time.time(); L, FB, V = local(sc, X, s.full, s.win, s.wt); s.tpot += time.time() - t; D = np.zeros((6 * len(r), N)); D0 = np.zeros((6 * len(r), nm)); rows(X, r, L, FB, V, cen, h, s.tf, s.te, s.ve, s.E2, D, D0); s.e0 += D0.T @ D0; KK += D.T @ D; bb += D.T @ D0
            for u, i in enumerate(act):
                A.b[i] += bb[u * m:(u + 1) * m]
                for v, j in enumerate(act):
                    o = OI.get(tuple(np.subtract(cells[j], cells[i])))
                    if o is not None: A.K[i, o] += KK[u * m:(u + 1) * m, v * m:(v + 1) * m]
        s.t_asm = time.time() - t0; log('cells %d unknowns %d points %d assembly %.0f s (fields %.0f)' % (len(cells), len(cells) * m, s.np, s.t_asm, s.tpot), flush=True)

    def shift(s, d):
        """coefficients about a child's centre of the parent's monomials ((x - C) / h)^e, C = c + d h."""
        m = s.m; S = np.zeros((m, m)); mon = {}
        def fillin(cols, base):
            for j, (key, e) in enumerate(cols):
                for f in itertools.product(*[range(k + 1) for k in e]):
                    i = cols.index((key, f)); S[base + i, base + j] = np.prod([comb(e[k], f[k]) * (-d[k]) ** (e[k] - f[k]) for k in range(3)])
        sc = [(int(f), tuple(int(v) for v in e)) for f, e in zip(s.tf, s.te)]
        for k in range(3): fillin(sc, k * s.ns)
        fillin([(0, tuple(int(v) for v in e)) for e in s.ve], 3 * s.ns); return S

    def levels(s, bits=32, least=30, levels=True):
        t0 = time.time(); s.lv = [s.lv0]; A = s.lv0; A.orth(); s.T0 = A.T.copy() if OWN else np.array([np.diag(t) for t in A.T]); A.close(); A.patches(bits); w = 1
        while levels and len(A.cells) > least:
            par = [tuple(k // 2 for k in c) for c in A.cells]; C = Level(sorted(set(par)), s.m, s.lv0.nm); S = {}; A.P = np.empty((len(A.cells), s.m, s.m)); A.par = np.array([C.ix[p] for p in par])
            for i, c in enumerate(A.cells):
                o = tuple(k % 2 for k in c)
                if o not in S: S[o] = s.shift([w * (.5 - k) for k in o])       # parent's centre minus the child's, in h
                A.P[i] = np.linalg.solve(A.T[i] + np.diag(np.diag(A.T[i]) == 0), S[o])
            for i in range(len(A.cells)):
                C.b[A.par[i]] += A.P[i].T @ A.b[i]
                for o in range(14):
                    j = A.nbr[i, o]
                    if j < 0: continue
                    Q = A.P[i].T @ A.K[i, o] @ A.P[j]; I, J = A.par[i], A.par[j]; O = tuple(np.subtract(C.cells[J], C.cells[I]))
                    if O == (0, 0, 0): C.K[I, 0] += Q if o == 0 else Q + Q.T
                    elif O in OI: C.K[I, OI[O]] += Q
                    else: C.K[J, OI[tuple(-k for k in O)]] += Q.T
            C.orth(); C.close()
            for i in range(len(A.cells)): A.P[i] = A.P[i] @ C.T[A.par[i]]
            A.bytes['transfers'] = A.P.nbytes + (A.C.nbytes if A.half else 0); del A.T
            s.lv.append(C); A = C; w *= 2
            if len(C.cells) > least: C.patches(bits)
        if levels:
            n, m = len(A.cells), s.m; D = np.zeros((n * m, n * m))
            for i in range(n):
                for o in range(14):
                    j = A.nbr[i, o]
                    if j >= 0: D[i * m:(i + 1) * m, j * m:(j + 1) * m] = A.K[i, o]; D[j * m:(j + 1) * m, i * m:(i + 1) * m] = A.K[i, o].T
            A.F = np.linalg.cholesky(D); A.bytes = dict(matrix=0, patches=n * m * (n * m + 1) // 2 * 8, transfers=0); A.K = None
        s.t_set = time.time() - t0

    def cycle(s, r, l=0):
        A = s.lv[l]; x = np.zeros_like(r)
        if hasattr(A, 'F'): y = r.reshape(-1, r.shape[2]); return sl.solve_triangular(A.F, sl.solve_triangular(A.F, y, lower=True), lower=True, trans='T').reshape(r.shape)
        r = r.copy(); A.sweep(r, x, False)
        if l + 1 < len(s.lv):
            C = s.lv[l + 1]; rc = np.zeros((len(C.cells), s.m, r.shape[2])); np.add.at(rc, A.par, np.einsum('iab,iac->ibc', A.P, r)); z = s.cycle(rc, l + 1); z = np.einsum('iab,ibc->iac', A.P, z[A.par]); x += z; push(A.K, A.nbr, A.rev, np.arange(len(A.cells)), np.ascontiguousarray(z), r)
        A.sweep(r, x, True); return x

    def solve(s, most=60, tol=1e-11, log=print):
        A = s.lv[0]; b = A.b; dot = lambda u, v: np.einsum('iak,iak->k', u, v); x = np.zeros_like(b); r = b.copy(); z = s.cycle(r); p = z.copy(); rz = dot(r, z); g = []; t0 = time.time()
        for it in range(most):
            Kp = A.apply(p); al = rz / np.maximum(dot(p, Kp), 1e-300); x += al * p; r -= al * Kp; g.append(al * rz); z = s.cycle(r); rn = dot(r, z); p = z + rn / rz * p; rz = rn
            if (np.sqrt(np.abs(rz) / np.maximum(sum(g), 1e-300)) < tol).all(): break
        g = np.array(g); tail = np.sqrt(np.cumsum(g[::-1], 0)[::-1] / g.sum(0)); s.hist = tail; s.steps = {k: [int((tail[:, j] >= float(k)).sum()) for j in range(tail.shape[1])] for k in ('1e-4', '1e-6', '1e-8')}; s.res = np.sqrt(np.abs(rz) / g.sum(0)).tolist()
        y = x.reshape(-1, b.shape[2]); Kx = A.apply(x).reshape(-1, b.shape[2]); s.x = x; bx = b.reshape(-1, b.shape[2]).T @ y; s.R = s.e0 - bx - bx.T + y.T @ Kx; s.t_solve = time.time() - t0; s.true = float(np.abs(b.reshape(-1, b.shape[2]) - Kx).max() / np.abs(b).max()); log('steps', s.steps, 'last', s.res, 't', round(s.t_solve), flush=True); return s.R

    def coef(s, T0): return np.einsum('iab,ibk->iak', T0, s.x) if T0.ndim == 3 else T0[:, :, None] * s.x

    def speed(s, X, C):
        """speeds (n, 3, 6) at points, C: unknowns in the first basis."""
        nm = s.lv0.nm; out = np.empty((len(X), 3, nm))
        for i, x in enumerate(X):
            u = (x - s.org) / s.h; act = [s.lv0.ix[c] for c in itertools.product(*[[k for k in range(int(np.floor(u[d])) - 1, int(np.floor(u[d])) + 2) if abs(u[d] - k - .5) < .75] for d in range(3)]) if c in s.lv0.ix]; cen = s.org + s.h * (np.array([s.lv0.cells[a] for a in act]) + .5); L, FB, V = local(s.sc, x[None], s.full, s.win, s.wt); D = np.zeros((3, len(act) * s.m)); D0 = np.zeros((3, nm)); curls(x[None], L, FB, V, cen, s.h, s.tf, s.te, s.ve, s.E2, D, D0); out[i] = D0 - D @ np.concatenate([C[a] for a in act])
        return out

    def store(s):
        t = {k: sum(v.bytes[k] for v in s.lv) for k in ('matrix', 'patches', 'transfers')}; t['finest'] = s.lv[0].bytes; t['total'] = t['matrix'] + t['patches'] + t['transfers']; return t


def monos4(p): return [e for o in range(p + 1) for e in itertools.product(range(o, -1, -1), repeat=3) if sum(e) == o]


def comb(n, k):
    import math; return math.comb(n, k)
