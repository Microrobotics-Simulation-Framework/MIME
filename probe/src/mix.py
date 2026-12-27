"""Curl form of a whole room with a function list for each cell: plain functions everywhere, functions of a body only in the cells near it. Assembly, patches, coarse levels, conjugate steps, energy of a solved field with finer points.
Key of a cell: one code a body: 0 none; 1 = 9 face functions + film scalar ('59' in all); 2 = the rich set ('110'); 3 = film scalar only ('50'); 4 = '86'."""
import itertools, math, time, resource
import numpy as np, numba as nb, scipy.linalg as sl
from scipy.linalg import lapack
from geo import mul, comp, rec, lin, grad, EX, Scene

jit = nb.njit(cache=False, fastmath=True)
MONO = {p: [e for e in [e for o in range(4) for e in itertools.product(range(o, -1, -1), repeat=3) if sum(e) == o] if sum(e) <= p] for p in range(4)}
EXTRA = 0
E2 = np.array(EX[:10]); OFF = [o for o in itertools.product((-1, 0, 1), repeat=3) if o >= (0, 0, 0)]; OI = {o: i for i, o in enumerate(OFF)}
FACE, DIFF, DIFFG, SLOPE = (1, 2, 3), (4,), (5, 6, 7), (8, 9, 10, 11)                                  # factor numbers of a body (plus 11 a body)
ADD = {0: ({}, -1), 3: ({}, 3), 1: ({f: 0 for f in FACE}, 3), 4: ({f: 1 for f in FACE}, 3), 5: ({f: 1 for f in FACE}, -1), 2: ({**{f: 1 for f in FACE}, **{f: 0 for f in DIFF + DIFFG + SLOPE}}, 3)}
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
def now(): return int(open('/proc/self/statm').read().split()[1]) * 4096


class Cols:
    """columns of a key: vector terms (factor, monomial) x 3 components, then scalars (body, monomial)"""
    memo = {}
    def __new__(cls, key):
        if key in cls.memo: return cls.memo[key]
        s = object.__new__(cls); t = [(0, e) for e in MONO[2]]; v = []; first = True
        for b, c in enumerate(key):
            fs, sc = ADD[c]
            for f, p in fs.items():
                if f in SLOPE and c == 2 and f == 8 and not first: continue
                t += [(f + 11 * b, e) for e in MONO[p]]
            if c: first = False
            if sc >= 0: v += [(b, e) for e in MONO[sc]]
        s.ns, s.nv = len(t), len(v); s.m = 3 * s.ns + s.nv; s.sf = np.array([f for f, _ in t], np.int64); s.se = np.array([e for _, e in t], np.int64).reshape(-1, 3); s.vb = np.array([b for b, _ in v], np.int64); s.ve = np.array([e for _, e in v], np.int64).reshape(-1, 3)
        s.name = [(k, f, e) for k in range(3) for f, e in t] + [(3, b, e) for b, e in v]; s.at = {n: i for i, n in enumerate(s.name)}; cls.memo[key] = s; return s


def shift(child, parent, d, memo={}):
    """coefficients about a child's centre of the parent's monomials; parent's centre = child's + d h"""
    k = child, parent, tuple(d)
    if k not in memo:
        a, b = Cols(child), Cols(parent); S = np.zeros((a.m, b.m))
        for j, (c, f, e) in enumerate(b.name):
            if (c, f, e) not in a.at: continue
            for g in itertools.product(*[range(q + 1) for q in e]): S[a.at[c, f, g], j] = np.prod([math.comb(e[i], g[i]) * (-d[i]) ** (e[i] - g[i]) for i in range(3)])
        memo[k] = S
    return memo[k]


def fit(child, parent, d, memo={}):
    """fine coefficients of (weight of a cell twice as wide) x (its monomials), least squares under the child's own weight; parent's centre = child's + d h"""
    k = child, parent, d
    if k not in memo:
        a, b = Cols(child), Cols(parent); x, w = np.polynomial.legendre.leggauss(8); x = .75 * x; wt = lambda u: (lambda t: 3 * t * t - 2 * t ** 3)(np.clip((.75 - abs(u)) * 2, 0, 1)); U = [(x - q) / 2 for q in d]; g = np.sqrt(w * wt(x)); f3 = lambda X, e, c: np.einsum('i,j,k->ijk', *[X[i] ** e[i] * c[i] for i in range(3)]).ravel(); S = np.zeros((a.m, b.m)); fits = {}
        for p in range(4): M = np.array([f3([x] * 3, e, [g] * 3) for e in MONO[p]]).T; fits[p] = np.linalg.pinv(M) @ np.array([f3(U, e, [g * wt(u) for u in U]) for e in MONO[p]]).T
        deg = {}
        for c, f, e in b.name: deg[c, f] = max(deg.get((c, f), 0), sum(e))
        for (c, f), p in deg.items():
            if (c, f, (0, 0, 0)) in a.at: S[np.ix_([a.at[c, f, e] for e in MONO[p]], [b.at[c, f, e] for e in MONO[p]])] = fits[p]
        memo[k] = S
    return memo[k]


def local(sc, X, near, rich, win=None):
    """lifts (10, 3, motions, n), factors x square weight (10, factors, n), film vectors (10, 3, bodies, n). near: bodies with functions here, rich: any beyond the plain ones"""
    P = [b.pot(X) for b in sc.bodies]; w = sc.wall(X); nb_ = len(P); tot = w + sum(P); it = rec(tot); sh = [mul(p, it) for p in P]; sw = mul(w, it); L = np.zeros((10, 3, 6 * nb_, len(X))); V = np.zeros((10, 3, nb_, len(X))); al = sh + [sw]
    for b in range(nb_):
        s2 = mul(sh[b], sh[b]); H3 = 3 * s2 - 2 * mul(s2, sh[b]); H = H3[:10]; x = [lin(X, d, sc.bodies[b].c[d], n=10) for d in range(3)]; R = sum(mul(q, q, 10) for q in x); o = 6 * b
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; L[:, i, o + k] = -.5 * mul(H, x[j], 10); L[:, j, o + k] = .5 * mul(H, x[i], 10); L[:, k, o + 3 + k] = -.5 * mul(H, R, 10)
        if b in near: V[:, :, b] = np.stack(grad(H3), 1)
    nc = 20 if rich else 10; bb = sum(mul(al[i], al[j], nc) for i in range(nb_ + 1) for j in range(i)); B = mul(bb, bb, 10); F = np.zeros((10, 1 + 11 * nb_, len(X))); F[:, 0] = B
    if rich:
        G = rec(mul(tot, bb)); g = G[:10]; gg = sum(mul(q, q, 10) for q in grad(G)); q1 = gg.copy(); q1[0] += 1; T = mul(gg, rec(q1, 10), 10); BG, BT = mul(B, g, 10), mul(B, T, 10)
        for b in near:
            ip = rec(P[b]); n = grad(ip); z = 2 * sh[b][:10]; z[0] -= 1; o = 11 * b; f = [mul(BG, q, 10) for q in n]; f += [mul(B, z, 10)] + [mul(z, q, 10) for q in f] + [BT] + [mul(T, q, 10) for q in f]
            if win:                                         # functions of a body end smoothly at a distance (1 / field)
                u = np.clip((ip[0] - win[0]) / (win[1] - win[0]), 0, 1); i = (u > 0) & (u < 1); l = win[1] - win[0]; c = comp(ip, [1 - 10 * u ** 3 + 15 * u ** 4 - 6 * u ** 5, -30 * u ** 2 * (1 - u) ** 2 / l * i, -30 * u * (1 - u) * (1 - 2 * u) / l ** 2 * i], 10); f = [mul(c, q, 10) for q in f]; V[:, :, b] = mul(V[:, :, b], c[:, None], 10)
            for i, q in enumerate(f): F[:, o + 1 + i] = q
    return L, F, V


@jit
def prod2(f, m, H):
    H[0] = 2 * (f[0] * m[4] + f[4] * m[0] + f[1] * m[1]); H[1] = f[0] * m[5] + f[5] * m[0] + f[1] * m[2] + f[2] * m[1]; H[2] = f[0] * m[6] + f[6] * m[0] + f[1] * m[3] + f[3] * m[1]
    H[3] = 2 * (f[0] * m[7] + f[7] * m[0] + f[2] * m[2]); H[4] = f[0] * m[8] + f[8] * m[0] + f[2] * m[3] + f[3] * m[2]; H[5] = 2 * (f[0] * m[9] + f[9] * m[0] + f[3] * m[3])


@jit
def addrow(D, r0, c, k, H, w):
    """five strain rows of curl(phi e_k) (no trace): 2 e : e = sum of squares"""
    xx, xy, xz, yy, yz, zz = H[0], H[1], H[2], H[3], H[4], H[5]; q = 1.7320508075688772 * w
    if k == 0: D[r0, c] -= w * yz; D[r0 + 1, c] += q * yz; D[r0 + 2, c] += w * xz; D[r0 + 3, c] -= w * xy; D[r0 + 4, c] += w * (zz - yy)
    elif k == 1: D[r0, c] -= w * xz; D[r0 + 1, c] -= q * xz; D[r0 + 2, c] -= w * yz; D[r0 + 3, c] += w * (xx - zz); D[r0 + 4, c] += w * xy
    else: D[r0, c] += 2 * w * xy; D[r0 + 2, c] += w * (yy - xx); D[r0 + 3, c] += w * yz; D[r0 + 4, c] -= w * xz


@jit
def one_d(x, c, h, T, sm):
    u = (x - c) / h; a = abs(u); t = min(max((.75 - a) * 2, 0.), 1.); s = -2 * np.sign(u) / h; i = 1. if .25 < a < .75 else 0.
    T[0, 0] = 3 * t * t - 2 * t ** 3; T[0, 1] = (6 * t - 6 * t * t) * s * i; T[0, 2] = (3 - 6 * t) * 4 / (h * h) * i
    if sm: T[0, 0] = t ** 3 * (10 - 15 * t + 6 * t * t); T[0, 1] = 30 * t * t * (1 - t) ** 2 * s; T[0, 2] = 30 * t * (1 - t) * (1 - 2 * t) * s * s
    for e in range(1, T.shape[0]): T[e, 0] = u * T[e - 1, 0]; T[e, 1] = u * T[e - 1, 1] + T[e - 1, 0] / h; T[e, 2] = u * T[e - 1, 2] + T[e - 1, 1] / h


@jit
def rows(X, r, L, F, V, cen, h, sf, se, vb, ve, a_s, a_v, off, E2, D, D0, sm):
    n = len(r); T = np.zeros((3, 4, 3)); M = np.empty(10); H = np.empty(6); f = np.empty(10); ONE = np.zeros(10); ONE[0] = 1.
    for p in range(n):
        for k in range(3):
            for j in range(L.shape[2]): f[:] = L[:, k, j, p]; prod2(f, ONE, H); addrow(D0, 5 * p, j, k, H, r[p])
        for a in range(len(cen)):
            for d in range(3): one_d(X[p, d], cen[a, d], h, T[d], sm)
            ns = a_s[a + 1] - a_s[a]
            for i in range(ns):
                t = a_s[a] + i; e = se[t]; f[:] = F[:, sf[t], p]
                for q in range(10): M[q] = T[0, e[0], E2[q, 0]] * T[1, e[1], E2[q, 1]] * T[2, e[2], E2[q, 2]]
                prod2(f, M, H)
                for k in range(3): addrow(D, 5 * p, off[a] + k * ns + i, k, H, r[p])
            for i in range(a_v[a + 1] - a_v[a]):
                t = a_v[a] + i; e = ve[t]
                for q in range(10): M[q] = T[0, e[0], E2[q, 0]] * T[1, e[1], E2[q, 1]] * T[2, e[2], E2[q, 2]]
                for k in range(3): f[:] = V[:, k, vb[t], p]; prod2(f, M, H); addrow(D, 5 * p, off[a] + 3 * ns + i, k, H, r[p])


@jit
def push(K, ptr, nbr, rev, m, off, g, z, zo, r):
    """r -= K[:, g] z; z holds the cells g one after the other"""
    for a in range(len(g)):
        i = g[a]; mi = m[i]; zi = z[zo[a]:zo[a] + mi]
        for o in range(14):
            j = rev[i, o] if o else i
            if j >= 0:
                A = K[ptr[j, o]:ptr[j, o] + m[j] * mi]; at = off[j]
                for u in range(m[j]):
                    for v in range(mi):
                        f = A[u * mi + v]
                        for k in range(z.shape[1]): r[at + u, k] -= f * zi[v, k]
            if o and nbr[i, o] >= 0:
                j = nbr[i, o]; mj = m[j]; A = K[ptr[i, o]:ptr[i, o] + mi * mj]; at = off[j]
                for v in range(mi):
                    for u in range(mj):
                        f = A[v * mj + u]
                        for k in range(z.shape[1]): r[at + u, k] -= f * zi[v, k]


class Level:
    def __init__(s, cells, keys, nm):
        s.cells, s.keys = cells, keys; s.ix = {c: i for i, c in enumerate(cells)}; s.m = np.array([Cols(k).m for k in keys]); n = len(cells); s.nbr = np.array([[s.ix.get(tuple(np.add(c, o)), -1) for o in OFF] for c in cells]); s.off = np.concatenate([[0], np.cumsum(s.m)]); s.N = int(s.off[-1])
        z = np.where(s.nbr >= 0, s.m[:, None] * s.m[s.nbr], 0); q = np.concatenate([[0], np.cumsum(z.ravel())]); s.ptr = q[:-1].reshape(n, 14); s.K = np.zeros(int(q[-1])); s.b = np.zeros((s.N, nm)); s.rev = np.full((n, 14), -1)
        for i in range(n):
            for o in range(1, 14):
                if s.nbr[i, o] >= 0: s.rev[s.nbr[i, o], o] = i

    def B(s, i, o): j = s.nbr[i, o]; k = s.ptr[i, o]; return s.K[k:k + s.m[i] * s.m[j]].reshape(s.m[i], s.m[j])

    def scale(s, rho=1e-10):
        s.t = np.empty(s.N)
        for i in range(len(s.cells)): d = np.diag(s.B(i, 0)); s.t[s.off[i]:s.off[i + 1]] = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.)
        for i in range(len(s.cells)):
            ti = s.t[s.off[i]:s.off[i + 1], None]
            for o in range(14):
                j = s.nbr[i, o]
                if j >= 0: A = s.B(i, o); A *= ti; A *= s.t[s.off[j]:s.off[j + 1]]
            A = s.B(i, 0); A += A.T.copy(); A *= .5; A[np.diag_indices(s.m[i])] += rho
        s.b *= s.t[:, None]

    def group(s, g):
        """dense matrix of a few neighbouring cells"""
        o = np.concatenate([[0], np.cumsum(s.m[list(g)])]); A = np.zeros((o[-1],) * 2)
        for a, i in enumerate(g):
            for b, j in enumerate(g):
                q = OI.get(tuple(np.subtract(s.cells[j], s.cells[i])))
                if q is not None: K = s.B(i, q); A[o[a]:o[a + 1], o[b]:o[b + 1]] = K; A[o[b]:o[b + 1], o[a]:o[a + 1]] = K.T
        return A, o

    def patches(s, bits=32, size=2):
        s.bits = bits; s.pt = []; c = np.array(s.cells); lo, hi = c.min(0), c.max(0); seen = set(); s.C = None
        if bits == 16: s.C = [sl.solve_triangular(np.linalg.cholesky(s.B(i, 0)), np.eye(s.m[i]), lower=True).T.astype(np.float32) for i in range(len(s.cells))]
        for q in itertools.product(*[range(lo[d], max(hi[d] + 2 - size, lo[d] + 1)) for d in range(3)]):
            g = tuple(s.ix[x] for x in itertools.product(*[range(k, k + size) for k in q]) if x in s.ix)
            if not g or g in seen: continue
            seen.add(g); A, o = s.group(g)
            if bits == 16:
                for a, i in enumerate(g): C = s.C[i].astype(float); A[o[a]:o[a + 1]] = C.T @ A[o[a]:o[a + 1]]; A[:, o[a]:o[a + 1]] = A[:, o[a]:o[a + 1]] @ C
                A = (A + A.T) / 2; A[np.diag_indices(len(A))] += 1e-5
            L = np.linalg.cholesky(A).astype(np.float64 if bits == 64 else np.float32, order='F'); R, info = (lapack.dtrttf if bits == 64 else lapack.strttf)(L, uplo='L'); assert info == 0; s.pt.append((np.array(g), o[:-1], np.concatenate([np.arange(s.off[i], s.off[i + 1]) for i in g]).astype(np.int32), R.astype(np.float16) if bits == 16 else R))
        s.bytes = dict(matrix=s.K.nbytes, patches=sum(r.nbytes for *_, r in s.pt), other=sum(i.nbytes for _, _, i, _ in s.pt) + s.t.nbytes + (sum(c.nbytes for c in s.C) if s.C else 0))

    def sweep(s, r, x, back):
        for g, o, ix, R in (s.pt[::-1] if back else s.pt):
            y = r[ix]
            if s.C: e = np.append(o, len(ix)); y = np.concatenate([s.C[i].T @ y[e[a]:e[a + 1]] for a, i in enumerate(g)]); R = R.astype(np.float32)
            q = np.abs(y).max(0); q[q == 0] = 1; z, info = lapack.dpftrs(len(y), R, np.asfortranarray(y / q), uplo='L') if s.bits == 64 else lapack.spftrs(len(y), R, np.asfortranarray((y / q).astype(np.float32)), uplo='L'); z = np.ascontiguousarray(z.astype(float) * q)
            if s.C: z = np.concatenate([s.C[i] @ z[e[a]:e[a + 1]] for a, i in enumerate(g)]); z = np.ascontiguousarray(z)
            x[ix] += z; push(s.K, s.ptr, s.nbr, s.rev, s.m, s.off, g, z, o, r)

    def apply(s, x): y = np.zeros_like(x); push(s.K, s.ptr, s.nbr, s.rev, s.m, s.off, np.arange(len(s.cells)), np.ascontiguousarray(x), s.off, y); return -y


def rule_set(sc, h, org, cells, near, far=0, reach=1.25, rich=2, win=None):
    """key of every cell: the code `rich` for a body whose distance to the cell's centre is at most `reach` (a length), `far` beyond; win: cells whose support meets the window"""
    C = org + h * (np.array(cells) + .5); k = []
    g = np.stack(np.meshgrid(*[np.linspace(-.75, .75, 7)] * 3, indexing='ij'), -1).reshape(-1, 3) * h
    def field(b):                                                                               # least 1 / field of the body over the cell's support
        X = np.clip(C[:, None] + g, 1e-9, sc.size - 1e-9).reshape(-1, 3); X = X + 1e-7 * np.sign(X - b.c); v = 1 / b.pot(X)[0]; v[b.dist(X) < 1e-6] = 0; return v.reshape(len(C), -1).min(1)
    for b in sc.bodies: d = field(b) - win[1] if win else b.dist(C) - reach; k.append(np.where(d < 0 if win else d <= 1e-12, rich, far))
    return [tuple(int(v) for v in q) for q in np.stack(k, 1)]


class Room:
    def __init__(s, sc, h, org, far=0, reach=1.25, rich=2, n=5, beta=3., eps=.3, thin=0, win=None, wide=False, log=print, rule_sc=None, noscalar=-1, smooth=False, caps=(.35, .1)):
        t0 = time.time(); s.sc, s.h, s.org, s.win, s.n, s.thin, s.smooth, s.caps = sc, h, np.array(org, float), win, n, thin, smooth, caps; s.G = sc.groups(h, s.org, beta, eps, *caps); s.G = {a: i for a, i in s.G.items()}; cells = sorted({c for a in s.G for c in a}); nm = s.nm = 6 * len(sc.bodies) + EXTRA
        if sc.kind == 'ball': cells = [c for c in cells if s.wet(c)]
        A = s.lv0 = Level(cells, [tuple(5 if c and b == noscalar else c for b, c in enumerate(k)) for k in rule_set(rule_sc or sc, h, s.org, cells, None, far, reach, rich, win)], nm); s.e0 = np.zeros((nm, nm)); s.np = 0; s.vol = 0.; s.work = 0.; s.tf = 0.; s.th = 0.; s.tg = time.time() - t0
        for act, ids in s.G.items():
            act = [A.ix[c] for c in act if c in A.ix]; o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); N = o[-1]; KK = np.zeros((N, N)); bb = np.zeros((N, nm))
            for X, W in s.chunks(ids, n, thin):
                s.np += len(W); s.vol += W.sum(); D, D0 = s.strain(X, W, act, o); t = time.time(); s.e0 += D0.T @ D0; KK += D.T @ D; bb += D.T @ D0; s.work += 5. * len(W) * N * N; s.th += time.time() - t
            for u, i in enumerate(act):
                A.b[A.off[i]:A.off[i + 1]] += bb[o[u]:o[u + 1]]
                for v, j in enumerate(act):
                    q = OI.get(tuple(np.subtract(A.cells[j], A.cells[i])))
                    if q is not None: K = A.B(i, q); K += KK[o[u]:o[u + 1], o[v]:o[v + 1]]
        s.t_asm = time.time() - t0; log('cells %d (%s) unknowns %d points %d volume %.6f assembly %.0f s: boxes %.0f fields %.0f products %.0f' % (len(cells), {k: A.keys.count(k) for k in sorted(set(A.keys))}, A.N, s.np, s.vol, s.t_asm, s.tg, s.tf, s.th), flush=True)

    def wet(s, c): b = s.sc.bodies[0]; x = s.org + s.h * np.array(c); k = np.array(list(itertools.product((-.25, 1.25), repeat=3))) * s.h + x; return (np.linalg.norm(np.clip(k, 0, 8) - b.c, axis=1) > b.r).any()

    def chunks(s, ids, n, thin, ch=400):
        step = max(1, 4 * ch // n ** 3) if s.sc.kind != 'ball' else 1
        for i in range(0, len(ids), step):
            X, W = s.sc.points(np.array(ids[i:i + step]), n, thin) if s.sc.kind == 'level' else s.sc.points(ids[i:i + step], n)
            for j in range(0, len(W), ch): yield X[j:j + ch], W[j:j + ch]

    def strain(s, X, W, act, o):
        t = time.time(); A = s.lv0; C = [Cols(A.keys[i]) for i in act]; near = {b for i in act for b, c in enumerate(A.keys[i]) if c}; rich = any(c in (1, 2, 4, 5) for i in act for c in A.keys[i]) or bool(s.win and near); L, F, V = local(s.sc, X, near, rich, s.win); D = np.zeros((5 * len(W), o[-1])); D0 = np.zeros((5 * len(W), s.nm)); cat = lambda n, z: np.concatenate([getattr(c, n) for c in C]) if C else z
        if len(act) == 0: C = [Cols((0,) * len(s.sc.bodies))]
        cen = (s.org + s.h * (np.array([A.cells[i] for i in act]).reshape(-1, 3) + .5)); rows(X, np.sqrt(W), L, F, V, cen, s.h, cat('sf', 0), cat('se', 0), cat('vb', 0), cat('ve', 0), np.cumsum([0] + [c.ns for c in C]), np.cumsum([0] + [c.nv for c in C]), o, E2, D, D0, s.smooth); s.tf += time.time() - t; return D, D0

    def again(s, x, n, beta=None, eps=.3, thin=0, caps=None):
        """energy of the solved field x (unknowns of the scaled basis) with n points: an upper value for the resistance whatever points the matrix used"""
        A = s.lv0; C = x * A.t[:, None]; E = np.zeros((s.nm, s.nm)); G = s.G if beta is None and caps is None else s.sc.groups(s.h, s.org, beta or 2., eps, *(caps or s.caps)); np_ = 0
        for act, ids in G.items():
            act = [A.ix[c] for c in act if c in A.ix]; o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); c = np.concatenate([C[A.off[i]:A.off[i + 1]] for i in act]) if act else np.zeros((0, s.nm))
            for X, W in s.chunks(ids, n, thin): D, D0 = s.strain(X, W, act, o); f = D0 - D @ c; E += f.T @ f; np_ += len(W)
        s.np2 = np_; return E

    def setup(s, bits=32, least=30, lv0=None, levels=True, size=2):
        t0 = time.time(); A = lv0 or s.lv0; s.lv = [A]
        if not hasattr(A, 't'): A.scale()
        A.patches(bits, size); w = 1
        while levels and len(A.cells) > least:
            par = [tuple(k // 2 for k in c) for c in A.cells]; ks = {}
            for p, k in zip(par, A.keys): ks[p] = tuple(max(a, b) for a, b in zip(ks.get(p, k), k))
            ce = sorted(ks); C = Level(ce, [ks[p] for p in ce], s.nm); A.par = np.array([C.ix[p] for p in par]); P = [shift(A.keys[i], C.keys[A.par[i]], [w * (.5 - k % 2) for k in c]) for i, c in enumerate(A.cells)]; ti = np.where(A.t > 0, 1 / np.where(A.t > 0, A.t, 1), 0)
            Q = lambda i: ti[A.off[i]:A.off[i + 1], None] * P[i]
            for i in range(len(A.cells)):
                I = A.par[i]; Pi = Q(i); C.b[C.off[I]:C.off[I + 1]] += Pi.T @ A.b[A.off[i]:A.off[i + 1]]
                for o in range(14):
                    j = A.nbr[i, o]
                    if j < 0: continue
                    J = A.par[j]; q = Pi.T @ A.B(i, o) @ Q(j); O = tuple(np.subtract(C.cells[J], C.cells[I]))
                    if O == (0, 0, 0): K = C.B(I, 0); K += q if o == 0 else q + q.T
                    elif O in OI: K = C.B(I, OI[O]); K += q
                    else: K = C.B(J, OI[tuple(-k for k in O)]); K += q.T
            C.scale(); A.ti = ti; A.tr = {}
            for i in range(len(A.cells)): A.tr.setdefault(id(P[i]), (P[i], [], []))[1].append(np.arange(A.off[i], A.off[i + 1])); A.tr[id(P[i])][2].append(np.arange(C.off[A.par[i]], C.off[A.par[i] + 1]))
            A.tr = [(p, np.array(i, np.int32), np.array(j, np.int32)) for p, i, j in A.tr.values()]; A.bytes['other'] += sum(p.nbytes + i.nbytes + j.nbytes for p, i, j in A.tr); A = C; s.lv.append(C); w *= 2
            if len(C.cells) > least: C.patches(bits)
        if levels: D, _ = A.group_all(); A.F = np.linalg.cholesky(D); A.bytes = dict(matrix=0, patches=A.F.nbytes, other=0); A.K = None
        s.t_set = time.time() - t0

    def setup_wide(s, coarse, bits=32, ridge=1e-3):
        """coarse levels = the same form on cells twice as wide, each with its own wide ends (`coarse`: rooms on cells 2 h, 4 h, ...); a coarse function is written in the fine cells by a local fit. The last one is solved directly."""
        t0 = time.time(); s.lv = [s.lv0] + [q.lv0 for q in coarse]
        for l, (A, C) in enumerate(zip(s.lv, s.lv[1:])):
            for q in (A, C):
                if not hasattr(q, 't'): q.scale(1e-10 if q is s.lv0 else ridge)
            A.patches(bits); A.ti = np.where(A.t > 0, 1 / np.where(A.t > 0, A.t, 1), 0); A.tr = {}
            for i, c in enumerate(A.cells):
                for I in itertools.product(*[(k // 2, k // 2 + (1 if k % 2 else -1)) for k in c]):
                    j = C.ix.get(I)
                    if j is None: continue
                    d = tuple(2 * I[k] + 1 - c[k] - .5 for k in range(3)); q = A.keys[i], C.keys[j], d; e = A.tr.setdefault(q, (fit(*q), [], [])); e[1].append(np.arange(A.off[i], A.off[i + 1])); e[2].append(np.arange(C.off[j], C.off[j + 1]))
            A.tr = [(p, np.array(i, np.int32), np.array(j, np.int32)) for p, i, j in A.tr.values()]; A.bytes['other'] += sum(p.nbytes + i.nbytes + j.nbytes for p, i, j in A.tr)
        A = s.lv[-1]; D, _ = A.group_all(); A.F = np.linalg.cholesky(D); A.bytes = dict(matrix=0, patches=A.F.nbytes, other=0); A.K = None; s.t_set = time.time() - t0

    def cycle(s, r, l=0):
        A = s.lv[l]
        if hasattr(A, 'F'): return sl.solve_triangular(A.F, sl.solve_triangular(A.F, r, lower=True), lower=True, trans='T')
        x = np.zeros_like(r); r = r.copy(); A.sweep(r, x, False)
        if l + 1 < len(s.lv):
            C = s.lv[l + 1]; rc = np.zeros((C.N, r.shape[1])); y = r * A.ti[:, None]
            for p, i, j in A.tr: np.add.at(rc, j, np.einsum('ab,iak->ibk', p, y[i], optimize=True))
            z = s.cycle(rc * C.t[:, None], l + 1) * C.t[:, None]; e = np.zeros_like(r)
            for p, i, j in A.tr: e[i] += np.einsum('ab,ibk->iak', p, z[j], optimize=True)
            e *= A.ti[:, None]; x += e; push(A.K, A.ptr, A.nbr, A.rev, A.m, A.off, np.arange(len(A.cells)), e, A.off, r)
        A.sweep(r, x, True); return x

    def solve(s, most=60, tol=2e-9, log=print, keep=()):
        A = s.lv[0]; b = A.b; dot = lambda u, v: np.einsum('ak,ak->k', u, v); x = np.zeros_like(b); r = b.copy(); z = s.cycle(r); p = z.copy(); rz = dot(r, z); g = []; t0 = time.time(); s.kept = {}
        for it in range(most):
            Kp = A.apply(p); al = rz / np.maximum(dot(p, Kp), 1e-300); x += al * p; r -= al * Kp; g.append(al * rz)
            if it + 1 in keep: s.kept[it + 1] = x.copy()
            z = s.cycle(r); rn = dot(r, z); p = z + rn / rz * p; rz = rn
            if (np.sqrt(np.abs(rz) / np.maximum(sum(g), 1e-300)) < tol).all(): break
        g = np.array(g); tail = np.sqrt(np.cumsum(g[::-1], 0)[::-1] / g.sum(0)); s.steps = {k: [int((tail[:, j] >= float(k)).sum()) for j in range(tail.shape[1])] for k in ('1e-4', '1e-6', '1e-8')}; s.tail = tail; s.ran = len(g); Kx = A.apply(x); s.x = x; bx = b.T @ x; s.R = s.e0 - bx - bx.T + x.T @ Kx; s.R = (s.R + s.R.T) / 2; s.t_solve = time.time() - t0; s.true = float(np.abs(b - Kx).max() / np.abs(b).max()); s.last = float(np.sqrt(np.abs(rz) / g.sum(0)).max()); log('steps', {k: max(v) for k, v in s.steps.items()}, 'ran', s.ran, 'last %.0e' % s.last, '%.0f s' % s.t_solve, flush=True); return s.R

    def sub(s, code):
        """the same matrix with a poorer list: the second answer"""
        A = s.lv0; red = lambda k: tuple(min(c, 1) if code == 1 else (code if c else 0) for c in k); C = Level(A.cells, [red(k) for k in A.keys], s.nm); at = [np.array([Cols(a).at[n] for n in Cols(b).name]) for a, b in zip(A.keys, C.keys)]
        for i in range(len(A.cells)):
            C.b[C.off[i]:C.off[i + 1]] = A.b[A.off[i]:A.off[i + 1]][at[i]]
            for o in range(14):
                if A.nbr[i, o] >= 0: C.B(i, o)[:] = A.B(i, o)[np.ix_(at[i], at[A.nbr[i, o]])]
        return C

    def store(s): t = {k: sum(v.bytes[k] for v in s.lv) for k in ('matrix', 'patches', 'other')}; t['total'] = sum(t.values()); t['finest'] = s.lv[0].bytes; t['numbers'] = t['matrix'] / 8 + s.lv[0].bytes['patches'] / (4 if s.lv[0].bits == 32 else 2); return t


def group_all(s): return s.group(range(len(s.cells)))
Level.group_all = group_all
