"""Solver parts on top of mix.py: patches of any size and stride on every level, stored or made again at each visit, faster residual update, exact coarse solve, spectrum of the preconditioned matrix, and what its slowest vectors are made of."""
import itertools, time
import numpy as np, numba as nb, scipy.linalg as sl, scipy.sparse as sp
from scipy.linalg import lapack
import mix
from mix import Cols, OI, Level, Room, local


@nb.njit(cache=False)
def push(K, ptr, nbr, rev, m, off, g, z, zo, r):
    """r -= K[:, g] z; z holds the cells g one after the other"""
    for a in range(len(g)):
        i = g[a]; mi = m[i]; zi = z[zo[a]:zo[a] + mi]
        for o in range(14):
            j = rev[i, o] if o else i
            if j >= 0: r[off[j]:off[j] + m[j]] -= np.dot(K[ptr[j, o]:ptr[j, o] + m[j] * mi].reshape((m[j], mi)), zi)
            if o and nbr[i, o] >= 0: j = nbr[i, o]; r[off[j]:off[j] + m[j]] -= np.dot(K[ptr[i, o]:ptr[i, o] + mi * m[j]].reshape((mi, m[j])).T, zi)


mix.push = push


def patches(s, bits=32, size=2, stride=1, store=True):
    """overlapping cubes of size^3 cells, one every `stride` cells"""
    s.bits, s.stored = bits, store; s.pt = []; s.C = None; c = np.array(s.cells); lo, hi = c.min(0), c.max(0); seen = set(); s.made = 0.
    for q in itertools.product(*[range(lo[d], max(hi[d] + 2 - size, lo[d] + 1) if stride == 1 else hi[d] + (1 if hi[d] == lo[d] else 0), stride) for d in range(3)]):
        g = tuple(s.ix[x] for x in itertools.product(*[range(k, k + size) for k in q]) if x in s.ix)
        if not g or g in seen: continue
        seen.add(g); o = np.concatenate([[0], np.cumsum(s.m[list(g)])]); s.pt.append((np.array(g), o[:-1], np.concatenate([np.arange(s.off[i], s.off[i + 1]) for i in g]).astype(np.int32), s.factor(g) if store else None)); n = o[-1]; s.made += n ** 3 / 3
    assert set(range(len(s.cells))) == {i for g, *_ in s.pt for i in g}
    by = 8 if bits == 64 else 4; s.tri = sum(len(ix) * (len(ix) + 1) // 2 for _, _, ix, _ in s.pt) * by
    s.bytes = dict(matrix=s.K.nbytes, patches=s.tri if store else 0, other=sum(i.nbytes for _, _, i, _ in s.pt) + s.t.nbytes)


def factor(s, g):
    A, o = s.group(g); L = np.linalg.cholesky(A).astype(np.float64 if s.bits == 64 else np.float32, order='F'); R, info = (lapack.dtrttf if s.bits == 64 else lapack.strttf)(L, uplo='L'); assert info == 0; return R


def sweep(s, r, x, back):
    for g, o, ix, R in (s.pt[::-1] if back else s.pt):
        if R is None: R = s.factor(g)
        y = r[ix]; q = np.abs(y).max(0); q[q == 0] = 1; d = s.bits == 64
        z, info = (lapack.dpftrs if d else lapack.spftrs)(len(y), R, np.asfortranarray((y / q).astype(R.dtype)), uplo='L'); z = np.ascontiguousarray(z.astype(float) * q); x[ix] += z; push(s.K, s.ptr, s.nbr, s.rev, s.m, s.off, g, z, o, r)


Level.patches, Level.factor, Level.sweep = patches, factor, sweep


def ready(R, size=2, stride=1, bits=32, store=True, levels=True, least=30, exact=False):
    """the solver on the matrix of room R (levels made once and kept); exact: the first coarse matrix solved to 1e-9"""
    t0 = time.time(); A = R.lv0
    if not hasattr(A, 't'): A.scale()
    if not hasattr(R, 'all'):
        keep = Level.patches; Level.patches = lambda s, *a: setattr(s, 'bytes', dict(matrix=s.K.nbytes, patches=0, other=s.t.nbytes)) or setattr(s, 'bits', 32)
        try: R.setup(bits, least); R.all = R.lv; R.lastF = R.lv[-1].F
        finally: Level.patches = keep
        for l in R.all[:-1]: l.trb = l.bytes['other']
    R.lv = list(R.all) if levels else [A]
    for l in (R.lv[:-1] if levels else R.lv): l.patches(bits, size, stride, store); l.bytes['other'] += getattr(l, 'trb', 0)
    R.exact = exact; R.t_set = time.time() - t0


def cycle(s, r, l=0):
    A = s.lv[l]
    if hasattr(A, 'F') and l: return sl.solve_triangular(A.F, sl.solve_triangular(A.F, r, lower=True), lower=True, trans='T')
    x = np.zeros_like(r); r = r.copy(); A.sweep(r, x, False)
    if l + 1 < len(s.lv):
        C = s.lv[l + 1]; rc = down(A, C, r); z = pcg(s, C, rc, l + 1) if s.exact and l == 0 and not hasattr(C, 'F') else s.cycle(rc, l + 1); e = up(A, C, z); x += e; push(A.K, A.ptr, A.nbr, A.rev, A.m, A.off, np.arange(len(A.cells)), e, A.off, r)
    A.sweep(r, x, True); return x


def pcg(s, C, b, l, tol=1e-7, most=250):
    x = np.zeros_like(b); r = b.copy(); z = s.cycle(r, l); p = z; dot = lambda u, v: np.einsum('ak,ak->k', u, v); rz = dot(r, z); r0 = rz.copy()
    for it in range(most):
        q = C.apply(p); a = rz / np.maximum(dot(p, q), 1e-300); x += a * p; r -= a * q; z = s.cycle(r, l); rn = dot(r, z); p = z + rn / np.maximum(rz, 1e-300) * p; rz = rn
        if (rz <= tol ** 2 * r0).all(): break
    s.inner = max(getattr(s, 'inner', 0), it + 1); return x


Room.cycle = cycle


def down(A, C, r):
    o = np.zeros((C.N, r.shape[1])); y = r * A.ti[:, None]
    for p, i, j in A.tr: np.add.at(o, j, np.einsum('ab,iak->ibk', p, y[i], optimize=True))
    return o * C.t[:, None]


def up(A, C, z):
    z = z * C.t[:, None]; e = np.zeros((A.N, z.shape[1]))
    for p, i, j in A.tr: e[i] += np.einsum('ab,ibk->iak', p, z[j], optimize=True)
    return e * A.ti[:, None]


def solve(R, cols=None, most=150, tol=2e-10, slow=0, log=print):
    """conjugate steps; steps to 1e-4, 1e-6, 1e-8 of the field's energy norm; smallest and largest Ritz value for each load; slow: Ritz vectors kept for that many smallest values of the first load"""
    A = R.lv[0]; b = A.b if cols is None else np.ascontiguousarray(A.b[:, cols]); dot = lambda u, v: np.einsum('ak,ak->k', u, v); x = np.zeros_like(b); r = b.copy(); z = R.cycle(r); p = z.copy(); rz = dot(r, z); g, al_, be_, Z = [], [], [], []; t0 = time.time()
    for it in range(most):
        if slow: Z.append((z[:, 0] / np.sqrt(rz[0])).astype(np.float32))
        Kp = A.apply(p); al = rz / dot(p, Kp); x += al * p; r -= al * Kp; g.append(al * rz); z = R.cycle(r); rn = dot(r, z); al_.append(al); be_.append(rn / rz); p = z + rn / rz * p; rz = rn
        if (np.sqrt(np.abs(rz) / sum(g)) < tol).all(): break
    g = np.array(g); al, be = np.array(al_), np.array(be_); tail = np.sqrt(np.cumsum(g[::-1], 0)[::-1] / g.sum(0)); o = dict(steps={k: [int((tail[:, j] >= float(k)).sum()) for j in range(tail.shape[1])] for k in ('1e-2', '1e-4', '1e-6', '1e-8')}, ran=len(g), last=float(np.sqrt(np.abs(rz) / g.sum(0)).max()), t=time.time() - t0, tail=tail.max(1).tolist(), ritz=[])
    for k in range(b.shape[1]):
        a = 1 / al[:, k]; d = a.copy(); d[1:] += be[:-1, k] * a[:-1]; e = -np.sqrt(np.maximum(be[:-1, k], 0)) * a[:-1]; w, S = sl.eigh_tridiagonal(d, e); o['ritz'].append([w[:6].tolist(), float(w[-1]), int((w < .1).sum())])
        if k == 0 and slow: R.slow = w[:slow], np.array([sum(float(S[i, j]) * Z[i] for i in range(len(Z))) for j in range(slow)]).T.astype(float)
    R.x = x; Kx = A.apply(x); o['residual'] = float(np.abs(b - Kx).max() / np.abs(b).max()); o['drop'] = dot(b, x).tolist()
    if cols is None: E = R.e0 - b.T @ x - x.T @ b + x.T @ Kx; o['R'] = E.tolist()
    log('steps', {k: max(v) for k, v in o['steps'].items()}, 'ran', o['ran'], 'last %.0e' % o['last'], 'smallest', ['%.1e' % q[0][0] for q in o['ritz']], 'largest %.2f' % max(q[1] for q in o['ritz']), '%.0f s' % o['t'], flush=True); return o


@nb.njit(cache=False, fastmath=True)
def fields(X, F, V, cen, h, sf, se, vb, ve, a_s, a_v, off, c, out):
    """potential's gradient at points: out (point, vector, direction, component)"""
    T = np.zeros((3, 4, 3)); M = np.empty(4)
    for p in range(len(X)):
        for a in range(len(cen)):
            for d in range(3): mix.one_d(X[p, d], cen[a, d], h, T[d], False)
            ns = a_s[a + 1] - a_s[a]
            for i in range(ns + a_v[a + 1] - a_v[a]):
                sc = i >= ns; t = a_v[a] + i - ns if sc else a_s[a] + i; e = ve[t] if sc else se[t]
                M[0] = T[0, e[0], 0] * T[1, e[1], 0] * T[2, e[2], 0]; M[1] = T[0, e[0], 1] * T[1, e[1], 0] * T[2, e[2], 0]; M[2] = T[0, e[0], 0] * T[1, e[1], 1] * T[2, e[2], 0]; M[3] = T[0, e[0], 0] * T[1, e[1], 0] * T[2, e[2], 1]
                for k in range(3):
                    at = off[a] + 3 * ns + i - ns if sc else off[a] + k * ns + i
                    for d in range(3):
                        f = V[0, k, vb[t], p] * M[1 + d] + V[1 + d, k, vb[t], p] * M[0] if sc else F[0, sf[t], p] * M[1 + d] + F[1 + d, sf[t], p] * M[0]
                        for q in range(c.shape[1]): out[p, q, d, k] += f * c[at, q]


def gauge(R, v, n=4):
    """for potentials v (scaled unknowns): integral of |curl|^2 over that of |gradient|^2. 0 = a pure gradient (no velocity), 1 = no such part (the potential is zero at every wall)"""
    A = R.lv0; c = v * A.t[:, None]; cu = gr = 0.
    for act, ids in R.G.items():
        act = [A.ix[q] for q in act if q in A.ix]
        if not act: continue
        o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); C = [Cols(A.keys[i]) for i in act]; near = {b for i in act for b, k in enumerate(A.keys[i]) if k}; rich = any(k in (1, 2, 4, 5) for i in act for k in A.keys[i]); cc = np.concatenate([c[A.off[i]:A.off[i + 1]] for i in act]); cat = lambda m: np.concatenate([getattr(q, m) for q in C]); cen = R.org + R.h * (np.array([A.cells[i] for i in act]).reshape(-1, 3) + .5)
        for X, W in R.chunks(ids, n, 0):
            _, F, V = local(R.sc, X, near, rich, None); D = np.zeros((len(W), c.shape[1], 3, 3)); fields(X, F, V, cen, R.h, cat('sf'), cat('se'), cat('vb'), cat('ve'), np.cumsum([0] + [q.ns for q in C]), np.cumsum([0] + [q.nv for q in C]), o, cc, D); gr = gr + np.einsum('pqdk,pqdk,p->q', D, D, W); u = np.stack([D[:, :, (k + 1) % 3, (k + 2) % 3] - D[:, :, (k + 2) % 3, (k + 1) % 3] for k in range(3)], -1); cu = cu + np.einsum('pqk,pqk,p->q', u, u, W)
    return (cu / gr).tolist()


def spline(A):
    """fine unknowns of smooth coarse functions: tensor cubic splines on knots 2 h apart, written in the plain functions of every fine cell by a local fit"""
    x, w = np.polynomial.legendre.leggauss(8); x = .75 * x; g = np.sqrt(w * (lambda t: 3 * t * t - 2 * t ** 3)(np.clip((.75 - abs(x)) * 2, 0, 1))); E = mix.MONO[2]; f3 = lambda X, c: np.einsum('i,j,k->ijk', *[X[d] * c for d in range(3)]).ravel(); M = np.linalg.pinv(np.array([f3([x ** e[d] for d in range(3)], g) for e in E]).T)
    def B(u): a = abs(u); return np.where(a < 1, 2 / 3 - a * a + a ** 3 / 2, np.where(a < 2, (2 - a) ** 3 / 6, 0))
    S = {}; ix = {}; I, J, Q = [], [], []
    for par in itertools.product((0, 1), repeat=3): S[par] = [(j, M @ f3([B((par[d] + .5 + x) / 2 - j[d]) for d in range(3)], g)) for j in itertools.product((-1, 0, 1, 2), repeat=3)]
    for i, c in enumerate(A.cells):
        C = Cols(A.keys[i]); at = np.array([[C.at[k, 0, e] for e in E] for k in range(3)])
        for j, q in S[tuple(k % 2 for k in c)]:
            n = ix.setdefault(tuple(c[d] // 2 + j[d] for d in range(3)), len(ix))
            for k in range(3): I.append(A.off[i] + at[k]); J.append(np.full(len(q), 3 * n + k)); Q.append(q * A.ti[A.off[i] + at[k]])
    P = sp.csr_matrix((np.concatenate(Q), (np.concatenate(I), np.concatenate(J))), shape=(A.N, 3 * len(ix))); return P[:, np.flatnonzero(np.abs(P).sum(0).A1 if hasattr(abs(P).sum(0), 'A1') else np.asarray(abs(P).sum(0)).ravel() > 1e-9)]


def share(A, v, dn, upw, n=200):
    """share of the energy of v that the best element of a coarse space (dn: to it, upw: from it) takes away"""
    f0 = A.apply(v); t = np.einsum('ak,ak->k', v, f0); r = dn(f0); y = np.random.default_rng(1).standard_normal(r.shape); d = np.zeros(len(r))
    for q in range(4): y = np.random.default_rng(q).choice([-1., 1.], size=r.shape); d += (y * dn(A.apply(upw(y)))).mean(1) / 4
    d = 1 / np.maximum(d, .1 * np.median(d)); z = d[:, None] * r; p = z.copy(); rz = np.einsum('ak,ak->k', r, z); g = 0
    for _ in range(n):
        q = dn(A.apply(upw(p))); al = rz / np.maximum(np.einsum('ak,ak->k', p, q), 1e-300); g = g + al * rz; r = r - al * q; z = d[:, None] * r; rn = np.einsum('ak,ak->k', r, z); p = z + rn / rz * p; rz = rn
        if (al * rz < 1e-4 * g).all(): break
    return (g / t).tolist()


def make_of(R, v):
    """what the vectors v are made of"""
    A = R.lv0; en = lambda u: np.einsum('ak,ak->k', u, A.apply(u)); t = en(v); near = np.concatenate([np.full(A.m[i], any(k)) for i, k in enumerate(A.keys)]); pl = np.concatenate([[n[1] == 0 and n[0] < 3 for n in Cols(k).name] for k in A.keys]); al = 0.
    for i in range(len(A.cells)): u = v[A.off[i]:A.off[i + 1]]; al = al + np.einsum('ak,ab,bk->k', u, A.B(i, 0), u)
    o = dict(cells_alone=(al / t).tolist(), plain=(en(v * pl[:, None]) / t).tolist(), near=(en(v * near[:, None]) / t).tolist(), far=(en(v * ~near[:, None]) / t).tolist(), curl_share=gauge(R, v)); C = R.all[1]; o['glued'] = share(A, v, lambda r: down(A, C, r), lambda z: up(A, C, z)); P = spline(A); o['spline'] = share(A, v, lambda r: P.T @ r, lambda z: P @ z); o['spline_size'] = P.shape[1]; o['glued_size'] = C.N; return o


def pure(R, m, n=6):
    """fine unknowns nearest to pure gradients of smooth scalars s b^3 (b^2 = the plain factor): s tensor cubic splines on knots m h apart (m = 1, 2); local fit of 3 s grad b + b grad s in every fine cell"""
    A, h = R.lv0, R.h; x, w = np.polynomial.legendre.leggauss(n); x = .75 * x; u = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3); wt = lambda t: 3 * t * t - 2 * t ** 3; g = np.sqrt(np.einsum('i,j,k->ijk', w, w, w).ravel() * np.prod(wt(np.clip((.75 - abs(u)) * 2, 0, 1)), 1)); E = mix.MONO[2]; mono = np.array([np.prod(u ** e, 1) for e in E]).T
    def B(t): a = abs(t); return np.where(a < 1, 2 / 3 - a * a + a ** 3 / 2, np.where(a < 2, (2 - a) ** 3 / 6, 0)), np.where(a < 1, -2 * t + 1.5 * a * t, np.where(a < 2, -np.sign(t) * (2 - a) ** 2 / 2, 0))
    ix = {}; I, J, Q = [], [], []; js = list(itertools.product(range(-2, 4), repeat=3))
    for i, c in enumerate(A.cells):
        X = R.org + h * (np.array(c) + .5 + u); ok = ((X > 1e-9) & (X < R.sc.size - 1e-9)).all(1)
        for b in R.sc.bodies: ok &= b.dist(X) > 1e-9
        if ok.sum() < 1: continue
        F = local(R.sc, X[ok], set(), False)[1]; b = np.sqrt(F[0, 0]); db = F[1:4, 0] / (2 * b); G = g[ok] * F[0, 0]; M = np.linalg.pinv(mono[ok] * G[:, None], rcond=1e-8); C = Cols(A.keys[i]); at = np.array([[C.at[k, 0, e] for e in E] for k in range(3)]); y = (np.array(c) + .5 + u[ok]) / m; f0 = np.floor(y.min(0)).astype(int)
        val = [[B(y[:, d] - f0[d] - j) for j in range(-2, 4)] for d in range(3)]
        for j in js:
            v = [val[d][j[d] + 2] for d in range(3)]
            if any(abs(q[0]).max() == 0 for q in v): continue
            s = v[0][0] * v[1][0] * v[2][0]; n_ = ix.setdefault(tuple(f0 + j), len(ix))
            for k in range(3): ds = np.prod([v[d][1] / (m * h) if d == k else v[d][0] for d in range(3)], 0); I.append(A.off[i] + at[k]); J.append(np.full(len(E), n_)); Q.append(M @ (G * (3 * s * db[k] + b * ds)) * A.ti[A.off[i] + at[k]])
    return sp.csr_matrix((np.concatenate(Q), (np.concatenate(I), np.concatenate(J))), shape=(A.N, len(ix)))


_make = make_of
def make_of(R, v):
    o = _make(R, v)
    for m in (2, 1): P = pure(R, m); o['pure%d' % m] = share(R.lv0, v, lambda r: P.T @ r, lambda z: P @ z); o['pure%d_size' % m] = P.shape[1]
    return o


@nb.njit(cache=False, fastmath=True)
def divrows(X, r, F, V, cen, h, sf, se, vb, ve, a_s, a_v, off, E2, D, r0, only):
    """three rows a point: the gradient of the potential's divergence"""
    T = np.zeros((3, 4, 3)); M = np.empty(10); H = np.empty(6); f = np.empty(10); W = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    for p in range(len(r)):
        for a in range(len(cen)):
            for d in range(3): mix.one_d(X[p, d], cen[a, d], h, T[d], False)
            ns = a_s[a + 1] - a_s[a]
            for i in range(ns + a_v[a + 1] - a_v[a]):
                sc = i >= ns; t = a_v[a] + i - ns if sc else a_s[a] + i; e = ve[t] if sc else se[t]
                if (only and sc) or (only == 1 and sf[t] > 0): continue
                for q in range(10): M[q] = T[0, e[0], E2[q, 0]] * T[1, e[1], E2[q, 1]] * T[2, e[2], E2[q, 2]]
                for k in range(3):
                    f[:] = V[:, k, vb[t], p] if sc else F[:, sf[t], p]; mix.prod2(f, M, H); at = off[a] + 3 * ns + i - ns if sc else off[a] + k * ns + i
                    for d in range(3): D[r0 + 3 * p + d, at] += r[p] * H[W[d, k]]


class Fixed(Room):
    """the same form with the integral of |grad div potential|^2 added to the matrix only: a test of the cause, not a proposal. weight: its factor; only: on the plain functions alone"""
    weight, only = 1., 0
    def strain(s, X, W, act, o):
        D, D0 = Room.strain(s, X, W, act, o); A = s.lv0; n = len(W)
        if not len(act): return D, D0
        C = [Cols(A.keys[i]) for i in act]; near = {b for i in act for b, k in enumerate(A.keys[i]) if k}; rich = any(k in (1, 2, 4, 5) for i in act for k in A.keys[i]); _, F, V = local(s.sc, X, near, rich, None); cat = lambda m: np.concatenate([getattr(q, m) for q in C]); cen = s.org + s.h * (np.array([A.cells[i] for i in act]).reshape(-1, 3) + .5)
        E = np.zeros((8 * n, D.shape[1])); E[:5 * n] = D; divrows(X, np.sqrt(W), F, V, cen, s.h, cat('sf'), cat('se'), cat('vb'), cat('ve'), np.cumsum([0] + [q.ns for q in C]), np.cumsum([0] + [q.nv for q in C]), o, mix.E2, E, 5 * n, s.only); E[5 * n:] *= np.sqrt(s.weight); E0 = np.zeros((8 * n, D0.shape[1])); E0[:5 * n] = D0; return E, E0


def smooth_share(R, v, k=1):
    """as share, for coarse functions after k two-way sweeps of the fine patches (their energy lowered inside the fine space)"""
    A = R.lv0; C = R.all[1]
    def M(r): x = np.zeros_like(r); r = r.copy(); A.sweep(r, x, False); A.sweep(r, x, True); return x
    def S(e):
        for _ in range(k): e = e - M(A.apply(e))
        return e
    def T(r):
        for _ in range(k): r = r - A.apply(M(r))
        return r
    o = {}; Ps = dict(spline=spline(A))
    for n, P in Ps.items(): o[n] = share(A, v, lambda r: P.T @ T(r), lambda z: S(P @ z), 120)
    o['glued'] = share(A, v, lambda r: down(A, C, T(r)), lambda z: S(up(A, C, z)), 120); return o
