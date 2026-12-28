"""Fast solver for the lean matrix as it stands (seats/r6mv4 form 2): same functions, same numbers, same order; nothing of the form is changed.
M = patches forward, half lattice exactly, patches backward. A patch: every kind of function met by the gradients of 3 x 3 x 3 neighbouring
scalars, on the room's lattice and on the carried one (any turn), with the film nodes there.
Conjugate directions for several loads side by side; stops on its own measure r'Mr (a square: twice the energy of the error)."""
import time

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
from numba import get_num_threads, get_thread_id, njit, prange
from scipy.linalg import lapack as la


@njit(parallel=True, cache=False)
def resid(ptr, idx, dat, d, B, X, R):
    """R = (B - K X) on the rows d."""
    m = X.shape[1]
    for i in prange(len(d)):
        r = d[i]
        v = np.zeros(m)
        for q in range(ptr[r], ptr[r + 1]):
            c, w = idx[q], dat[q]
            for k in range(m):
                v[k] += w * X[c, k]
        for k in range(m):
            R[i, k] = B[r, k] - v[k]


@njit(parallel=True, cache=False)
def block(ptr, idx, dat, d, pos, A):
    for i in prange(len(d)):
        r = d[i]
        for j in range(len(d)):
            A[i, j] = 0.
        for q in range(ptr[r], ptr[r + 1]):
            j = pos[idx[q]]
            if j >= 0:
                A[i, j] = dat[q]


def threads(n):
    """threads of the matrix products and factors (numpy's and scipy's own libraries)."""
    import ctypes
    import glob
    import os
    import scipy
    for lib in (np, scipy):
        for p in glob.glob(os.path.join(os.path.dirname(lib.__file__), "..", "*.libs", "*openblas*")):
            c = ctypes.CDLL(p)
            for q in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads", "openblas_set_num_threads64_", "openblas_set_num_threads"):
                if hasattr(c, q):
                    getattr(c, q)(int(n))
                    break


@njit(cache=False)
def _whole(ptr, idx, dat, n):
    new = np.zeros(n + 1, np.int64)
    for i in range(n):
        for q in range(ptr[i], ptr[i + 1]):
            j = idx[q]
            new[i + 1] += 1
            if j != i:
                new[j + 1] += 1
    new = np.cumsum(new)
    pos = new[:-1].copy()
    ix, v = np.empty(new[-1], np.int32), np.empty(new[-1])
    for i in range(n):                                          # lower part first: columns come in order
        for q in range(ptr[i], ptr[i + 1]):
            j = idx[q]
            if j != i:
                ix[pos[j]], v[pos[j]] = i, dat[q]
                pos[j] += 1
    for i in range(n):
        for q in range(ptr[i], ptr[i + 1]):
            ix[pos[i]], v[pos[i]] = idx[q], dat[q]
            pos[i] += 1
    return new, ix, v


def whole(Q):
    """upper part -> the whole symmetric matrix, columns in order."""
    Q.sort_indices()
    p, i, v = _whole(Q.indptr, Q.indices, Q.data, Q.shape[0])
    return sp.csr_matrix((v, i, p), Q.shape)


@njit(parallel=True, cache=False, fastmath=True)
def _together(pp, pd, fp, fd, B, nt):
    """sum over patches of (L L')^-1 B; L packed by columns. Patches in parallel."""
    n, m = B.shape
    W = np.zeros((nt, m, n))
    for p in prange(len(pp) - 1):
        d = pd[pp[p]:pp[p + 1]]
        k, w = len(d), W[get_thread_id()]
        L = fd[fp[p]:fp[p] + k * (k + 1) // 2]
        r = np.empty(k)
        for a in range(m):
            for i in range(k):
                r[i] = B[d[i], a]
            o = 0
            for j in range(k):
                r[j] /= L[o]
                v = r[j]
                c = L[o:o + k - j]
                t = r[j:]
                for i in range(1, k - j):
                    t[i] -= c[i] * v
                o += k - j
            for j in range(k - 1, -1, -1):
                o -= k - j
                c = L[o:o + k - j]
                t = r[j:]
                v = 0.
                for i in range(1, k - j):
                    v += c[i] * t[i]
                r[j] = (r[j] - v) / L[o]
            for i in range(k):
                w[a, d[i]] += r[i]
    X = np.empty((n, m))
    for i in prange(n):
        for a in range(m):
            v = 0.
            for t in range(nt):
                v += W[t, a, i]
            X[i, a] = v
    return X


def mul(K, X):
    R = np.empty_like(X)
    resid(K.indptr, K.indices, K.data, np.arange(len(X)), np.zeros_like(X), np.ascontiguousarray(X), R)
    return -R


def places(S, use):
    """for every unknown: field, direction (3: film), index on its lattice."""
    names = sorted(S.start, key=S.start.get)
    st = np.array([S.start[f] for f in names])
    F = np.searchsorted(st, use, side="right") - 1
    own = np.array([S.carried(f) for f in names])[F]
    film = np.array([f == "p" for f in names])[F]
    q = use - st[F]
    m = np.where(own, int(np.prod(S.gb)), S.m)
    k = np.where(film, 3, q // m)
    q = q % m
    g = np.where(own[:, None], np.asarray(S.gb)[None], np.asarray(S.g)[None])
    I = np.stack([q // (g[:, 1] * g[:, 2]), q // g[:, 2] % g[:, 1], q % g[:, 2]], 1)
    return names, F, k, I, own


def patches(S, use, wide=3, stride=2, film=1.5, by="place"):
    """lists of unknowns. Scalar i sits at (i - 1/2) h of its lattice, an edge function of direction k joins the scalars i, i + 1 along k; film node i at i - 1."""
    names, F, k, I, own = places(S, use)
    h, R = S.h, S.body.R
    e = (np.arange(3)[None] == k[:, None]).astype(int)
    room, car, flm = np.nonzero(~own & (k < 3))[0], np.nonzero(own)[0], np.nonzero(k == 3)[0]
    c0 = (S.body.c - S.o) / h                                    # body's knot, room's cells
    out, seen = [], set()

    def patch(x, box=None):
        """x: middle of the patch, room's cells."""
        lo = x - wide / 2 if box is None else box - .5
        # scalars with middle in [lo, lo + wide): i - 1/2
        a = np.ceil(lo + .5 - 1e-9).astype(int)
        m = np.all((I[room] + e[room] >= a) & (I[room] <= a + wide - 1), 1)
        L = [room[m]]
        y = (x - c0) @ R + S.half                                # own lattice's cells
        a = np.ceil(y - wide / 2 + .5 - 1e-9).astype(int)
        L.append(car[np.all((I[car] + e[car] >= a) & (I[car] <= a + wide - 1), 1)])
        L.append(flm[np.all(np.abs(I[flm] - 1 - x) <= film + 1e-9, 1)])
        d = np.concatenate(L)
        for d in ([d] if by == "place" else [d[F[d] == f] for f in np.unique(F[d])]):
            d = np.sort(d)
            if len(d) and d.tobytes() not in seen:
                seen.add(d.tobytes())
                out.append(d)
    n = S.g
    for i in np.ndindex(*[len(range(2 - wide, n[a] + 1, stride)) for a in range(3)]):
        w = 2 - wide + stride * np.array(i)
        patch(w + (wide - 1) / 2 - .5)
    # nobody left out: a carried or film place not met (possible at a turn) gets a patch of its own
    free = np.ones(len(use), bool)
    for d in out:
        free[d] = False
    extra = 0
    while free.any():
        j = np.nonzero(free)[0][0]
        y = I[j] - .5
        x = c0 + R @ (y - S.half) if own[j] else (y if k[j] < 3 else I[j] - 1.)
        q = len(out)
        patch(x)
        for d in out[q:]:
            free[d] = False
        extra += 1
        assert not free[j]
    return out, extra


def stencil(v, o, n):
    W = sp.lil_matrix((n, n + 4))
    for c in range(n + 4):
        for k, x in enumerate(v):
            if 0 <= 2 * c + o + k < n:
                W[2 * c + o + k, c] = x
    return W.tocsr()


def half(S, use):
    """the functions of the lattice twice as wide, written in the fine ones (both lattices, all fields)."""
    names = sorted(S.start, key=S.start.get)
    B = []

    def three(v, g):
        return sp.kron(sp.kron(stencil(*v[0], g[0]), stencil(*v[1], g[1])), stencil(*v[2], g[2]))
    q2, q1, q3 = ((.25, .75, .75, .25), -2), ((.5, 1., .5), -1), ((.125, .5, .75, .5, .125), -3)
    memo = {}
    for f in names:
        o = S.carried(f)
        key = "p" if f == "p" else o
        if key not in memo:
            g = [int(v) for v in (S.gb if o else S.g)]
            memo[key] = three([q3] * 3, g) if f == "p" else sp.block_diag([three([q1 if i == k else q2 for i in range(3)], g) for k in range(3)])
        B.append(memo[key])
    P = sp.block_diag(B).tocsr()[use].tocsc()
    P = P[:, np.diff(P.indptr) > 0]
    return P.tocsr()


def factor(A, ridge, dense=6000):
    s = 1 / np.sqrt(A.diagonal())
    if A.shape[0] > dense:                                        # many open cells: a sparse factor
        import pypardiso
        U = sp.csr_matrix(sp.triu(sp.diags(s) @ A @ sp.diags(s)) + ridge * sp.identity(len(s)))
        U.sort_indices()
        ps = pypardiso.PyPardisoSolver(mtype=2)
        ps.factorize(U)

        def go(b):
            return s[:, None] * ps.solve(U, np.asfortranarray(s[:, None] * b)).reshape(b.shape)
        go.close = lambda: ps.free_memory(everything=True)
        return go
    B = (sp.diags(s) @ A @ sp.diags(s)).toarray(order="F")
    B[np.diag_indices(len(B))] += ridge
    L = sl.cholesky(B, lower=True, overwrite_a=True, check_finite=False)
    go = lambda b: s[:, None] * sl.cho_solve((L, True), s[:, None] * b, check_finite=False)
    go.close = lambda: None
    return go


class Fast:
    """K: the whole symmetric matrix scaled to unit diagonal, on the unknowns `use` with scales s."""

    def __init__(self, S, K, use, s, ridge=1e-9, coarse=True, rigid=0, single=False, mode="turn", **k):
        t = time.time()
        self.K, self.mode = K, mode
        self.p, self.extra = patches(S, use, **k)
        n = K.shape[0]
        pos = np.full(n, -1)
        self.f, self.raised, alike = [], 0, {}
        _, F, k_, I, own = places(S, use)
        for d in self.p:
            A = np.empty((len(d), len(d)))
            pos[d] = np.arange(len(d))
            block(K.indptr, K.indices, K.data, d, pos, A)
            pos[d] = -1
            # places that look alike (open water, along a flat wall) share one factor: same functions, same numbers to 1e-12
            j = I[d] - I[d].min(0)
            key = (len(d), F[d].tobytes(), k_[d].tobytes(), j.tobytes()) if not own[d].any() and d[-1] < n else None
            same = next((q for q, Z in alike.get(key, []) if np.abs(Z - A).max() < 1e-12), None) if key else None
            if same is not None:
                self.f.append(self.f[same])
                continue
            if key and len(alike.setdefault(key, [])) < 3:
                alike[key].append((len(self.f), A))
            r = ridge
            while True:                                           # single precision: a ridge its roundoff can bear; only the speed can feel it
                Z = np.asfortranarray(A, np.float32 if single else float)
                Z[np.diag_indices(len(d))] += r
                f, i = (la.strttf if single else la.dtrttf)(Z, transr="N", uplo="L")
                f, i = (la.spftrf if single else la.dpftrf)(len(d), f, transr="N", uplo="L")
                if i == 0:
                    break
                r *= 4
                self.raised += 1
            self.f.append(f)
        if mode == "sum":
            o = np.random.default_rng(0).permutation(len(self.p))          # shared out evenly over the threads
            L = [len(self.p[i]) for i in o]
            self.pp, self.pd = np.r_[0, np.cumsum(L)], np.concatenate([self.p[i] for i in o])
            first = {}
            for f in self.f:
                first.setdefault(id(f), len(first))
            size = [0] * len(first)
            for f in self.f:
                size[first[id(f)]] = len(f)
            start = np.r_[0, np.cumsum(size)]
            self.fp = np.array([start[first[id(self.f[i])]] for i in o])
            self.fd = np.empty(start[-1])
            for f, i in {id(self.f[i]): (self.f[i], i) for i in range(len(self.f))}.values():
                self.fd[start[first[id(f)]]:start[first[id(f)] + 1]] = la.dtfttp(len(self.p[i]), f, transr="N", uplo="L")[0]
            self.f = []
            self.size, self.kinds = 8e-9 * len(self.fd), len(first)
        self.t_patch = time.time() - t
        t = time.time()
        self.C = None
        if coarse:
            P = half(S, use)
            P = (sp.diags(1 / s) @ P).tocsr()                     # scaled unknowns y = x / s
            if rigid:                                             # numbers that act on the whole body stay as they are
                P = sp.block_diag([P, sp.identity(rigid)]).tocsr()
            Kc = (P.T @ (K @ P)).tocsr()
            live = Kc.diagonal() > 1e-14 * Kc.diagonal().max()
            live = Kc.diagonal() > 0
            self.P, Kc = P[:, live], Kc[live][:, live]
            self.C = factor(Kc, ridge)
            self.nc = Kc.shape[0]
        self.t_coarse = time.time() - t
        self.info = dict(patches=len(self.p), kinds=getattr(self, "kinds", 0), big=max(map(len, self.p)), extra=self.extra, coarse=getattr(self, "nc", 0),
                         raised=self.raised, patch_GB=getattr(self, "size", 1e-9 * sum({id(f): f.nbytes for f in self.f}.values())), t_patch=self.t_patch, t_coarse=self.t_coarse)

    def close(self):
        if self.C is not None:
            self.C.close()

    def sweep(self, B, X, back):
        K = self.K
        for i in (range(len(self.p) - 1, -1, -1) if back else range(len(self.p))):
            d = self.p[i]
            R = np.empty((len(d), B.shape[1]))
            resid(K.indptr, K.indices, K.data, d, B, X, R)
            f = self.f[i]
            if f.dtype == np.float32:                             # scaled to size one first: no underflow late in a run
                z = np.maximum(np.abs(R).max(0), 1e-300)
                y = la.spftrs(len(d), f, np.asfortranarray(R / z, np.float32), transr="N", uplo="L")[0] * z
            else:
                y = la.dpftrs(len(d), f, np.asfortranarray(R), transr="N", uplo="L")[0]
            X[d] += y

    def together(self, B):
        """all patches from the same residual, answers added (cheap: no product with the matrix between patches)."""
        return _together(self.pp, self.pd, self.fp, self.fd, np.ascontiguousarray(B), get_num_threads())

    def __call__(self, B):
        if self.mode == "sum":
            c = lambda R: self.P @ self.C(self.P.T @ R)
            X = c(B)
            X = X + self.together(B - mul(self.K, X)) / 8
            return X + c(B - mul(self.K, X))
        X = np.zeros_like(B)
        self.sweep(B, X, False)
        if self.C is not None:
            X += self.P @ self.C(self.P.T @ (B - mul(self.K, X)))
        self.sweep(B, X, True)
        return X


def cg(V, B, scale, tol=1e-8, most=60, X0=None, truth=None, push=None, every=True):
    """scale(X) -> what the measure is divided by, load by load. truth, push: record the true energy error and the largest error of push'X."""
    K = V.K
    X = np.zeros_like(B) if X0 is None else X0.copy()
    R = B - mul(K, X)
    P = None
    H, done = [], np.full(B.shape[1], -1)
    en = None
    for it in range(most + 1):
        Z = V(R)
        rz = (R * Z).sum(0)
        if every or it in (0, 1, 2, 4, 8, 16, 32) or (np.abs(rz) < 10 * tol * en).any():     # one product more: not every time
            en = scale(X)
        row = [np.abs(rz) / np.maximum(en, 1e-300)]
        if truth is not None:
            e = truth - X
            row += [np.abs((e * R).sum(0)) / en, np.abs(push(e)).max(0)]
        H.append(row)
        done[(row[0] < tol) & (done < 0)] = it
        if (done >= 0).all() or it == most:
            break
        P = Z if P is None else Z + rz / np.where(ro > 0, ro, 1) * P
        P = np.ascontiguousarray(P)
        Q = mul(K, P)
        a = rz / np.maximum((P * Q).sum(0), 1e-300)
        X = X + a * P
        R = R - a * Q
        ro = rz
    return X, done, H
