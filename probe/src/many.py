"""Several rigid bodies in one room: the functions, points and solve of lean.py, one carried set, one film scalar and one rigid
motion a body; shares over the room's walls and all bodies. With one body the sums are those of lean.py."""
import itertools
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from numba import njit

import dist
import fast
import lean
import quad
from lean import TRI, chain, solidweight, times, turn


class Space:
    def __init__(self, room, bodies, h, off=(0., 0., 0.), reach=3.0, power=2, layers=(), nk=4):
        self.room, self.bodies, self.h, self.nk = room, list(bodies), float(h), nk
        self.o = room.lo - np.array(off) * h - 1e-12
        self.nc = np.ceil((room.hi - self.o) / h - 1e-9).astype(int)
        self.D, self.p, self.layers = reach * h, power, tuple(layers)
        self.g = self.nc + 3
        self.deg = [tuple(1 if i == k else 2 for i in range(3)) for k in range(3)]
        self.far = [min(2 * self.D, (b.area * self.D / 2 / np.pi) ** (1 / 3)) for b in self.bodies]
        self.half = [np.ceil((b.size() + f) / h + 1e-9).astype(int) for b, f in zip(self.bodies, self.far)]
        self.gb = [2 * q + 3 for q in self.half]
        self.start, n = {}, 0
        m = int(np.prod(self.g))
        for f in ["a"] + ["w%d" % j for j in range(len(layers))]:
            self.start[f] = n
            n += 3 * m
        for i in range(len(self.bodies)):
            self.start["p", i] = n
            n += m
            for f in ["g"] + list(range(len(layers))):
                for q in range(nk):
                    self.start[f, i, q] = n
                    n += 3 * int(np.prod(self.gb[i]))
        self.nf = n
        self.n = n + 6 * len(self.bodies)

    def own(self, i, X):
        b = self.bodies[i]
        y = (X - b.c) @ b.R / self.h
        k = np.clip(np.floor(y).astype(int), -self.half[i], self.half[i] - 1)
        return k + self.half[i], y - k

    def groups(self, X):
        key = np.zeros(len(X), np.int64)
        for i, b in enumerate(self.bodies):
            k = self.own(i, X)[0]
            q = (k[:, 0] * 100 + k[:, 1]) * 100 + k[:, 2] + 1
            q[b.away(X) >= self.far[i]] = 0
            key = key * 10 ** 6 + q
        o = np.argsort(key, kind="stable")
        return np.split(o, np.nonzero(np.diff(key[o]))[0] + 1)

    def cuts(self):
        return [[*b.R[:, i], b.R[:, i] @ b.c + k * self.h] for b, H in zip(self.bodies, self.half) for i in range(3) for k in range(1 - H[i], H[i])]

    def ids(self, c, deg, g):
        r = [np.arange(c[i], c[i] + deg[i] + 1) for i in range(3)]
        return (((r[0][:, None, None] * g[1]) + r[1][None, :, None]) * g[2] + r[2][None, None, :]).ravel()

    def inside(self, X):
        """number of the body a point lies in, -1 outside."""
        o = np.full(len(X), -1)
        for i, b in enumerate(self.bodies):
            o[b.inside(X)] = i
        return o

    def factors(self, X):
        """(factor, two slopes) of every kind alive at the points; lifted shares of the bodies."""
        n = len(X)
        W, N = [solidweight(self.room.walls(X), self.D, self.p, n)], []
        for b in self.bodies:
            d, m, H, G3 = dist.slopes(b.smooth(X))
            R = b.R
            W.append(solidweight([(d, m @ R.T, np.matmul(R, np.matmul(H, R.T)))], self.D, self.p, n))
            N.append((m, np.einsum("nkj,ij->nki", H, R), G3) if np.any(W[-1][0]) else None)
        T, T1, T2 = (sum(w[k] for w in W) for k in range(3))
        T = T + 1 / self.D
        H, F = [], {}
        for i, w in enumerate(W):
            if not np.any(w[0]):
                H.append(None)
                continue
            s = w[0] / T
            s1 = (w[1] - s[:, None] * T1) / T[:, None]
            a = s1[:, :, None] * T1[:, None, :]
            s2 = (w[2] - a - a.transpose(0, 2, 1) - s[:, None, None] * T2) / T[:, None, None]
            H.append(chain(s, s1, s2, s ** 2 * (3 - 2 * s), 6 * s * (1 - s), 6 - 12 * s))
        A = [np.ones(n), np.zeros((n, 3)), np.zeros((n, 3, 3))]
        for q in H:
            if q is not None:
                A = [u - v for u, v in zip(A, q)]
        F["a"] = tuple(A)
        for i, (w, Q) in enumerate(zip(W, H)):
            if Q is None:
                continue
            i -= 1
            if i >= 0:                                  # the ways apart: 1 and the slope of the distance, body axes
                R = self.bodies[i].R
                m, m1, G3 = N[i]
                m2 = np.einsum("ia,nkab,jb->nkij", R, G3, R, optimize=True)
                cut = [(np.ones(n), np.zeros((n, 3)), np.zeros((n, 3, 3)))] + [(m[:, k], m1[:, k], m2[:, k]) for k in range(3)]
                cut = cut[:self.nk]
                q = times(F["a"], Q)
                for g, x in enumerate(cut):
                    F["g", i, g] = times(q, x)
            d = 1 / (w[0] + 2 / self.D)
            d1 = -d[:, None] ** 2 * w[1]
            d2 = -d[:, None, None] ** 2 * w[2] + 2 * d[:, None, None] ** 3 * w[1][:, :, None] * w[1][:, None, :]
            for j, L in enumerate(self.layers):
                e = -np.expm1(-d / L)
                q = times(Q, chain(None, d1, d2, d - L * e, e, (1 - e) / L))
                if i < 0:
                    F["w%d" % j] = q
                else:
                    for g, x in enumerate(cut):
                        F[j, i, g] = times(q, x)
        return F, H[1:]

    def lists(self, c, X):
        """blocks at the points of one group: (kind, body, factors, numbers)."""
        F, H = self.factors(X)
        n = len(X)
        pack = lambda Q: tuple(np.array([q[k] for q in Q]).reshape((-1, n) + (3,) * k) for k in range(3))
        out = []
        f = [k for k in self.start if isinstance(k, str) and k in F]
        out.append(("room", None, pack([F[k] for k in f]), np.concatenate([self.start[k] + d * int(np.prod(self.g)) + self.ids(c, self.deg[d], self.g) for k in f for d in range(3)])))
        for i, b in enumerate(self.bodies):
            if H[i] is None:
                continue
            out.append(("film", i, H[i], self.start["p", i] + self.ids(c, (3, 3, 3), self.g)))
            f = [k for k in self.start if len(k) == 3 and k[1] == i and np.any(F[k][0])]
            if f:
                kb, R = self.own(i, X[:1])[0][0], b.R
                m = int(np.prod(self.gb[i]))
                Q = [(F[k][0], F[k][1] @ R, np.matmul(R.T, np.matmul(F[k][2], R))) for k in f]
                out.append(("own", i, pack(Q), np.concatenate([self.start[k] + d * m + self.ids(kb, self.deg[d], self.gb[i]) for k in f for d in range(3)])))
            out.append(("rigid", i, H[i], self.nf + 6 * i + np.arange(6)))
        return out

    def velocity(self, c, X, x):
        out = np.empty((len(X), 3))
        for q in self.groups(X):
            out[q] = self.speeds(c, X[q], x)
        return out

    def speeds(self, c, X, x):
        out = np.empty((len(X), 3))
        k = self.inside(X)
        V = x[self.nf:].reshape(-1, 6)
        for i, b in enumerate(self.bodies):
            q = k == i
            out[q] = V[i, :3] + np.cross(V[i, 3:], X[q] - b.c)
        o = k < 0
        if o.any():
            Y = X[o]
            u = np.zeros((len(Y), 3))
            T = (Y - self.o) / self.h - np.array(c)
            n = len(Y)
            z = np.zeros((0, n)), np.zeros((0, n, 3))
            for kind, i, S, ids in self.lists(c, Y):
                if kind == "room":
                    u += fast.speed(T, self.h, S[0], S[1], False, np.zeros((n, 3)), x[ids])
                elif kind == "film":
                    u += fast.speed(T, self.h, *z, True, S[1], x[ids])
                elif kind == "own":
                    u += fast.speed(self.own(i, Y)[1], self.h, S[0], S[1], False, np.zeros((n, 3)), x[ids]) @ self.bodies[i].R.T
                else:
                    r, w = Y - self.bodies[i].c, V[i, 3:]
                    L = 0.5 * np.cross(V[i, :3], r) - 0.5 * (r * r).sum(1)[:, None] * w
                    u += np.cross(S[1], L) + S[0][:, None] * (V[i, :3] + np.cross(w, r))
            out[o] = u
        return out


def blocks(s, c, x, q):
    """rows of the strain and of the speed at the points of one group, times the root weight q; numbers of the functions."""
    n = len(x)
    T = (x - s.o) / s.h - np.array(c)
    z = np.zeros((0, n)), np.zeros((0, n, 3)), np.zeros((0, n, 3, 3))
    no = np.zeros((n, 3)), np.zeros((n, 3, 3))
    Bs, Cs, ids = [], [], []
    for kind, i, S, k in s.lists(c, x):
        if kind == "room":
            B, C = fast.rows(T, s.h, *S, False, *no, q, 0)
        elif kind == "film":
            B, C = fast.rows(T, s.h, *z, True, np.ascontiguousarray(S[1]), np.ascontiguousarray(S[2]), q, 0)
        elif kind == "own":
            B, C = fast.rows(s.own(i, x)[1], s.h, *S, False, *no, q, 0)
            R = s.bodies[i].R
            if np.abs(R - np.eye(3)).max() > 0:
                B, C = np.matmul(turn(R), B), np.matmul(R, C)
        else:
            U, G = lean.Space.rigid(SimpleNamespace(body=s.bodies[i]), x, S)
            r2 = np.sqrt(2.0)
            B, C = np.empty((n, 6, 6)), np.empty((n, 3, 6))
            for a in range(3):
                j, l = (a + 1) % 3, (a + 2) % 3
                C[:, a] = U[a] * q[:, None]
                B[:, a] = r2 * G[a, a] * q[:, None]
                B[:, 3 + a] = (G[j, l] + G[l, j]) * q[:, None]
        Bs.append(B)
        Cs.append(C)
        ids.append(k)
    B, C = np.concatenate(Bs, 2), np.concatenate(Cs, 2)
    return B.reshape(-1, B.shape[2]), C.reshape(-1, C.shape[2]), np.concatenate(ids)


def local(s, c, X, w, uo=None, chunk=1500):
    """K, M (upper, packed), push of the old flow for one cell; the numbers of its functions."""
    G = s.groups(X)
    al = [np.concatenate([s.start[k] + d * int(np.prod(s.g)) + s.ids(c, s.deg[d], s.g) for k in s.start if isinstance(k, str) for d in range(3)]), np.arange(s.nf, s.n)]
    for i in range(len(s.bodies)):
        al.append(s.start["p", i] + s.ids(c, (3, 3, 3), s.g))
        f = [k for k in s.start if len(k) == 3 and k[1] == i]
        m = int(np.prod(s.gb[i]))
        for kb in {tuple(s.own(i, X[g[:1]])[0][0]) for g in G}:
            al.append(np.concatenate([s.start[k] + d * m + s.ids(kb, s.deg[d], s.gb[i]) for k in f for d in range(3)]))
    al = np.unique(np.concatenate(al))
    N = len(al)
    K, M, r, hit = np.zeros((N, N)), np.zeros((N, N)), np.zeros(N), np.zeros(N, bool)
    for g in G:
        for a in range(0, len(g), chunk):
            o = g[a:a + chunk]
            q = np.sqrt(w[o])
            B, C, ids = blocks(s, c, X[o], q)
            k = np.searchsorted(al, ids)
            hit[k] = True
            add(K, B.T @ B, k)
            add(M, C.T @ C, k)
            if uo is not None:
                r[k] += C.T @ (uo[o] * q[:, None]).ravel()
    k = np.nonzero(hit)[0]
    a, b = TRI(len(k))
    return al[k], K[k[a], k[b]], M[k[a], k[b]], None if uo is None else r[k]


@njit(cache=False)
def add(K, Q, k):
    for i in range(len(k)):
        for j in range(len(k)):
            K[k[i], k[j]] += Q[i, j]


def job(z):
    new, old, xold, c, X, w, far = z
    uo = None if old is None else old.velocity(c, X, xold)
    return c, far, local(new, c, X, w, uo), w.sum(), len(X), 0.0 if uo is None else float(w @ (uo ** 2).sum(1))


def memory(pool):
    """GB: largest so far of this process and of each helper, added (an upper bound of the whole)."""
    import re
    o = 0.0
    for p in ["self"] + [w.pid for w in (pool._pool if pool else [])]:
        o += int(re.search(r"VmHWM:\s+(\d+)", open("/proc/%s/status" % p).read())[1]) / 1e6
    return o


def one():
    import numba
    numba.set_num_threads(1)


class March:
    """points(new, old, shells, march) yields (cell, X, w, far flag): points outside the new bodies; far cells never change.
    X None: a far cell seen before."""

    def __init__(self, room, bodies, h, points, mu=1.0, rho=0.0, layers=(), fine=(), ridge=1e-13, refine=1, pool=None, **arg):
        self.pool = pool
        self.arg = dict(h=h, layers=layers, **arg)
        self.shells = sorted([2 * L for L in layers] + [2 * min(layers) * f for f in fine])
        self.room, self.h, self.mu, self.rho, self.points, self.ridge, self.refine = room, h, mu, rho, points, ridge, refine
        self.space = Space(room, bodies, **self.arg)
        self.x = np.zeros(self.space.n)
        self.cache, self.info = {}, {}

    def solve(self, new, A, B):
        """free part for right sides B (n, k), rigid part prescribed by the caller; A upper csr."""
        nf = new.nf
        d = A.diagonal()[:nf]
        use = np.nonzero(d > 1e-26 * d.max())[0]
        s = 1 / np.sqrt(d[use])
        Q = sp.diags(s) @ A[use][:, use] @ sp.diags(s)
        top = np.zeros(nf)
        cut = sorted(new.start.values()) + [nf]
        for u, v in zip(cut[:-1], cut[1:]):
            top[u:v] = d[u:v].max(initial=0)
        Q = sp.csr_matrix(Q + self.ridge * sp.diags(np.maximum(1, top[use] / d[use])))      # a share of the largest of the kind
        Q.sort_indices()
        t = time.time()
        import pypardiso
        ps = pypardiso.PyPardisoSolver(mtype=2)
        ps.factorize(Q)
        R = np.asfortranarray(s[:, None] * B[use])
        y = ps.solve(Q, R).reshape(len(use), -1)
        diag = Q.diagonal()[:, None]                    # the whole matrix times y, from its upper half (less memory)
        for _ in range(self.refine):
            y = y + ps.solve(Q, np.asfortranarray(R - (Q @ y + Q.T @ y - diag * y))).reshape(len(use), -1)
        try:
            self.info["factor_GB"] = 8e-9 * ps.get_iparm(18)
        except Exception:
            pass
        ps.free_memory(everything=True)
        X = np.zeros((nf, B.shape[1]))
        X[use] = s[:, None] * y
        self.info.update(unknowns=len(use), nnz=Q.nnz, t_solve=time.time() - t)
        return X

    def assemble(self, new, old, xold):
        rhs = np.zeros(new.n)
        I, J, VK, VM = [], [], [], []
        tot = [0, 0]
        sq = vol = 0.0
        npt = size = big = 0

        def flush():
            if I:
                ij = (np.concatenate(I), np.concatenate(J))
                for k, v in enumerate((VK, VM)):
                    tot[k] = sp.csr_matrix((np.concatenate(v), ij), (new.n, new.n)) + tot[k]
            for q in (I, J, VK, VM):
                q.clear()
        def work():
            for c, X, w, far in self.points(new, old, self.shells, self):
                if X is not None:
                    yield new, old, None if old is None else xold, c, X, w, far
                    continue
                nonlocal vol, sq
                ids, K, M, v = self.cache[c]
                a, b = TRI(len(ids))
                r = None
                if old is not None:
                    y = xold[ids]
                    r = np.bincount(a, M * y[b], len(ids)) + np.bincount(b, M * y[a], len(ids)) - M[a == b] * y
                    sq += y @ r
                vol += v
                done.append((ids, K, M, r))
        done = []
        todo = sorted(work(), key=lambda z: -len(z[4]))

        def results():
            yield from done
            nonlocal vol, sq, npt
            for c, far, q, v, n, e in (self.pool.imap_unordered(job, todo) if self.pool else map(job, todo)):
                vol += v
                sq += e
                npt += n
                if far:
                    self.cache[c] = (*q[:3], v)
                yield q
        for ids, K, M, r in results():
            a, b = TRI(len(ids))
            if r is not None:
                rhs[ids] += r
            big = max(big, len(ids))
            ia, ib = ids[a], ids[b]
            I.append(np.minimum(ia, ib).astype(np.int32))
            J.append(np.maximum(ia, ib).astype(np.int32))
            VK.append(K)
            VM.append(M)
            size += len(K)
            if size > 8e6:
                flush()
                size = 0
        flush()
        self.info.update(points=npt, volume=vol + sum(b.vol for b in new.bodies), biggest=big)
        return tot[0], tot[1], rhs, sq

    def step(self, bodies, dt, V=None, load=None, mass=None):
        """speeds V (6 a body) told; or load (6 a body) and mass (6n numbers, on the diagonal): speeds from
        mass (V - Vold) / dt = load - force on the fluid, solved together with the flow."""
        t0 = time.time()
        old, xo = self.space, self.x
        new = Space(self.room, bodies, **self.arg)
        al = 0.0 if dt is None else self.rho / dt
        K, M, r, sq = self.assemble(new, old if al else None, xo)
        t1 = time.time() - t0
        nf = new.nf
        A = sp.csr_matrix(self.mu * K + al * M)
        KR = A[:nf][:, nf:].toarray()
        KK = A[nf:][:, nf:].toarray()
        KK = KK + np.triu(KK, 1).T
        Y = self.solve(new, A, np.concatenate([al * r[:nf, None], -KR], 1))
        S = KK + KR.T @ Y[:, 1:]
        g = al * r[nf:] - KR.T @ Y[:, 0]
        if V is None:
            m = np.diag(mass) / dt
            V = np.linalg.solve(S + m, np.asarray(load, float) + g + m @ xo[old.nf:])
        V = np.asarray(V, float).ravel()
        x = np.concatenate([Y[:, 0] + Y[:, 1:] @ V, V])
        sym = lambda Z: float(2 * (x @ (Z @ x)) - Z.diagonal() @ (x * x))
        kf, ko = 0.5 * self.rho * sym(M), 0.5 * self.rho * sq
        self.space, self.x = new, x
        self.info.update(t_setup=t1, t_step=time.time() - t0)
        return dict(V=V, fluid=S @ V - g, loss=self.mu * sym(K), K=kf, Kold=ko, Kdiff=kf + ko - self.rho * float(r @ x), S=S, **self.info)


# ---------------------------------------------------------------- points
def bycell(new, X, w, far=False):
    k = np.clip(np.floor((X - new.o) / new.h).astype(int), 0, new.nc - 1)
    key = (k[:, 0] * new.nc[1] + k[:, 1]) * new.nc[2] + k[:, 2]
    o = np.argsort(key, kind="stable")
    for q in np.split(o, np.nonzero(np.diff(key[o]))[0] + 1):
        yield tuple(int(v) for v in k[q[0]]), X[q], w[q], far


def along(c, e, wa, br, n, h, power=2):
    """points on rays c + r e between the sorted breaks br (rays, m): n and more by the length."""
    a, L = br[:, :-1], np.diff(br, axis=1)
    r, k = np.nonzero(L > 1e-10 * h)
    a, L = a[r, k], L[r, k]
    m = n + np.ceil(quad.RISE * L / h - .5).astype(int)
    Xs, Ws = [], []
    for q in np.unique(m):
        t, w = quad.gauss01(int(q))
        i = m == q
        rr = a[i, None] + L[i, None] * t
        cc = c if c.ndim == 1 else c[r[i]][:, None]
        Xs.append((cc + rr[:, :, None] * e[r[i]][:, None]).reshape(-1, 3))
        Ws.append((wa[r[i]][:, None] * L[i, None] * w * rr ** power).ravel())
    return np.concatenate(Xs), np.concatenate(Ws)


def planehits(c, e, q):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num((q[3] - c @ np.array(q[:3])) / (e @ np.array(q[:3])), nan=0, posinf=0, neginf=0)


def spherehits(c, e, m, a):
    q = m - c
    B, s = e @ q, (e @ q) ** 2 - (q * q).sum(-1) + a * a
    s = np.sqrt(np.maximum(s, 0))
    return B - s, B + s


class Rays:
    """balls in a box room, at most two: rays from each centre to the walls or to the plane half way between the balls."""

    def __init__(self, nang=72, n=4):
        self.nang, self.n = nang, n

    def __call__(self, new, old, shells, m):
        room, h = new.room, new.h
        B = new.bodies
        ct, wt = np.polynomial.legendre.leggauss(self.nang)
        nf = 2 * self.nang
        ph = (np.arange(nf) + .37) * np.pi / self.nang
        st = np.sqrt(1 - ct ** 2)
        E = np.stack([(st[:, None] * np.cos(ph)).ravel(), (st[:, None] * np.sin(ph)).ravel(), np.repeat(ct, nf)], 1)
        wa = np.repeat(wt, nf) * np.pi / self.nang
        planes = [[*np.eye(3)[i], new.o[i] + k * h] for i in range(3) for k in range(new.nc[i] + 1)]
        planes += [[*np.eye(3)[i], v] for i in range(3) for s in shells for v in (room.lo[i] + s, room.hi[i] - s)] + new.cuts()
        Xs, Ws = [], []
        for i, b in enumerate(B):
            c, e = b.c, E
            if len(B) == 2:                             # the pole towards the other ball
                o = B[1 - i]
                d = o.c - c
                D = np.linalg.norm(d)
                z = d / D
                x = np.cross(z, np.eye(3)[np.argmin(np.abs(z))])
                x /= np.linalg.norm(x)
                e = E @ np.array([x, np.cross(z, x), z])
                mid = [*z, z @ c + (D + b.a - o.a) / 2]
            with np.errstate(divide="ignore"):
                far = np.min([np.where(e[:, k] > 0, (room.hi[k] - c[k]) / e[:, k], np.where(e[:, k] < 0, (room.lo[k] - c[k]) / e[:, k], np.inf)) for k in range(3)], 0)
            if len(B) == 2:
                t = planehits(c, e, mid)
                far = np.where(t > 0, np.minimum(far, t), far)
            br = [np.full(len(e), b.a), far] + [np.full(len(e), b.a + s) for s in shells] + [planehits(c, e, q) for q in planes]
            for j, q in enumerate(B):
                if j != i:
                    br += [v for s in shells for v in spherehits(c, e, q.c, q.a + s)]
            if old is not None:
                br += [v for q in old.bodies for v in spherehits(c, e, q.c, q.a)]
            br = np.sort(np.clip(np.stack(br, 1), b.a, np.maximum(far, b.a)[:, None]), 1)
            X, W = along(c, e, wa, br, self.n, h)
            Xs.append(X)
            Ws.append(W)
        yield from bycell(new, np.concatenate(Xs), np.concatenate(Ws))


class Bricks:
    """level boxes in a box room: bricks between the planes of the lattices, the walls' shells, the old and the new faces; then at
    the shells round (and across the edges of) each body, only where a brick lies within the shell."""

    def __init__(self, n=4):
        self.n = n

    def __call__(self, new, old, shells, m):
        room, h = new.room, new.h
        solids = new.bodies + ([] if old is None else old.bodies)
        for c in itertools.product(*[range(k) for k in new.nc]):
            lo = new.o + np.array(c) * h
            lo, hi = np.maximum(lo, room.lo), np.minimum(lo + h, room.hi)
            if np.any(hi - lo < 1e-9 * h):
                continue
            gap = [np.linalg.norm(np.maximum(np.maximum(lo - s.c - s.half, s.c - s.half - hi), 0)) for s in solids]
            far = all(g >= f for g, f in zip(gap, new.far * 2))
            if far and c in m.cache:
                yield c, None, None, True
                continue
            b = []
            for i in range(3):
                e = [] if far else [q[3] / q[i] for q in new.cuts() if abs(q[i]) > .5]
                b.append(quad.breaks(lo[i], hi[i], room.lo[i], room.hi[i], shells, e))
            P = [np.array([[b[0][i], b[1][j], b[2][k]], [b[0][i + 1], b[1][j + 1], b[2][k + 1]]]) for i, j, k in itertools.product(*[range(len(q) - 1) for q in b])]
            if not far:
                for s in solids:                        # the faces: only what the body overlaps
                    P = self.cut(P, s, 0.0, [0.0], h)
                P = [p for p in P if not any(np.all(np.abs(p.mean(0) - s.c) < s.half) for s in new.bodies)]
                for g in sorted(shells, reverse=True):
                    for s in new.bodies:
                        P = self.cut(P, s, g, [-g, 0.0, g], h)
            X, W = [], []
            for p in P:
                q = [quad.gauss01(quad.need(self.n, p[1, i] - p[0, i], h)) for i in range(3)]
                x = [p[0, i] + (p[1, i] - p[0, i]) * q[i][0] for i in range(3)]
                X.append(np.stack(np.meshgrid(*x, indexing="ij"), -1).reshape(-1, 3))
                W.append((np.prod(p[1] - p[0]) * q[0][1][:, None, None] * q[1][1][:, None] * q[2][1]).ravel())
            if X:
                yield c, np.concatenate(X), np.concatenate(W), far

    @staticmethod
    def cut(P, s, g, at, h):
        """bricks nearer than g to the body, cut at its faces moved by `at`."""
        tol = 1e-10 * h
        for i in range(3):
            out = []
            v = [s.c[i] + e * (s.half[i] + a) for e in (-1, 1) for a in at if s.half[i] + a > 0]
            for p in P:
                if np.any(np.maximum(p[0] - s.c - s.half, s.c - s.half - p[1]) >= g - tol):
                    out.append(p)
                    continue
                z = [p[0, i]] + sorted(x for x in v if p[0, i] + tol < x < p[1, i] - tol) + [p[1, i]]
                for a, b in zip(z[:-1], z[1:]):
                    if b - a > tol:
                        q = p.copy()
                        q[0, i], q[1, i] = a, b
                        out.append(q)
            P = out
        return P


def _size(b):
    return np.asarray(getattr(b, "half", getattr(b, "a", 0.0))) * np.ones(3)


for _k in (lean.Box, lean.Ball):
    _k.size = _size
    _k.away = lambda b, X: b.dist(X)[0]
