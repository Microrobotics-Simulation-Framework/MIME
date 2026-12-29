"""Calculation points in two smooth shares: points that ride with the body, on its own carried cells, and points of the room, on its lattice.
share of the riding points  s(X) = F(place in the body's axes) x product over the walls of G(d_b / (d_b + d_w))
F: 1 up to IN cells off the body's sides, nought at OUT. G: 1 while the wall is far compared with the body, nought at the wall. The room takes 1 - s: together
always 1, so no part is read twice or never, whatever the pose, and nothing changes suddenly. A piece is halved, one way at a time, while the share or a layer's
fall that it can see changes by over CHANGE along it. Numbers IN, OUT, CHANGE, .2, .8 are about points only: their error goes with n.
Every function's products are read at the same points, so the matrix stays positive. No body, wall or tilt is named."""
import threading
import time

import numpy as np
import scipy.sparse as sp
from numba import njit

import lean
import quad
import quick

IN, OUT, CHANGE = .75, 1.75, .6


def smooth(t):
    t = np.clip(t, 0, 1)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def ways(body, room, X):
    """nearest way to the solid, ways to the six walls, place in the body's axes"""
    y = (X - body.c) @ body.R
    q = np.maximum(np.abs(y) - body.half, 0)
    return np.sqrt((q * q).sum(-1)), np.concatenate([X - room.lo, room.hi - X], -1), y


def share(body, room, h, X):
    d, w, y = ways(body, room, X)
    F = np.prod(1 - smooth((np.abs(y) - body.half - IN * h) / ((OUT - IN) * h)), -1)
    r = d[..., None] / np.maximum(d[..., None] + np.maximum(w, 0), 1e-300)
    G = np.prod(1 - smooth((r - .2) / .6), -1) * (w > 0).all(-1)
    return F * G, d, w


def grid(cuts):
    e = [np.unique(np.round(c, 13)) for c in cuts]
    I = np.stack(np.meshgrid(*[np.arange(len(v) - 1) for v in e], indexing="ij"), -1).reshape(-1, 3)
    return np.stack([e[d][I[:, d]] for d in range(3)], 1), np.stack([e[d][I[:, d] + 1] for d in range(3)], 1)


def halved(lo, hi, seen, rounds=8):
    """seen(X (m, 27, 3)) -> arguments (m, 27, k): halve the way along which one changes most, while by over CHANGE."""
    T = np.stack(np.meshgrid(*[[0.02, .5, .98]] * 3, indexing="ij"), -1).reshape(-1, 3)
    out = []
    for _ in range(rounds):
        A = seen(lo[:, None] + (hi - lo)[:, None] * T).reshape(len(lo), 3, 3, 3, -1)
        c = np.stack([(A.max(k) - A.min(k)).reshape(len(lo), -1).max(1) for k in (1, 2, 3)], 1)
        c = np.where(hi - lo > 1e-3 * (hi - lo).max(1, keepdims=True), c, 0)
        go = c.max(1) > CHANGE
        out.append((lo[~go], hi[~go]))
        if not go.any():
            break
        lo, hi, k = lo[go], hi[go], c[go].argmax(1)
        mid = (lo + hi) / 2
        a, b, i = hi.copy(), lo.copy(), np.arange(len(lo))
        a[i, k], b[i, k] = mid[i, k], mid[i, k]
        lo, hi = np.concatenate([lo, b]), np.concatenate([a, hi])
    else:
        out.append((lo, hi))
    return np.concatenate([q[0] for q in out]), np.concatenate([q[1] for q in out])


def gauss(lo, hi, n, h):
    """product points in the pieces; quad.need: a point more on a stretch of a cell"""
    c = np.stack([[quad.need(n, L, h, None) for L in q] for q in hi - lo]) if len(lo) else np.zeros((0, 3), int)
    X, W, I = [], [], []
    for k in np.unique(c, axis=0):
        j = np.nonzero((c == k).all(1))[0]
        g = [quad.gauss01(int(v)) for v in k]
        P = np.stack(np.meshgrid(*[v[0] for v in g], indexing="ij"), -1).reshape(-1, 3)
        w = np.einsum("i,j,k->ijk", *[v[1] for v in g]).ravel()
        X.append((lo[j][:, None] + (hi - lo)[j][:, None] * P).reshape(-1, 3))
        W.append((np.prod(hi[j] - lo[j], 1)[:, None] * w).ravel())
    return np.concatenate(X), np.concatenate(W)


class Cloud:
    def __init__(self, room, h, shells, layers, n, nr=None):
        self.room, self.h, self.shells, self.layers, self.n, self.nr = room, h, list(shells), np.array(layers), n, nr or n
        self.kept = {}

    def still(self, body):
        """the riding pieces before halving: the same at every pose"""
        key = tuple(body.half)
        if key not in self.kept:
            cuts = []
            for a in body.half:
                m = np.ceil((a + OUT * self.h) / self.h)
                v = np.r_[np.arange(-m, m + 1) * self.h, a + OUT * self.h, a + IN * self.h, a, [a + q for q in self.shells], [a - q for q in self.shells if 0 < q < a]]
                v = np.r_[v, -v]
                cuts.append(v[np.abs(v) <= a + OUT * self.h + 1e-12])
            lo, hi = grid(cuts)
            ins = (np.abs((lo + hi) / 2) < body.half).all(1)
            self.kept[key] = lo[~ins], hi[~ins]
        return self.kept[key]

    def ride(self, body):
        lo, hi = self.still(body)
        go = lambda Y: body.c + Y @ body.R.T

        def seen(Y):
            s, d, w = share(body, self.room, self.h, go(Y))
            on = (s > 1e-12).any(1)[:, None, None]
            m = np.maximum(w, 0)
            return on * np.concatenate([s[..., None]] + [np.exp(-m / L) for L in self.layers], -1)
        lo, hi = halved(lo, hi, seen)
        Y, w = gauss(lo, hi, self.n, self.h)
        X = go(Y)
        f = share(body, self.room, self.h, X)[0]
        w = w * f
        k = w > 0
        self.Y, self.full = Y[k], f[k] == 1             # full: no wall, no fading: the same at every pose
        return X[k], w[k]

    def rest(self, body, S):
        """the room's points in all cells the riding share or the body's functions reach; the other cells as a list of numbers"""
        near, far = [], []
        for c in S.cells():
            lo, hi = S.box(c)
            if np.any(hi - lo < 1e-9 * self.h):
                continue
            g = np.linalg.norm(np.maximum(np.maximum(lo - body.c - body.reach(), body.c - body.reach() - hi), 0))
            (far if g >= S.far else near).append(c)
        L, H = [], []
        for c in near:
            lo, hi = S.box(c)
            a, b = grid([quad.breaks(lo[i], hi[i], self.room.lo[i], self.room.hi[i], self.shells) for i in range(3)])
            L.append(a)
            H.append(b)
        lo, hi = np.concatenate(L), np.concatenate(H)

        def seen(X):
            s, d, w = share(body, self.room, self.h, X)
            on = (s < 1 - 1e-12).any(1)[:, None, None]
            return on * np.concatenate([s[..., None]] + [np.exp(-d / l)[..., None] for l in self.layers], -1)
        lo, hi = halved(lo, hi, seen)
        X, w = gauss(lo, hi, self.nr, self.h)
        s, d, _ = share(body, self.room, self.h, X)
        w = np.where(d > 0, w * (1 - s), 0)
        k = w > 1e-14 * self.h ** 3
        return X[k], w[k], far


@njit(cache=False, nogil=True)
def pattern(N, ep, ei):
    """rows of the upper half from sorted lists of numbers"""
    cp = np.zeros(N + 1, np.int64)
    for e in ei:
        cp[e + 1] += 1
    for i in range(N):
        cp[i + 1] += cp[i]
    fill, el, wh = cp[:-1].copy(), np.empty(len(ei), np.int32), np.empty(len(ei), np.int32)
    for e in range(len(ep) - 1):
        for a in range(ep[e], ep[e + 1]):
            i = ei[a]
            el[fill[i]] = e
            wh[fill[i]] = a - ep[e]
            fill[i] += 1
    mark, ip = np.full(N, -1, np.int64), np.zeros(N + 1, np.int64)
    idx = np.empty(1, np.int32)
    for r in range(2):
        mark[:] = -1
        t = 0
        if r == 1:
            idx = np.empty(ip[N], np.int32)
        for i in range(N):
            s = t
            for k in range(cp[i], cp[i + 1]):
                e = el[k]
                for a in range(ep[e] + wh[k], ep[e + 1]):
                    j = ei[a]
                    if mark[j] != i:
                        mark[j] = i
                        if r == 1:
                            idx[t] = j
                        t += 1
            if r == 0:
                ip[i + 1] = t
            else:
                idx[s:t] = np.sort(idx[s:t])
    return ip, idx


@njit(cache=False, nogil=True)
def scatter(ip, idx, vk, vm, I, K, M):
    n = len(I)
    for a in range(n):
        p, e = ip[I[a]], ip[I[a] + 1]
        for b in range(a, n):
            j = I[b]
            while idx[p] != j:
                p += 1
            vk[p] += K[a, b]
            vm[p] += M[a, b]


@njit(cache=False, nogil=True)
def cross(ip, idx, vk, vm, I, J, K, M):
    """block of the numbers I (rows of K) with J: each entry goes to the upper half; I and J sorted, no number in both"""
    for a in range(len(I)):
        i = I[a]
        p, e = ip[i], ip[i + 1]
        for b in range(len(J)):
            j = J[b]
            if j > i:
                while idx[p] != j:
                    p += 1
                vk[p] += K[a, b]
                vm[p] += M[a, b]
    for b in range(len(J)):
        j = J[b]
        p = ip[j]
        for a in range(len(I)):
            i = I[a]
            if i > j:
                while idx[p] != i:
                    p += 1
                vk[p] += K[a, b]
                vm[p] += M[a, b]


def lot(S, c, X, w, uo, own):
    """rows of one lot in the BODY's axes: (numbers, speed and strain rows) of the room's functions, film and rigid motions; the same of the body's own."""
    n, R = len(X), S.body.R
    (A, Z), film, H, ids = S.fieldlists(c, X)
    q = np.sqrt(w)
    B, C = lean.fast.rows((X - S.o) / S.h - np.array(c), S.h, *A, film, H[1], H[2], q, 6 if own else 0)
    ir = np.concatenate(ids[0])
    if own:
        ir = np.concatenate([ir, S.nf + np.arange(6)])
        U, G = S.rigid(X, H)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            C[:, i, -6:] = U[i] * q[:, None]
            B[:, i, -6:] = np.sqrt(2.) * G[i, i] * q[:, None]
            B[:, 3 + i, -6:] = (G[j, k] + G[k, j]) * q[:, None]
        B, C = np.matmul(lean.turn(R).T, B), np.matmul(R.T, C)
        uo = uo @ R
    D = V = io = None
    if len(Z[0]):
        D, V = lean.fast.rows(S.own(X)[1], S.h, *Z, False, H[1], H[2], q, 0)
        io = np.concatenate(ids[1])
    f = lambda M: None if M is None else M.reshape(-1, M.shape[2])
    return ir, f(B), f(C), io, f(D), f(V), (uo * q[:, None]).ravel()


def fit(Base):
    class March(Base):
        keep = True                                     # the body's functions with each other: kept while the same points with the same weights come back (rigid bodies)
        two, nride, nroom = True, None, None

        def assemble(self, new, old=None, xold=None):
            if not self.two or self.room.round or not hasattr(new.body, "mesh"):
                return super().assemble(new, old, xold)
            t = time.perf_counter
            t0 = t()
            clk = {}
            body, h = new.body, self.h
            self.narrow(body)
            C = getattr(self, "_cloud", None) or Cloud(self.room, h, [], [], 3)
            self._cloud = C
            if C.shells != self.shells:
                C.kept = {}
            C.shells, C.layers, C.n, C.nr = list(self.shells), np.array(new.layers), self.nride or self.n, self.nroom or self.n
            A, B = C.ride(body), C.rest(body, new)
            X, w = np.concatenate([A[0], B[0]]), np.concatenate([A[1], B[1]])
            nr, nn = len(A[0]), len(X)
            stills = self.stills = getattr(self, "stills", {})
            for c in B[2]:
                if c not in stills:
                    lo, hi = new.box(c)
                    x, v = quad.tensorpoints(lo, hi, self.room, self.shells, self.n, h)
                    stills[c] = lean.local(new, c, x, v)[:3] + [x, v]
            if old is not None and B[2]:
                X = np.concatenate([X] + [stills[c][3] for c in B[2]])
                w = np.concatenate([w] + [stills[c][4] for c in B[2]])
            clk["points"] = t() - t0
            t1 = t()
            uo = off = None
            if old is not None:                         # the old flow, all points in lots
                new.scal(X[:1]), old.scal(X[:1])
                J = np.array_split(np.arange(len(X)), max(1, len(X) // 8000))
                none = np.zeros(len(X), bool)
                q = list(self.pool.map(lambda p: self.ask(X[p], none[p], old, xold), J))
                uo, off = np.concatenate([a for a, _ in q]), np.concatenate([a for _, a in q])
            clk["old"] = t() - t1
            t1 = t()
            c = np.clip(np.floor((X[:nn] - new.o) / h).astype(int), 0, new.nc - 1)
            kb = new.own(X[:nn])[0]
            kb[body.dist(X[:nn])[0] >= new.far] = -1
            key = np.zeros(nn, np.int64)
            for v in (*c.T, *kb.T):
                key = key * 400 + v + 1
            o = np.argsort(key, kind="stable")
            G = np.split(o, np.nonzero(np.diff(key[o]))[0] + 1)
            nf = new.nf

            place = np.concatenate([C.Y, (B[0] - body.c) @ body.R])
            full = np.concatenate([C.full, np.zeros(nn - nr, bool)])
            by = {}
            for p in G:
                by.setdefault(tuple(int(v) for v in kb[p[0]]) if kb[p[0], 0] >= 0 else (-1, *[int(v) for v in c[p[0]]]), []).append(p)
            kept = self.__dict__.setdefault("kept", {})
            self._same = []
            NR, NO = new.names()
            def names(p):                               # which numbers meet: all fields that can live in the cell; what stays nought is struck out below
                q = tuple(int(v) for v in c[p[0]])
                L = [new.fieldids(f, q, None) for f in NR]
                if kb[p[0], 0] >= 0:
                    L += [new.start["p"] + new.ids(q, (3, 3, 3))] + [new.fieldids(f, None, kb[p[0]]) for f in NO] + [nf + np.arange(6)]
                return np.sort(np.concatenate(L)).astype(np.int32)
            L = [names(p) for p in G] + [np.sort(stills[q][0]).astype(np.int32) for q in B[2]]
            uniq = {v.tobytes(): v for v in L}
            L = list(uniq.values())
            ip, idx = pattern(new.n, np.cumsum([0] + [len(v) for v in L]), np.concatenate(L))
            clk["pattern"] = t() - t1
            t1 = t()
            vk, vm, rhs, lock = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(new.n), threading.Lock()

            def put(ids, K, M, r=None):
                with lock:
                    scatter(ip, idx, vk, vm, ids.astype(np.int64), np.ascontiguousarray(K), np.ascontiguousarray(M))
                    if r is not None:
                        rhs[ids] += r

            def putx(ia, io, K, M):
                with lock:
                    cross(ip, idx, vk, vm, ia.astype(np.int64), io.astype(np.int64), np.ascontiguousarray(K), np.ascontiguousarray(M))

            def add(z):
                k, L = z
                S = quick.copy.copy(new)
                own = len(k) == 3
                pp = np.concatenate(L)
                pp = np.sort(pp[full[pp]])               # the cloud's own order, whatever room cells they lie in now
                was = kept.get(k)
                same = own and self.keep and len(pp) and was is not None and len(was[0]) == len(pp) and np.array_equal(was[0], place[pp]) and np.array_equal(was[1], w[pp])
                pure = own and self.keep and len(pp)
                OO, ro, rows, size, io = [None, None], 0., [[], []], [0, 0], None

                def close(e):
                    if rows[e]:
                        D, V = (np.concatenate(q) for q in zip(*rows[e]))
                        a = [D.T @ D, V.T @ V]
                        OO[e] = a if OO[e] is None else [x + y for x, y in zip(OO[e], a)]
                    rows[e], size[e] = [], 0
                for p in L:
                    cc = tuple(int(v) for v in c[p[0]])
                    A = X1 = None
                    for j in range(0, len(p), 700):
                        q = p[j:j + 700]
                        ir, Br, Cr, i2, D, V, u = lot(S, cc, X[q], w[q], np.zeros((len(q), 3)) if uo is None else uo[q], own)
                        if A is not None and not np.array_equal(ir, was_ir):
                            put(was_ir, *A)
                            if X1 is not None:
                                putx(was_ir, io, *X1)
                            A = X1 = None
                        was_ir = ir
                        a = [Br.T @ Br, Cr.T @ Cr, Cr.T @ u]
                        A = a if A is None else [x + y for x, y in zip(A, a)]
                        if D is not None:
                            io = i2
                            a = [Br.T @ D, Cr.T @ V]
                            X1 = a if X1 is None else [x + y for x, y in zip(X1, a)]
                            ro = ro + V.T @ u
                            m = full[q]
                            for e, g in ((0, ~m), (1, m)):
                                if g.any() and not (e and same):
                                    rows[e].append((D[np.repeat(g, 6)], V[np.repeat(g, 3)]))
                                    size[e] += g.sum()
                                    if size[e] > 600:
                                        close(e)
                    put(was_ir, *A)
                    if X1 is not None:
                        putx(was_ir, io, *X1)
                close(0), close(1)
                if io is not None:
                    if same:
                        OO[1] = was[2]
                        self._same.append(1)
                    elif pure:
                        kept[k] = place[pp], w[pp], OO[1]
                    put(io, *[sum(x[i] for x in OO if x is not None) for i in (0, 1)], ro)
            list(self.pool.map(add, by.items()))
            clk["sums"] = t() - t1
            t1 = t()
            for q in B[2]:
                ids, K, M = stills[q][:3]
                ids = np.asarray(ids)
                s = np.argsort(ids)
                scatter(ip, idx, vk, vm, ids[s].astype(np.int64), np.ascontiguousarray(K[np.ix_(s, s)]), np.ascontiguousarray(M[np.ix_(s, s)]))
            a = nn
            if old is not None:
                for q in B[2]:
                    x = stills[q][3]
                    i, v = self.pushfar(new, q, x, stills[q][4], uo[a:a + len(x)])
                    rhs[i] += v
                    a += len(x)
            clk["far"] = t() - t1
            def tot(v):
                A = sp.csr_matrix((v, idx.copy(), ip.copy()), (new.n, new.n))
                A.eliminate_zeros()
                return A
            J = body.inertia()
            MB = np.zeros((6, 6))
            MB[:3, :3] = np.eye(3) * body.vol
            MB[3:, 3:] = np.trace(J) * np.eye(3) - J
            vol = w[:nn].sum() + sum(stills[q][4].sum() for q in B[2])
            self.info.update(points=nn, riding=nr, again=sum(self._same), volume=float(vol), volume_body=float(body.vol), stray=0. if off is None else float(w @ off[:, 0]))
            if off is not None:
                self.tally = (w @ off)[1:]
            quick.CLK.update({k: quick.CLK.get(k, 0) + v for k, v in clk.items()})
            return tot(vk), tot(vm), rhs, MB, np.zeros(6), 0. if uo is None else float(w @ (uo ** 2).sum(1))
    return March
