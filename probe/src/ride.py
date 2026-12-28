"""Points that ride with the body. Block: carried cells round the body, product Gauss points in the body's axes, cut at its faces, layers and
the carried lattice; not at the room's lattice. Rest of the room: its own cells, cut at the block. One set of points for all blocks of the matrix,
so it stays positive; the body's functions with each other are the same at every pose while the walls are out of reach, and are made once."""
import time

import numpy as np
import scipy.sparse as sp

import apply
import build                                                    # noqa: the rule of 35 points
import fast
import lean
import quad
import quick

R2 = np.sqrt(2.0)


def riding(S, m, half, n=None):
    """list of (carried cell, places in the body's axes, weights, inside) of the block |y_i| < half cells; the same at every pose."""
    b, h = S.body, S.h
    big = lean.Room([-1e6] * 3, [1e6] * 3)
    faces = [[e * (b.half[i] + q) for q in [0.0] + m.shells for e in (-1, 1)] for i in range(3)]
    out = []
    for k in np.ndindex(*(2 * np.array(half))):
        lo = (np.array(k) - half) * h
        Y, w = quad.tensorpoints(lo, lo + h, big, m.shells, n or m.n, h, faces)
        i = np.all(np.abs(Y) <= b.half, 1)
        if (~i).any():
            out.append((np.array(k) - half + S.half, Y[~i], w[~i]))
    return out


def blockrows(S, c, kb, X, w):
    """rows (points x 6, .) and (points x 3, .) with root weights, in the BODY's axes: room fields + film + rigid; body fields. And their numbers."""
    F, H = S.factors(X)
    n, R = len(X), S.body.R
    q = np.sqrt(w)
    NR, NO = apply.names(S)
    st = lambda L: (np.array([F[f][0] for f in L]).reshape(-1, n), np.array([F[f][1] for f in L]).reshape(-1, n, 3), np.array([F[f][2] for f in L]).reshape(-1, n, 3, 3))
    A = [f for f in NR if f in F and F[f][0].any()]
    film = bool(H[0].any())
    B, C = fast.rows((X - S.o) / S.h - np.array(c), S.h, *st(A), film, H[1], H[2], q, 6 if film else 0)
    ids = [S.start[f] + k * S.m + S.ids(c, S.deg[k]) for f in A for k in range(3)]
    if film:
        ids += [S.start["p"] + S.ids(c, (3, 3, 3)), S.nf + np.arange(6)]
        U, G = S.rigid(X, H)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            C[:, i, -6:] = U[i] * q[:, None]
            B[:, i, -6:] = R2 * G[i, i] * q[:, None]
            B[:, 3 + i, -6:] = (G[j, k] + G[k, j]) * q[:, None]
    Q6 = lean.turn(R)
    B, C = np.matmul(Q6.T, B), np.matmul(R.T, C)
    O = [f for f in NO if f in F and F[f][0].any()]
    if not O:
        return B, C, np.concatenate(ids), None, None, None
    E = [(F[f][0], F[f][1] @ R, np.matmul(R.T, np.matmul(F[f][2], R))) for f in O]
    mo = int(np.prod(S.gb))
    D, V = fast.rows(S.own(X)[1], S.h, *[np.array([e[i] for e in E]) for i in range(3)], False, H[1], H[2], q, 0)
    return B, C, np.concatenate(ids), D, V, np.concatenate([S.start[f] + k * mo + S.ids(kb, S.deg[k], True) for f in O for k in range(3)])


class Sum:
    def __init__(self, n):
        self.n, self.L, self.size, self.T = n, [], 0, None

    def add(self, r, c, *Z):
        i, j = np.meshgrid(r, c, indexing="ij")
        a = i <= j if r is c else np.ones(i.shape, bool)
        i, j = i[a], j[a]
        self.L.append((np.minimum(i, j).astype(np.int32), np.maximum(i, j).astype(np.int32), *[z[a] for z in Z]))
        self.size += len(i)
        if self.size > 8e6:
            self.flush()

    def flush(self):
        if self.L:
            q = [np.concatenate(x) for x in zip(*self.L)]
            T = [sp.csr_matrix((v, (q[0], q[1])), (self.n, self.n)) for v in q[2:]]
            self.T = T if self.T is None else [a + b for a, b in zip(self.T, T)]
        self.L, self.size = [], 0

    def done(self):
        self.flush()
        return self.T


def gram(A, B=None):
    A = A.reshape(-1, A.shape[2])
    return A.T @ (A if B is None else B.reshape(-1, B.shape[2]))


def assemble(m, S, half, keep, chunk=1500, few=None):
    """K, M, upper form. keep: dictionary that lives from pose to pose. Clocks in keep['t']."""
    clk = {}
    t = time.time()
    b, h, room = S.body, S.h, m.room
    new = "points" not in keep
    if new:
        keep["points"] = riding(S, m, half, few)
        keep["own"] = Sum(S.n)
    W = Sum(S.n)
    clk["points"] = time.time() - t
    t = time.time()
    np_ = 0
    for kb, Y, w in keep["points"]:
        X = b.c + Y @ b.R.T
        np_ += len(X)
        cs = np.floor((X - S.o) / h).astype(int)
        key = (cs[:, 0] * 1000 + cs[:, 1]) * 1000 + cs[:, 2]
        o = np.argsort(key, kind="stable")
        D_, V_, idO = [], [], None
        rows = []
        for g in np.split(o, np.nonzero(np.diff(key[o]))[0] + 1):
            c = tuple(cs[g[0]])
            for a in range(0, len(g), chunk):
                q = g[a:a + chunk]
                B, C, ids, D, V, io = blockrows(S, c, kb, X[q], w[q])
                if D is None:
                    W.add(ids, ids, gram(B), gram(C))
                    continue
                rows.append((ids, B, C, D, V, io))
        for ids, B, C, D, V, io in rows:
            W.add(ids, ids, gram(B), gram(C))
            W.add(ids, io, gram(B, D), gram(C, V))
            if new:
                keep["own"].add(io, io, gram(D), gram(V))
    clk["block"] = time.time() - t
    t = time.time()
    if new:
        keep["OO"] = keep.pop("own").done()
    box = lean.Box(b.c, np.array(half) * h, b.R)
    still = keep.setdefault("still", apply.Still(S))
    cells, near, tags = [], [], []
    for c in S.cells():
        lo, hi = S.box(c)
        # does the cell touch the block? its corners in the body's axes: a safe test by the axes of the block and of the room
        P = (np.stack(np.meshgrid(*zip(lo, hi), indexing="ij"), -1).reshape(-1, 3) - b.c) @ b.R
        apart = (P.min(0) >= box.half).any() or (P.max(0) <= -box.half).any() or (lo >= b.c + box.reach()).any() or (hi <= b.c - box.reach()).any()
        if apart:
            if still.key(c) not in still.kinds:
                still.add(c, *quad.tensorpoints(lo, hi, room, m.shells, m.n, h))
            cells.append(c)
        else:
            near.append((lo, hi))
            tags.append(c)
    S0 = lean.Space(room, b, **m.arg)
    X, w, g, inn = quad.boxpoints(near, range(len(near)), room, [], box, None, m.ntet, h)
    X, w, g = X[~inn], w[~inn], g[~inn]
    clk["cut"] = time.time() - t
    t = time.time()
    worst = 9e9
    for q in np.split(np.arange(len(g))[np.argsort(g, kind="stable")], np.nonzero(np.diff(np.sort(g)))[0] + 1):
        c = tags[g[q[0]]]
        worst = min(worst, b.smooth(X[q[:: max(1, len(q) // 200)]])[:, 0].min())
        n = len(q)
        B, C = fast.rows((X[q] - S.o) / h - np.array(c), h, np.ones((1, n)), np.zeros((1, n, 3)), np.zeros((1, n, 3, 3)), False, None or np.zeros((n, 3)), np.zeros((n, 3, 3)), np.sqrt(w[q]), 0)
        ids = np.concatenate([S.start["a"] + k * S.m + S.ids(c, S.deg[k]) for k in range(3)])
        W.add(ids, ids, gram(B), gram(C))
    np2 = len(g)
    for c in cells:
        K, M, v = still.kinds[still.key(c)]
        ids = still.ids(S, c, len(K))
        W.add(ids, ids, K, M)
    K, M = W.done()
    clk["rest"] = time.time() - t
    t = time.time()
    K, M = K + keep["OO"][0], M + keep["OO"][1]
    clk["join"] = time.time() - t
    clk.update(ride=np_, cutpoints=np2, kinds=len(still.kinds), least_way=float(worst), volume=float(sum(w.sum() for _, _, w in keep["points"]) + w.sum() + sum(still.kinds[still.key(c)][2] for c in cells)))
    keep["t"] = clk
    del S0
    return K, M
