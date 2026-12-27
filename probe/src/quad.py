"""Integration points. Boxes: cells split into tetrahedra, cut exactly by the body (new and old place) and by thin-layer shells.
Ball: rays from its centre, cut at the lattice planes, the shells, the old ball and the room."""
import itertools

import numpy as np

KUHN = np.array([[[0, 0, 0]] + [list(np.eye(3, dtype=int)[list(p[:k])].sum(0)) for k in (1, 2, 3)]
                 for p in itertools.permutations(range(3))], float)


def gauss01(n):
    t, w = np.polynomial.legendre.leggauss(n)
    return (t + 1) / 2, w / 2


def tetrule(n):
    """n = 2: the 14 point rule of degree 5; else the collapsed rule: barycentric (n^3, 4), weights summing to 1."""
    if n == 2:
        P, W = [], []
        for a, w in ((0.31088591926330060980, 0.11268792571801585080), (0.092735250310891226402, 0.073493043116361949544)):
            for i in range(4):
                q = np.full(4, a)
                q[i] = 1 - 3 * a
                P.append(q)
                W.append(w)
        for i, j in itertools.combinations(range(4), 2):
            q = np.full(4, 0.045503704125649649492)
            q[[i, j]] = 0.5 - 0.045503704125649649492
            P.append(q)
            W.append(0.042546020777081466438)
        return np.array(P), np.array(W)
    from scipy.special import roots_jacobi
    a, wa = roots_jacobi(n, 2, 0)
    b, wb = roots_jacobi(n, 1, 0)
    c, wc = roots_jacobi(n, 0, 0)
    a, b, c = (a + 1) / 2, (b + 1) / 2, (c + 1) / 2
    A, B, C = np.meshgrid(a, b, c, indexing="ij")
    L1, L2, L3 = A, (1 - A) * B, (1 - A) * (1 - B) * C
    w = np.einsum("i,j,k->ijk", wa / wa.sum(), wb / wb.sum(), wc / wc.sum())
    return np.stack([1 - L1 - L2 - L3, L1, L2, L3], -1).reshape(-1, 4), w.ravel()


def split(T, tag, n, b, tol):
    """tetrahedra (m, 4, 3) cut by n.x = b; returns (above, tags), (below, tags)."""
    s = T @ n - b
    pos, neg = s > tol, s < -tol
    np_, nn = pos.sum(1), neg.sum(1)
    up, dn = nn == 0, (np_ == 0) & (nn > 0)
    A, At, B, Bt = [T[up]], [tag[up]], [T[dn]], [tag[dn]]
    mix = np.nonzero(~up & ~dn)[0]
    if len(mix):
        S, Q, g = s[mix], T[mix], tag[mix]
        o = np.argsort(-S, 1, kind="stable")
        S, Q = np.take_along_axis(S, o, 1), np.take_along_axis(Q, o[:, :, None], 1)
        k = (S > 0).sum(1)

        def cut(i, j, m):
            f = S[m, i] / (S[m, i] - S[m, j])
            return Q[m, i] + f[:, None] * (Q[m, j] - Q[m, i])

        def prism(a, b_):
            return np.concatenate([np.stack([a[0], a[1], a[2], b_[0]], 1), np.stack([a[1], a[2], b_[0], b_[1]], 1),
                                   np.stack([a[2], b_[0], b_[1], b_[2]], 1)])
        for c in (1, 2, 3):
            m = np.nonzero(k == c)[0]
            if not len(m):
                continue
            q = [Q[m, i] for i in range(4)]
            if c == 1:
                p = [cut(0, j, m) for j in (1, 2, 3)]
                a, b1 = np.stack([q[0]] + p, 1), prism(p, q[1:])
            elif c == 3:
                p = [cut(i, 3, m) for i in (0, 1, 2)]
                a, b1 = prism(p, q[:3]), np.stack([q[3]] + p, 1)
            else:
                p02, p03, p12, p13 = cut(0, 2, m), cut(0, 3, m), cut(1, 2, m), cut(1, 3, m)
                a, b1 = prism([q[0], p02, p03], [q[1], p12, p13]), prism([q[2], p02, p12], [q[3], p03, p13])
            A.append(a)
            At.append(np.tile(g[m], len(a) // len(m)))
            B.append(b1)
            Bt.append(np.tile(g[m], len(b1) // len(m)))
    return (np.concatenate(A), np.concatenate(At)), (np.concatenate(B), np.concatenate(Bt))


def vol(T):
    return np.abs(np.linalg.det(T[:, 1:] - T[:, :1])) / 6


def carve(T, tag, box, grow, tol):
    """split by a box grown by `grow`: list of outside pieces, inside piece."""
    out = []
    for n, b in box.planes():
        (a, at), (T, tag) = split(T, tag, n, b + grow, tol)
        if len(a):
            out.append((a, at))
    return out, (T, tag)


def crossed(lo, hi, box):
    """does any (endless) face plane of the box pass through the cell? the distance has a bend there."""
    m, e = (lo + hi) / 2, (hi - lo) / 2
    return any(abs(n @ m - b) < np.abs(n) @ e for n, b in box.planes())


def breaks(lo, hi, wall_lo, wall_hi, shells, extra=()):
    b = [lo, hi]
    for v in [w for s in shells for w in (wall_lo + s, wall_hi - s)] + list(extra):
        if lo + 1e-9 < v < hi - 1e-9:
            b.append(v)
    b = np.unique(b)
    return b[np.r_[True, np.diff(b) > 1e-11]]


def tensorpoints(lo, hi, room, shells, n, faces=((), (), ())):
    """tensor Gauss in the boxes between the breaks; faces: more breaks in each direction (a level body)."""
    g, gw = [], []
    for i in range(3):
        b = breaks(lo[i], hi[i], room.lo[i], room.hi[i], shells, faces[i])
        x, w = [], []
        for u, v in zip(b[:-1], b[1:]):
            t, q = gauss01(n if v - u > 0.3 * (hi[i] - lo[i]) else max(4, n - 2))
            x.append(u + (v - u) * t)
            w.append((v - u) * q)
        g.append(np.concatenate(x))
        gw.append(np.concatenate(w))
    X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    return X, np.einsum("i,j,k->ijk", *gw).ravel()


def boxpoints(cells, tags, room, shells, new, old, ntet, h):
    """cells: list of (lo, hi) that the bodies (or their shells) touch. Returns X, w, tag, inside-new flag."""
    tol = 1e-10 * h
    T, G = [], []
    for (lo, hi), g in zip(cells, tags):
        b = [breaks(lo[i], hi[i], room.lo[i], room.hi[i], shells) for i in range(3)]
        for i, j, k in itertools.product(*[range(len(q) - 1) for q in b]):
            a = np.array([b[0][i], b[1][j], b[2][k]])
            e = np.array([b[0][i + 1], b[1][j + 1], b[2][k + 1]])
            T.append(a + KUHN * (e - a))
            G.append(np.full(6, g))
    T, G = np.concatenate(T), np.concatenate(G)
    for n, b in new.planes():                       # endless face planes: the distance bends there
        (T, G), (U, Gu) = split(T, G, n, b, tol)
        T, G = np.concatenate([T, U]), np.concatenate([G, Gu])
    fluid = []
    rest = (T, G)
    for s in sorted(shells, reverse=True):
        o, rest = carve(*rest, new, s, tol)
        fluid += o
    o, rest = carve(*rest, new, 0.0, tol)
    fluid += o
    parts = [(np.concatenate([q[0] for q in fluid]), np.concatenate([q[1] for q in fluid]), False), (*rest, True)]
    L, wl = tetrule(ntet)
    XX, WW, GG, IN = [], [], [], []
    for T, G, inn in parts:
        if old is not None:
            for s in sorted(shells, reverse=True) + [0.0]:
                o, r = carve(T, G, old, s, tol)
                o.append(r)
                T, G = np.concatenate([q[0] for q in o]), np.concatenate([q[1] for q in o])
        v = vol(T)
        k = v > 1e-15 * h ** 3
        T, G, v = T[k], G[k], v[k]
        XX.append(np.einsum("qa,mai->mqi", L, T).reshape(-1, 3))
        WW.append((v[:, None] * wl).ravel())
        GG.append(np.repeat(G, len(wl)))
        IN.append(np.full(len(WW[-1]), inn))
    return tuple(np.concatenate(q) for q in (XX, WW, GG, IN))


def ballpoints(room, shells, new, old, origin, h, nang, nrad):
    """rays from the new ball's centre to the round room."""
    ct, wt = np.polynomial.legendre.leggauss(nang)
    ph = (np.arange(2 * nang) + 0.37) * np.pi / nang
    st = np.sqrt(1 - ct ** 2)
    e = np.stack([(st[:, None] * np.cos(ph)).ravel(), (st[:, None] * np.sin(ph)).ravel(), np.repeat(ct, 2 * nang)], 1)
    wa = np.repeat(wt, 2 * nang) * np.pi / nang

    def hits(c, a):
        q = new.c - c
        B, C = e @ q, q @ q - a * a
        s = B * B - C
        s = np.sqrt(np.maximum(s, 0))
        return -B - s, -B + s
    R = room.ball.a
    far = hits(room.ball.c, R)[1]
    br = [np.zeros(len(e)), far, np.full(len(e), new.a)]
    br += [np.minimum(new.a + s, far) for s in shells]
    br += [np.maximum(hits(room.ball.c, R - s)[1], 0) for s in shells]
    if old is not None:
        br += list(hits(old.c, old.a))
    for i in range(3):
        for k in range(int(np.ceil((room.hi[i] - origin[i]) / h)) + 1):
            with np.errstate(divide="ignore"):
                br.append(np.nan_to_num((origin[i] + k * h - new.c[i]) / e[:, i], nan=0, posinf=0, neginf=0))
    br = np.sort(np.clip(np.stack(br, 1), 0, far[:, None]), 1)
    t, w = gauss01(nrad)
    a, L = br[:, :-1], np.diff(br, axis=1)
    r, c = np.nonzero(L > 1e-10 * h)
    rr = a[r, c][:, None] + L[r, c][:, None] * t
    X = new.c + rr[:, :, None] * e[r][:, None, :]
    W = wa[r][:, None] * L[r, c][:, None] * w * rr ** 2
    inn = np.repeat(a[r, c] + L[r, c] / 2 < new.a, nrad)
    return X.reshape(-1, 3), W.ravel(), inn
