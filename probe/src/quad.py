"""Integration points. Boxes: cells split into tetrahedra, cut exactly by the body (new and old place) and by thin-layer shells.
Ball: rays from its centre, cut at the lattice planes, the shells, the old ball and the room."""
import itertools

import numpy as np

import fast

AIM = True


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


def vol(T):
    return np.abs(np.linalg.det(T[:, 1:] - T[:, :1])) / 6


def crossed(lo, hi, box):
    """does any (endless) face plane of the box pass through the cell? the distance has a bend there."""
    m, e = (lo + hi) / 2, (hi - lo) / 2
    return any(abs(n @ m - b) < np.abs(n) @ e for n, b in box.planes())


def crosses(lo, hi, planes):
    m, e = (lo + hi) / 2, (hi - lo) / 2
    return any(abs(np.dot(q[:3], m) - q[3]) < np.abs(q[:3]) @ e for q in planes)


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


def aim(T, box, tol):
    """corner order of the tetrahedra: the collapsed rule turns about the line through corners 1 and 2 and about corner 1. Where a
    piece touches an edge of the body, that line is put on the edge and corner 1 on the body's corner: the wall functions depend
    there on the direction from the edge, which the rule then follows."""
    def rank(X):
        q = np.abs((X - box.c) @ box.R) - box.half
        return np.where((q < tol).all(-1), (np.abs(q) < tol).sum(-1), 0)
    k = rank(T)
    a = np.argmax(k, 1)
    n = np.arange(len(T))
    mid = rank((T + T[n, a][:, None]) / 2)
    mid[n, a] = -1
    b = np.argmax(mid, 1)
    b = np.where(mid[n, b] >= 2, b, np.where(a == 0, 1, 0))
    rest = np.ones((len(T), 4), bool)
    rest[n, a] = rest[n, b] = False
    c = np.nonzero(rest)[1].reshape(-1, 2)
    o = np.where((k[n, a] >= 2)[:, None], np.stack([c[:, 0], a, b, c[:, 1]], 1), np.arange(4))
    return T[n[:, None], o]


def boxpoints(cells, tags, room, shells, new, old, ntet, h, oldshells=(), more=()):
    """cells: list of (lo, hi) that the bodies (or their shells) touch. Returns X, w, tag, inside-new flag."""
    tol = 1e-10 * h
    B, own = [], []
    for (lo, hi), g in zip(cells, tags):
        b = [breaks(lo[i], hi[i], room.lo[i], room.hi[i], shells) for i in range(3)]
        for i, j, k in itertools.product(*[range(len(q) - 1) for q in b]):
            B.append([[b[0][i], b[1][j], b[2][k]], [b[0][i + 1], b[1][j + 1], b[2][k + 1]]])
            own.append(g)
    B, own = np.array(B), np.array(own)

    def grown(s, e):
        return [[*n, v + e] for n, v in s.planes()]
    sh = [grown(new, s) for s in sorted(shells, reverse=True)] + [grown(new, 0.0)]
    mark = [0] * len(shells) + [1]
    if old is not None:
        sh += [grown(old, s) for s in sorted(oldshells, reverse=True)] + [grown(old, 0.0)]
        mark += [0] * (len(oldshells) + 1)
    T, G, I = fast.pieces(B, np.array(grown(new, 0.0) + list(more)), np.array(sh), np.array(mark), tol, 1500 * len(B) + 100000)
    v = vol(T)
    k = v > 1e-15 * h ** 3
    T, G, I, v = T[k], G[k], I[k], v[k]
    if AIM:
        T = aim(T, new, 10 * tol)
    L, wl = tetrule(ntet)
    return (np.einsum("qa,mai->mqi", L, T).reshape(-1, 3), (v[:, None] * wl).ravel(), np.repeat(own[G], len(wl)), np.repeat(I, len(wl)))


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
