"""Integration points. Boxes: cells split into tetrahedra, cut exactly by the body (new and old place) and by thin-layer shells.
Ball: rays from its centre, cut at the lattice planes, the shells, the old ball and the room."""
import itertools

import numpy as np

import fast

INWARD = False      # rings of pieces cut across at the body's edges (used; without it dense fluid reads up to 1 % low)


RISE = 4            # more points on a stretch of one cell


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


SLIM = 4            # points at L = l in the thin rule
THIN = 0.0          # smallest length of the layers; 0: the old rule everywhere


def need(n, L, h, gap=None):
    """points on a stretch of length L: n and more by the length (functions change over a cell by the reach's own profile, a high power)."""
    k = n + int(np.ceil(RISE * L / h - .5))
    if not THIN or gap is None:
        return k
    # a stretch thin beside its own way from the faces: the flow turns there over l = gap + smallest layer (never over a cell);
    # Gauss' rule of k points errs like (L / 4 l)^(2 k): the least k that holds the 4 points at L = l
    x = L / (4 * min(gap + THIN, h))
    return min(k, max(2, int(np.ceil(SLIM * np.log(.25) / np.log(x) - 1e-9)))) if x < 1 else k


def away(u, v, faces):
    """least way between the stretch u..v and the places in faces."""
    return min((max(0.0, u - f, f - v) for f in faces), default=np.inf)


def tensorpoints(lo, hi, room, shells, n, h, faces=((), (), ()), solid=((), (), ())):
    """tensor Gauss in the boxes between the breaks; faces: more breaks in each direction (a level body)."""
    g, gw = [], []
    for i in range(3):
        b = breaks(lo[i], hi[i], room.lo[i], room.hi[i], shells, faces[i])
        x, w = [], []
        for u, v in zip(b[:-1], b[1:]):
            t, q = gauss01(need(n, v - u, h, away(u, v, [room.lo[i], room.hi[i], *solid[i]])))
            x.append(u + (v - u) * t)
            w.append((v - u) * q)
        g.append(np.concatenate(x))
        gw.append(np.concatenate(w))
    X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    return X, np.einsum("i,j,k->ijk", *gw).ravel()


def boxpoints(cells, tags, room, shells, new, old, ntet, h, oldshells=(), more=(), endless=True):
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
    T, G, I = fast.pieces(B, np.array((grown(new, 0.0) if endless else [p for s in [0.0] + list(shells) if INWARD for k in (-1, 1) if k > 0 or 0 < s < min(new.half) for p in grown(new, k * s)]) + list(more)).reshape(-1, 4), np.array(sh), np.array(mark), tol, 1500 * len(B) + 100000)
    v = vol(T)
    k = v > 1e-15 * h ** 3
    T, G, I, v = T[k], G[k], I[k], v[k]
    own = own[G]
    if ntet:
        n = np.full(len(T), ntet)
    else:                                               # points a side by the piece's length: 3, and one more a half cell
        d = np.max([np.sqrt(((T[:, i] - T[:, j]) ** 2).sum(1)) for i, j in itertools.combinations(range(4), 2)], 0)
        n = 3 + np.ceil(2 * d / h - 1e-6).astype(int)
    out = []
    for k in np.unique(n):
        L, wl = tetrule(int(k)) if k > 2 else tetrule(2)
        q = n == k
        out.append((np.einsum("qa,mai->mqi", L, T[q]).reshape(-1, 3), (v[q][:, None] * wl).ravel(), np.repeat(own[q], len(wl)), np.repeat(I[q], len(wl))))
    return tuple(np.concatenate([o[i] for o in out]) for i in range(4))


def ballpoints(room, shells, new, old, origin, h, nang, nrad, more=()):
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
    for q in more:
        with np.errstate(divide="ignore", invalid="ignore"):
            br.append(np.nan_to_num((q[3] - new.c @ q[:3]) / (e @ np.array(q[:3])), nan=0, posinf=0, neginf=0))
    br = np.sort(np.clip(np.stack(br, 1), 0, far[:, None]), 1)
    a, L = br[:, :-1], np.diff(br, axis=1)
    r, c = np.nonzero(L > 1e-10 * h)
    a, L = a[r, c], L[r, c]
    k = nrad + np.maximum(0, np.ceil(RISE * L / h - .5)).astype(int)      # as need(): more points on a long stretch
    out = []
    for n in np.unique(k):
        q = k == n
        t, w = gauss01(int(n))
        rr = a[q][:, None] + L[q][:, None] * t
        out.append(((new.c + rr[:, :, None] * e[r[q]][:, None, :]).reshape(-1, 3), (wa[r[q]][:, None] * L[q][:, None] * w * rr ** 2).ravel(), np.repeat(a[q] + L[q] / 2 < new.a, n)))
    return tuple(np.concatenate([o[i] for o in out]) for i in range(3))


def ballblock(lo, hi, room, shells, new, old, origin, h, n, size):
    """a ball in a box of cells lo..hi (inside a box room): rays from the ball's centre to patches (at most `size` wide, cut at the lattice) of the box's faces.
    Along a ray cut at the ball, its shells, the walls' shells, the lattice and the old ball. X, w, inside-new flag."""
    X, W, I = [], [], []
    grid = [np.unique(np.concatenate([[lo[i], hi[i]], [v for v in origin[i] + h * np.arange(int((hi[i] - origin[i]) / h) + 2) if lo[i] + 1e-9 < v < hi[i] - 1e-9]])) for i in range(3)]
    t, wt = gauss01(n)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        g = []
        for a in (j, k):
            b = grid[a]
            b = np.concatenate([np.linspace(u, v, int(np.ceil((v - u) / size - 1e-9)) + 1)[:-1] for u, v in zip(b[:-1], b[1:])] + [b[-1:]])
            g.append(((b[:-1, None] + np.diff(b)[:, None] * t).ravel(), (np.diff(b)[:, None] * wt).ravel()))
        for side in (lo[i], hi[i]):
            P = np.empty((len(g[0][0]) * len(g[1][0]), 3))
            P[:, i] = side
            P[:, j], P[:, k] = (q.ravel() for q in np.meshgrid(g[0][0], g[1][0], indexing="ij"))
            wa = np.outer(g[0][1], g[1][1]).ravel() * abs(side - new.c[i])
            e = P - new.c
            R = np.linalg.norm(e, axis=1)
            br = [np.zeros(len(e)), np.ones(len(e)), new.a / R] + [(new.a + s) / R for s in shells]
            with np.errstate(divide="ignore", invalid="ignore"):
                br += [(v - new.c[a]) / e[:, a] for a in range(3) for v in [*grid[a], *(room.lo[a] + s for s in shells), *(room.hi[a] - s for s in shells)]]
            if old is not None:
                q = new.c - old.c
                B, C, A = e @ q, q @ q - old.a ** 2, R * R
                s = np.sqrt(np.maximum(B * B - A * C, 0))
                br += [(-B - s) / A, (-B + s) / A]
            br = np.sort(np.clip(np.nan_to_num(np.stack(br, 1), nan=0, posinf=0, neginf=0), 0, 1), 1)
            a, L = br[:, :-1], np.diff(br, axis=1)
            r, c = np.nonzero(L * R[:, None] > 1e-10 * h)
            a, L = a[r, c], L[r, c]
            m = n + np.maximum(0, np.ceil(RISE * L * R[r] / h - .5)).astype(int)
            for z in np.unique(m):
                q = m == z
                s, ws = gauss01(int(z))
                ss = a[q][:, None] + L[q][:, None] * s
                X.append((new.c + ss[:, :, None] * e[r[q]][:, None, :]).reshape(-1, 3))
                W.append((wa[r[q]][:, None] * L[q][:, None] * ws * ss ** 2).ravel())
                I.append(np.repeat((a[q] + L[q] / 2) * R[r[q]] < new.a, z))
    return np.concatenate(X), np.concatenate(W), np.concatenate(I)


# ---------------------------------------------------------------- bodies upright along z (turned about z or level)
def _cut(P, n, b, tol):
    """convex polygon (m, 2) cut by the line n.x = b: the part above, the part below (None if empty)."""
    s = P @ n - b
    if s.max() <= tol:
        return None, P
    if s.min() >= -tol:
        return P, None
    out = ([], [])
    m = len(P)
    for i in range(m):
        a, c = s[i], s[(i + 1) % m]
        if a >= -tol:
            out[0].append(P[i])
        if a <= tol:
            out[1].append(P[i])
        if (a > tol and c < -tol) or (a < -tol and c > tol):
            q = P[i] + a / (a - c) * (P[(i + 1) % m] - P[i])
            out[0].append(q)
            out[1].append(q)
    return tuple(np.array(o) if len(o) > 2 else None for o in out)


def upright(solids):
    return all(getattr(s, "half", None) is not None and np.abs(s.R[2] - (0, 0, 1)).max() < 1e-14 and np.abs(s.R[:, 2] - (0, 0, 1)).max() < 1e-14 for s in solids)


def pieces2(lo, hi, room, shells, new, old, own, h):
    """convex polygons of one column of cells: cut at the carried lattice, then ring by ring round the body, then at the old body."""
    tol = 1e-10 * h
    b = [breaks(lo[i], hi[i], room.lo[i], room.hi[i], shells) for i in range(2)]
    P = [np.array([[u, p], [v, p], [v, q], [u, q]]) for u, v in zip(b[0][:-1], b[0][1:]) for p, q in zip(b[1][:-1], b[1][1:])]
    for q in own:
        if abs(q[2]) < .5:
            P = [x for p in P for x in _cut(p, np.array(q[:2]), q[3], tol) if x is not None]
    side = [np.zeros(len(P), bool)]

    def ring(P, s, e):
        inn, out = [], []
        for p in P:
            for n, v in s.planes():
                if abs(n[2]) < .5:
                    a, p = _cut(p, n[:2], v + e, tol)
                    if a is not None:
                        out.append(a)
                    if p is None:
                        break
            if p is not None:
                inn.append(p)
        return inn, out
    done = []
    for e in sorted(shells, reverse=True) + [0.0]:
        P, o = ring(P, new, e)
        if INWARD:                                      # the ring at distance e and more: cut across at the body's edges, to the same scale
            for n, v in new.planes()[:4]:
                for q in [0.0] + [k * g for g in shells if g >= e for k in ((-1, 1) if g < new.half[:2].min() else (1,))]:
                    o = [x for p in o for x in _cut(p, n[:2], v + q, tol) if x is not None]
        done += o
    done = [(p, False) for p in done]
    for e in sorted(shells) if INWARD else []:          # above and below the body: the same rings inwards from its edges
        P, o = ring(P, new, -e) if e < new.half[:2].min() else (P, [])
        done += [(p, True) for p in o]
    done += [(p, True) for p in P]
    if old is not None:
        r = []
        for p, f in done:
            i, o = ring([p], old, 0.0)
            r += [(q, f) for q in i + o]
        done = r
    return done


def gausspoly(P, n, h, lines=()):
    """points and weights on a convex polygon: four-sided parts by the bilinear map, a last three-sided one with a double corner."""
    X, W = [], []
    gap = min((max(0.0, d.min(), -d.max()) for d in (P @ q[:2] - q[2] for q in lines)), default=None)
    k = 1
    while k < len(P) - 1:
        Q = np.array([P[0], P[k], P[k + 1], P[min(k + 2, len(P) - 1)]])
        k += 2
        d = [np.linalg.norm(Q[1] - Q[0]), np.linalg.norm(Q[2] - Q[3]), np.linalg.norm(Q[3] - Q[0]), np.linalg.norm(Q[2] - Q[1])]
        s, ws = gauss01(need(n, max(d[:2]), h, gap))
        t, wt = gauss01(need(n, max(d[2:]), h, gap))
        s, t = s[:, None, None], t[None, :, None]
        x = (1 - s) * (1 - t) * Q[0] + s * (1 - t) * Q[1] + s * t * Q[2] + (1 - s) * t * Q[3]
        a = (1 - t) * (Q[1] - Q[0]) + t * (Q[2] - Q[3])
        b = (1 - s) * (Q[3] - Q[0]) + s * (Q[2] - Q[1])
        J = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        X.append(x.reshape(-1, 2))
        W.append((np.abs(J) * ws[:, None] * wt[None, :]).ravel())
    return np.concatenate(X), np.concatenate(W)


def columnpoints(cells, boxes, room, shells, new, old, n, h, own):
    """cells: list of (i, j, k). Yields cell, X, w, inside-new flag."""
    z = [s.c[2] + e * (s.half[2] + q) for s, S in ((new, [0.0] + list(shells)), (old, [0.0])) if s is not None for q in S for e in (-1, 1)]
    z += [new.c[2] + e * (new.half[2] - q) for q in shells if INWARD and q < new.half[2] for e in (-1, 1)]
    z += [q[3] / q[2] for q in own if abs(q[2]) > .5]
    side = [np.array([*q[:2], v]) for b in (new, old) if b is not None for q, v in b.planes() if abs(q[2]) < .5] if THIN else []
    if THIN:
        side += [np.array(q) for q in ((1., 0., room.lo[0]), (1., 0., room.hi[0]), (0., 1., room.lo[1]), (0., 1., room.hi[1]))]
    top = [room.lo[2], room.hi[2]] + [b.c[2] + e * b.half[2] for b in (new, old) if b is not None for e in (-1, 1)]
    cols = {}
    for c, b in zip(cells, boxes):
        cols.setdefault(c[:2], []).append((c, b))
    for key, L in cols.items():
        lo, hi = L[0][1]
        Q = pieces2(lo, hi, room, shells, new, old, own, h)
        G = [gausspoly(p, n, h, side) for p, _ in Q]
        X2, W2 = np.concatenate([g[0] for g in G]), np.concatenate([g[1] for g in G])
        I2 = np.repeat([f for _, f in Q], [len(g[1]) for g in G])
        k = W2 > 0
        X2, W2, I2 = X2[k], W2[k], I2[k]
        for c, (lo, hi) in L:
            b = breaks(lo[2], hi[2], room.lo[2], room.hi[2], shells, z)
            x, w = [], []
            for u, v in zip(b[:-1], b[1:]):
                t, q = gauss01(need(n, v - u, h, away(u, v, top)))
                x.append(u + (v - u) * t)
                w.append((v - u) * q)
            x, w = np.concatenate(x), np.concatenate(w)
            m = len(x)
            X = np.column_stack([np.repeat(X2, m, 0), np.tile(x, len(X2))])
            yield c, X, (W2[:, None] * w).ravel(), np.repeat(I2, m) & np.tile(np.abs(x - new.c[2]) < new.half[2], len(X2))
