"""corners.py: the points where three faces of different parts (or of one box) meet, and the extremes along the axes of the curves where two meet: in closed form.
Faces: planes n.x = d of boxes; quadrics (x - c)'A(x - c) = 1 of balls, ellipsoids and capsules. Two balls meet in a plane circle. Not covered: curves of two round faces that are not balls."""
import numpy as np


def faces(parts):
    P, Q = [], []                                                   # (part, n, d), (part, A, c, ball)
    for i, p in enumerate(parts):
        k = type(p).__name__
        if k == 'Box':
            for j in range(3):
                for s in (-1, 1):
                    n = s * p.R[:, j]
                    P.append((i, n, float(n @ p.c + p.hs[j])))
        elif k == 'Capsule':
            Q += [(i, q.A, q.c, q.r[0]) for q in p.caps] + [(i, p.A, p.p0, 0)]
        else:
            Q.append((i, p.A, p.c, p.r[0] if p.ball else 0))
    return P, Q


def corners(parts, side):
    """points (n, 3), each on all the faces that make it and not hidden inside another part; parts[-1] is the vessel"""
    P, Q = faces(parts)
    X = []
    tol = 1e-9 * side

    def on(x, ids):
        """keeps points on every part of ids and not covered; ids (n, m)"""
        x = np.asarray(x, float).reshape(-1, 3)
        if not len(x):
            return
        ok = np.isfinite(x).all(1)
        x, ids = x[ok], np.asarray(ids).reshape(len(ok), -1)[ok]
        if len(x):
            D = np.stack([p.dist(x)[0] for p in parts], 1)
            D[:, -1] *= -1
            ok = (abs(np.take_along_axis(D, ids, 1)) < tol).all(1) & (D > -tol).all(1)
            X.append(x[ok])
    lines = []                                                      # (point, direction, part, part)
    for a in range(len(P)):
        for b in range(a):
            i, n, d = P[a]
            j, m, e = P[b]
            t = np.cross(n, m)
            s = np.linalg.norm(t)
            if s > 1e-13:
                lines.append(((d * np.cross(m, t) + e * np.cross(t, n)) / s**2, t / s, i, j))
    curves = []                                                     # centre, u, v, part, part: centre + u cos + v sin
    planes = [(i, i, n, d, q) for i, n, d in P for q in Q if q[0] != i]
    for a in range(len(Q)):
        for b in range(a):
            if Q[a][3] and Q[b][3] and Q[a][0] != Q[b][0]:
                v = Q[b][2] - Q[a][2]
                s = np.linalg.norm(v)
                if s > 0:
                    planes.append((Q[a][0], Q[b][0], v / s, float(v @ Q[a][2] / s + (s * s + Q[a][3]**2 - Q[b][3]**2) / (2 * s)), Q[a]))
    for i, i2, n, d, (j, A, c, _) in planes:
        E = np.linalg.svd(n[None])[2][1:].T
        o = c + (d - n @ c) * n
        M, g, h = E.T @ A @ E, E.T @ A @ (o - c), (o - c) @ A @ (o - c) - 1
        w, V = np.linalg.eigh(M)
        if w[0] > 1e-12 * w[1]:
            y = -np.linalg.solve(M, g)
            r = g @ -y - h
            if r > 0:
                U = E @ V * np.sqrt(r / w)
                curves.append((o + E @ y, U[:, 0], U[:, 1], i, i2, j))
        elif w[1] > 0:                                              # a cylinder cut along itself: two lines
            f, z = E @ V[:, 1], E @ V[:, 0]
            b_ = V[:, 1] @ g / w[1]
            r = b_ * b_ - h / w[1]
            if r > 0:
                lines += [(o + (-b_ + s * np.sqrt(r)) * f, z, i, j) for s in (-1, 1)]
    if lines:
        p, t, ij = np.array([l[0] for l in lines]), np.array([l[1] for l in lines]), np.array([l[2:] for l in lines])
        for k, n, d in P:
            with np.errstate(divide='ignore', invalid='ignore'):
                s = (d - p @ n) / (t @ n)
                s = np.where(abs(t @ n) > 1e-13, s, np.nan)
            on(p + s[:, None] * t, np.column_stack([ij, np.full(len(p), k)]))
        for k, A, c, _ in Q:
            a, b, h = np.einsum('ni,ij,nj->n', t, A, t), np.einsum('ni,ij,nj->n', t, A, p - c), np.einsum('ni,ij,nj->n', p - c, A, p - c) - 1
            with np.errstate(divide='ignore', invalid='ignore'):
                r = np.sqrt(np.where(b * b - a * h > 0, b * b - a * h, np.nan))
                for s in (-1, 1):
                    on(p + ((-b + s * r) / a)[:, None] * t, np.column_stack([ij, np.full(len(p), k)]))
    for o, u, v, *ids in curves:
        th = []
        at = lambda z: o + np.outer(np.cos(z), u) + np.outer(np.sin(z), v)
        z = np.arctan2(v, u)
        on(at(np.concatenate([z, z + np.pi])), np.tile(ids, (6, 1)))
        for k, n, d in P:
            a, b, e = n @ u, n @ v, d - n @ o
            r = np.hypot(a, b)
            if r > abs(e):
                z = np.arctan2(b, a) + np.array([-1, 1]) * np.arccos(e / r)
                on(at(z), np.tile(ids + [k], (2, 1)))
        for k, A, c, _ in Q:
            if k in ids and k != ids[0]:
                continue
            w = o - c                                               # c0 + a1 cos + b1 sin + a2 cos 2 + b2 sin 2 = 0
            uu, vv, uv = u @ A @ u, v @ A @ v, u @ A @ v
            c0, a1, b1, a2, b2 = w @ A @ w - 1 + .5 * (uu + vv), 2 * w @ A @ u, 2 * w @ A @ v, .5 * (uu - vv), uv
            q = np.array([.5 * (a2 - 1j * b2), .5 * (a1 - 1j * b1), c0, .5 * (a1 + 1j * b1), .5 * (a2 + 1j * b2)])
            m = abs(q).max()
            if m == 0:
                continue
            z = np.roots(np.where(abs(q) > 1e-15 * m, q, 0))
            z = np.angle(z[abs(abs(z) - 1) < 1e-5])
            f = lambda z: c0 + a1 * np.cos(z) + b1 * np.sin(z) + a2 * np.cos(2 * z) + b2 * np.sin(2 * z)
            g = lambda z: -a1 * np.sin(z) + b1 * np.cos(z) - 2 * a2 * np.sin(2 * z) + 2 * b2 * np.cos(2 * z)
            for _ in range(3):
                with np.errstate(divide='ignore', invalid='ignore'):
                    s = f(z) / g(z)
                z = z - np.where(abs(s) < 1e-4, s, 0)
            on(at(z), np.tile(ids + [k], (len(z), 1)))
    return np.concatenate(X) if X else np.zeros((0, 3))
