"""Closed convex parts: ellipsoid, capsule, box. One interface: where a lattice line enters and leaves the part (line), the places
where the section by a lattice plane or the part itself has its extremes or an edge (the events of a cut), distance, normal."""
import math
import numpy as np

NONE = np.zeros((0, 3))


def quad_free(A, c, e, F, y):
    """(x-c)'A(x-c) <= 1 with the axes F held at y (len(F), n), the rest free: ends along axis e, and the free axes' places.
    returns lo, hi (nan if empty), P_lo, P_hi (n,3)."""
    n = y.shape[1]
    u = [i for i in range(3) if i != e and i not in F]
    K = [e] + list(F)
    M = A[np.ix_(K, K)]
    if u:
        Au = A[np.ix_(u, u)]
        s = np.max(np.abs(A))
        ui = np.linalg.pinv(Au / s, rcond=1e-13) / s
        X = ui @ A[np.ix_(u, K)]
        M = M - A[np.ix_(K, u)] @ X
    r = y - c[list(F)][:, None] if len(F) else np.zeros((0, n))
    al = M[0, 0]
    nan = np.full(n, np.nan)
    if al <= 1e-14 * np.max(np.abs(A)):                       # unbounded along e
        if u:
            return nan, nan, None, None
        ins = np.einsum('in,ij,jn->n', r, M[1:, 1:], r) < 1
        return np.where(ins, -np.inf, np.nan), np.where(ins, np.inf, np.nan), None, None
    be = M[0, 1:] @ r if len(F) else np.zeros(n)
    ga = 1 - (np.einsum('in,ij,jn->n', r, M[1:, 1:], r) if len(F) else 0)
    disc = (be / al)**2 + ga / al
    s = np.sqrt(np.where(disc > 0, disc, np.nan))
    out = []
    for sg in (-1, 1):
        t = -be / al + sg * s
        out.append(c[e] + t)
        if u:
            P = np.empty((n, 3))
            P[:, e] = c[e] + t
            for i, f in enumerate(F):
                P[:, f] = y[i]
            P[:, u] = (c[u][:, None] - X @ np.vstack([t[None], r])).T
        else:
            P = None
        out.append(P)
    return out[0], out[2], out[1], out[3]


def quad_sil(A, c, k, vk):
    """points of the surface in the plane x_k = vk whose normal has no k-part."""
    a, b = (k + 1) % 3, (k + 2) % 3
    y = vk - c[k]
    g = np.array([A[k, a], A[k, b]])
    if np.linalg.norm(g) <= 1e-13 * np.max(np.abs(A)):
        return NONE
    base = -A[k, k] * y * g / (g @ g)
    t = np.array([-g[1], g[0]]) / np.linalg.norm(g)
    p, q = np.empty(3), np.empty(3)
    p[k], p[a], p[b] = y, base[0], base[1]
    q[k], q[a], q[b] = 0, t[0], t[1]
    al, be, ga = q @ A @ q, q @ A @ p, p @ A @ p - 1
    disc = be * be - al * ga
    if al <= 0 or disc <= 0:
        return NONE
    s = math.sqrt(disc)
    return np.array([c + p + q * (-be - s) / al, c + p + q * (-be + s) / al])


class Ellipsoid:
    smooth = True

    def __init__(self, c, radii, R=None):
        self.c, self.r = np.array(c, float), np.array(radii, float) * np.ones(3)
        self.R = np.eye(3) if R is None else np.array(R, float)
        self.ball = bool((self.r == self.r[0]).all())
        self.A = np.eye(3) / self.r[0]**2 if self.ball else self.R @ np.diag(1 / self.r**2) @ self.R.T
        e = np.sqrt(np.diag(self.R @ np.diag(self.r**2) @ self.R.T))
        self.lo, self.hi = self.c - e, self.c + e
        self.volume = 4 / 3 * math.pi * float(np.prod(self.r))
        self.curv = float(self.r.min()**2 / self.r.max())

    def line(self, k, xa, xb):
        a, b = (k + 1) % 3, (k + 2) % 3
        return quad_free(self.A, self.c, k, (a, b), np.stack([xa, xb]))[:2]

    def plane_ext(self, e, f, v):
        l, h, P, Q = quad_free(self.A, self.c, e, (f,), v[None])
        return [P, Q]

    def space_ext(self, e):
        l, h, P, Q = quad_free(self.A, self.c, e, (), np.zeros((0, 1)))
        return np.concatenate([P, Q])

    def plane_seam(self, f, v):
        return np.zeros((0, len(v), 3))

    def space_seam(self, k):
        return NONE

    def sil(self, k, vk):
        return NONE if self.ball else quad_sil(self.A, self.c, k, vk)

    def dist(self, X):
        """first-order distance (exact for a ball) and its gradient; exact to first order at the wall."""
        v = X - self.c
        if self.ball:
            r = np.sqrt((v**2).sum(1))
            return r - self.r[0], v / np.maximum(r, 1e-300)[:, None]
        p = v @ self.R
        u, w = p / self.r, p / self.r**2
        k0, k1 = np.sqrt((u**2).sum(1)), np.sqrt((w**2).sum(1))
        k0, k1 = np.maximum(k0, 1e-300), np.maximum(k1, 1e-300)
        s = k0 * (k0 - 1) / k1
        g = ((2 * k0 - 1) / k0 / k1)[:, None] * w - (s / k1**2)[:, None] * (w / self.r**2)
        return s, g @ self.R.T

    def normal(self, X):
        n = (X - self.c) @ self.A
        return n / np.linalg.norm(n, axis=1)[:, None]

    def farthest(self, C):
        """greatest distance from C to the part, and the point."""
        g = np.random.default_rng(0).standard_normal((64, 3))
        best = (-1, None)
        for n in g / np.linalg.norm(g, axis=1)[:, None]:
            for _ in range(2000):
                x = self.support(n)
                m = (x - C) / np.linalg.norm(x - C)
                done = np.abs(m - n).max() < 1e-16
                n = m
                if done:
                    break
            best = max(best, (float(np.linalg.norm(x - C)), tuple(x)))
        return best[0], np.array(best[1])

    def support(self, n):
        q = self.r * (self.R.T @ n)
        return self.c + self.R @ (self.r * q / np.linalg.norm(q))

    def moved(self, x):
        return Ellipsoid(self.c + x, self.r, self.R)

    def record(self):
        return dict(kind='ellipsoid', size=self.r.tolist(), centre=self.c.tolist(), rotation=self.R.tolist())


class Capsule:
    """all points within r of the segment p0 p1."""

    def __init__(self, p0, p1, r):
        self.p0, self.p1, self.rad = np.array(p0, float), np.array(p1, float), float(r)
        self.c = 0.5 * (self.p0 + self.p1)
        self.len = float(np.linalg.norm(self.p1 - self.p0))
        self.t = (self.p1 - self.p0) / self.len
        self.A = (np.eye(3) - np.outer(self.t, self.t)) / self.rad**2
        self.caps = [Ellipsoid(p, r) for p in (self.p0, self.p1)]
        self.lo, self.hi = np.minimum(self.p0, self.p1) - r, np.maximum(self.p0, self.p1) + r
        self.volume = math.pi * r * r * (self.len + 4 / 3 * r)
        self.curv = float(r)

    def ax(self, P):
        return (P - self.p0) @ self.t

    def line(self, k, xa, xb):
        a, b = (k + 1) % 3, (k + 2) % 3
        l, h = quad_free(self.A, self.p0, k, (a, b), np.stack([xa, xb]))[:2]
        rest = (xa - self.p0[a]) * self.t[a] + (xb - self.p0[b]) * self.t[b]      # axial = rest + (x_k - p0_k) t_k
        if self.t[k] != 0:
            z0, z1 = self.p0[k] - rest / self.t[k], self.p0[k] + (self.len - rest) / self.t[k]
            l, h = np.maximum(l, np.minimum(z0, z1)), np.minimum(h, np.maximum(z0, z1))
        else:
            ok = (rest >= 0) & (rest <= self.len)
            l, h = np.where(ok, l, np.nan), np.where(ok, h, np.nan)
        bad = ~(h > l)
        l, h = np.where(bad, np.nan, l), np.where(bad, np.nan, h)
        for s in self.caps:
            a_, b_ = s.line(k, xa, xb)
            l, h = np.fmin(l, a_), np.fmax(h, b_)
        return l, h

    def _keep(self, P, which):
        z = self.ax(P)
        ok = (z >= 0) & (z <= self.len) if which == 2 else (z < 0) if which == 0 else (z > self.len)
        return np.where(ok[:, None], P, np.nan)

    def plane_ext(self, e, f, v):
        out = []
        for w, s in enumerate(self.caps):
            out += [self._keep(P, w) for P in s.plane_ext(e, f, v)]
        l, h, P, Q = quad_free(self.A, self.p0, e, (f,), v[None])
        if P is not None:
            out += [self._keep(P, 2), self._keep(Q, 2)]
        return out

    def space_ext(self, e):
        return np.concatenate([self._keep(s.space_ext(e), w) for w, s in enumerate(self.caps)])

    def plane_seam(self, f, v):
        """the two circles where cylinder and cap meet, cut by the plane."""
        t, out = self.t, []
        g = -t[f] * t
        g[f] += 1                                                 # in-circle-plane direction of steepest x_f
        gg = 1 - t[f]**2
        if gg < 1e-28:
            return np.zeros((0, len(v), 3))
        q = np.cross(t, g) / math.sqrt(gg)
        for p in (self.p0, self.p1):
            z = (v - p[f]) / gg
            r2 = self.rad**2 - z**2 * gg
            s = np.sqrt(np.where(r2 > 0, r2, np.nan))
            for sg in (-1, 1):
                out.append(p + z[:, None] * g + sg * s[:, None] * q)
        return np.array(out)

    def space_seam(self, k):
        """on the circles: extremes along the outer axis, places with no k-part of the normal."""
        out, b = [], (k + 2) % 3
        for p in (self.p0, self.p1):
            g = -self.t[b] * self.t
            g[b] += 1
            m = np.array([self.t[1] * (k == 2) - self.t[2] * (k == 1), self.t[2] * (k == 0) - self.t[0] * (k == 2),
                          self.t[0] * (k == 1) - self.t[1] * (k == 0)])
            for d in (g, m):
                n = np.linalg.norm(d)
                if n > 1e-14:
                    out += [p + self.rad * d / n, p - self.rad * d / n]
        return np.array(out).reshape(-1, 3)

    def sil(self, k, vk):
        P = quad_sil(self.A, self.p0, k, vk)
        return self._keep(P, 2) if len(P) else P

    def dist(self, X):
        z = np.clip(self.ax(X), 0, self.len)
        v = X - self.p0 - z[:, None] * self.t
        r = np.sqrt((v**2).sum(1))
        return r - self.rad, v / np.maximum(r, 1e-300)[:, None]

    def normal(self, X):
        return self.dist(X)[1]

    def farthest(self, C):
        d = [np.linalg.norm(p - C) for p in (self.p0, self.p1)]
        p = (self.p0, self.p1)[int(np.argmax(d))]
        return float(max(d)) + self.rad, p + self.rad * (p - C) / max(d)

    def moved(self, x):
        return Capsule(self.p0 + x, self.p1 + x, self.rad)

    def record(self):
        return dict(kind='capsule', size=[self.rad, self.len], centre=self.c.tolist(), axis=self.t.tolist())


class Box:
    """a box with sharp edges: half sizes hs along the columns of R. A thin plate is a box with one small size."""

    def __init__(self, c, hs, R=None):
        self.c, self.hs = np.array(c, float), np.array(hs, float)
        self.R = np.eye(3) if R is None else np.array(R, float)
        s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        self.vert = self.c + (s * self.hs) @ self.R.T
        self.edge = [(i, j) for i in range(8) for j in range(i) if abs(s[i] - s[j]).sum() == 2]
        self.lo, self.hi = self.vert.min(0), self.vert.max(0)
        self.volume = 8 * float(np.prod(self.hs))
        self.curv = math.inf

    def line(self, k, xa, xb):
        a, b = (k + 1) % 3, (k + 2) % 3
        l, h = np.full(len(xa), -np.inf), np.full(len(xa), np.inf)
        for j in range(3):
            n = self.R[:, j]
            r = (xa - self.c[a]) * n[a] + (xb - self.c[b]) * n[b]
            if abs(n[k]) > 1e-15:
                z0, z1 = self.c[k] + (-self.hs[j] - r) / n[k], self.c[k] + (self.hs[j] - r) / n[k]
                l, h = np.maximum(l, np.minimum(z0, z1)), np.minimum(h, np.maximum(z0, z1))
            else:
                l = np.where(np.abs(r) < self.hs[j], l, np.inf)
        bad = ~(h > l)
        return np.where(bad, np.nan, l), np.where(bad, np.nan, h)

    def plane_ext(self, e, f, v):
        return []

    def space_ext(self, e):
        return NONE

    def plane_seam(self, f, v):
        out = []
        for i, j in self.edge:
            p, q = self.vert[i], self.vert[j]
            d = q[f] - p[f]
            t = (v - p[f]) / d if abs(d) > 1e-15 else np.full(len(v), np.nan)
            t = np.where((t >= 0) & (t <= 1), t, np.nan)
            out.append(p + t[:, None] * (q - p))
        return np.array(out)

    def space_seam(self, k):
        return self.vert

    def sil(self, k, vk):
        return NONE

    def dist(self, X):
        y = (X - self.c) @ self.R
        d = np.abs(y) - self.hs
        v = np.maximum(d, 0)
        r = np.sqrt((v**2).sum(1))
        g = v * np.sign(y) / np.maximum(r, 1e-300)[:, None]
        return np.where(r > 0, r, d.max(1)), g @ self.R.T

    def normal(self, X):
        y = (X - self.c) @ self.R
        j = np.argmax(np.abs(y) - self.hs, 1)
        return (self.R[:, j] * np.sign(y[np.arange(len(X)), j])).T

    def farthest(self, C):
        d = np.linalg.norm(self.vert - C, axis=1)
        return float(d.max()), self.vert[int(d.argmax())]

    def moved(self, x):
        return Box(self.c + x, self.hs, self.R)

    def record(self):
        return dict(kind='box', size=self.hs.tolist(), centre=self.c.tolist(), rotation=self.R.tolist())


class Prism(Box):
    """convex polygon V (anticlockwise, plane of the first two columns of R), half length hz along the third: wedges and blades"""

    def __init__(self, c, V, hz, R=None):
        self.c, self.V, self.hz = np.array(c, float), np.array(V, float), float(hz)
        self.R = np.eye(3) if R is None else np.array(R, float)
        m = len(self.V)
        T = np.roll(self.V, -1, 0) - self.V
        self.L = np.hypot(T[:, 0], T[:, 1])
        self.T = T / self.L[:, None]
        n2 = np.c_[self.T[:, 1], -self.T[:, 0]]
        self.n2 = n2
        self.N = np.concatenate([np.c_[n2, np.zeros(m)], [[0, 0, 1.0], [0, 0, -1.0]]]) @ self.R.T
        self.off = np.r_[(n2 * self.V).sum(1), self.hz, self.hz]
        self.vert = self.c + np.concatenate([np.c_[self.V, np.full(m, z)] for z in (-self.hz, self.hz)]) @ self.R.T
        self.edge = [(i, (i + 1) % m) for i in range(m)] + [(m + i, m + (i + 1) % m) for i in range(m)] + [(i, m + i) for i in range(m)]
        self.lo, self.hi = self.vert.min(0), self.vert.max(0)
        x, y = self.V.T
        self.volume = float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) * self.hz)
        self.curv = math.inf

    def line(self, k, xa, xb):
        a, b = (k + 1) % 3, (k + 2) % 3
        l, h = np.full(len(xa), -np.inf), np.full(len(xa), np.inf)
        for n, o in zip(self.N, self.off):
            r = o - (xa - self.c[a]) * n[a] - (xb - self.c[b]) * n[b]
            if abs(n[k]) > 1e-15:
                z = self.c[k] + r / n[k]
                l, h = (l, np.minimum(h, z)) if n[k] > 0 else (np.maximum(l, z), h)
            else:
                l = np.where(r > 0, l, np.inf)
        bad = ~(h > l)
        return np.where(bad, np.nan, l), np.where(bad, np.nan, h)

    def dist(self, X):
        y = (X - self.c) @ self.R
        D = np.einsum('nmd,md->nm', y[:, None, :2] - self.V, self.n2)
        t = np.clip(np.einsum('nmd,md->nm', y[:, None, :2] - self.V, self.T), 0, self.L)
        P = self.V + t[..., None] * self.T
        r = np.linalg.norm(y[:, None, :2] - P, axis=2)
        i, q = r.argmin(1), np.arange(len(y))
        ins = D.max(1) <= 0
        v = np.where(ins[:, None], 0.0, y[:, :2] - P[q, i])
        z = np.maximum(np.abs(y[:, 2]) - self.hz, 0) * np.sign(y[:, 2])
        g = np.c_[v, z]
        d = np.linalg.norm(g, axis=1)
        return np.where(d > 0, d, np.maximum(D.max(1), np.abs(y[:, 2]) - self.hz)), (g / np.maximum(d, 1e-300)[:, None]) @ self.R.T

    def normal(self, X):
        return self.N[np.argmax((X - self.c) @ self.N.T - self.off, 1)]

    def moved(self, x):
        return Prism(self.c + x, self.V, self.hz, self.R)

    def record(self):
        return dict(kind='prism', V=self.V.tolist(), hz=self.hz, centre=self.c.tolist(), rotation=self.R.tolist())


class Body:
    """a rigid body: a union of parts, the point its spin is taken about, and the length that scales a spin."""

    def __init__(self, parts, centre=None, length=1.0):
        self.parts = list(parts)
        self.centre = np.array(self.parts[0].c if centre is None else centre, float)
        self.length = float(length)

    def moved(self, x):
        return Body([p.moved(np.asarray(x)) for p in self.parts], self.centre + x, self.length)

    def farthest(self, C):
        return max((p.farthest(C) for p in self.parts), key=lambda t: t[0])


def rotation(rng):
    """a uniformly random rotation."""
    q = rng.standard_normal(4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def seam_curves(p):
    """the curves where the surface of a part is not smooth: functions t in [0,1] -> points."""
    if isinstance(p, Box):
        return [lambda t, i=i, j=j: p.vert[i] + t[:, None] * (p.vert[j] - p.vert[i]) for i, j in p.edge]
    if isinstance(p, Capsule):
        u = np.linalg.svd(p.t[None])[2][1:]
        return [lambda t, q=q: q + p.rad * (np.cos(2 * math.pi * t)[:, None] * u[0] + np.sin(2 * math.pi * t)[:, None] * u[1]) for q in (p.p0, p.p1)]
    return []
