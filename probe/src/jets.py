"""Fields with their first three derivatives, as plain tensors; the wall potentials of a room and of a solid box."""
import itertools, math
import numpy as np, numba as nb


def s3(g, H): return g[:, :, None, None] * H[:, None] + g[:, None, :, None] * H[:, :, None] + g[:, None, None, :] * H[:, :, :, None]


class J:
    __slots__ = 'v g H T'.split()
    def __init__(s, v, g, H, T=None): s.v, s.g, s.H, s.T = v, g, H, T

    def f(s, d):
        """f(s) from its derivatives d = f, f', f'', f'''"""
        o = s.g[:, :, None] * s.g[:, None]; H = d[1][:, None, None] * s.H + d[2][:, None, None] * o; T = None
        if s.T is not None: T = d[1][:, None, None, None] * s.T + d[2][:, None, None, None] * s3(s.g, s.H) + d[3][:, None, None, None] * (o[..., None] * s.g[:, None, None])
        return J(d[0], d[1][:, None] * s.g, H, T)

    def __mul__(a, b):
        if not isinstance(b, J): return J(a.v * b, a.g * b, a.H * b, None if a.T is None else a.T * b)
        o = a.g[:, :, None] * b.g[:, None]; x, y = a.v[:, None], b.v[:, None]; H = x[..., None] * b.H + y[..., None] * a.H + o + o.transpose(0, 2, 1); T = None
        if a.T is not None and b.T is not None: T = x[..., None, None] * b.T + y[..., None, None] * a.T + s3(a.g, b.H) + s3(b.g, a.H)
        return J(a.v * b.v, x * b.g + y * a.g, H, T)
    __rmul__ = __mul__
    def __add__(a, b): return J(a.v + b, a.g, a.H, a.T) if not isinstance(b, J) else J(a.v + b.v, a.g + b.g, a.H + b.H, None if a.T is None or b.T is None else a.T + b.T)
    __radd__ = __add__
    def __sub__(a, b): return a + b * -1.
    def inv(s): i = 1 / s.v; return s.f([i, -i * i, 2 * i ** 3, -6 * i ** 4])
    def sqrt(s): r = np.sqrt(s.v); return s.f([r, .5 / r, -.25 / r ** 3, .375 / r ** 5])
    def d(s, k): return J(s.g[:, k], s.H[:, k], s.T[:, k])
    def low(s): return J(s.v, s.g, s.H)
    def at(s, Q):
        """the same field in coordinates y with x = Q y + c"""
        return J(s.v, s.g @ Q, np.einsum('nij,ia,jb->nab', s.H, Q, Q, optimize=True), None if s.T is None else np.einsum('nijk,ia,jb,kc->nabc', s.T, Q, Q, Q, optimize=True))


def coord(X, d, p, sg=1.):
    n = len(X); g = np.zeros((n, 3)); g[:, d] = sg; return J(sg * (X[:, d] - p), g, np.zeros((n, 3, 3)), np.zeros((n, 3, 3, 3)))


def arc(q):
    """arctan and derivatives"""
    v = q.v; w = 1 / (1 + v * v); return q.f([np.arctan(v), w, -2 * v * w * w, (6 * v * v - 2) * w ** 3])


SER = [(-1.) ** k / (2 * k + 1) for k in range(14)]


def arcq(q):
    """arctan(q) / q and derivatives, |q| <= 1 (series under .1)"""
    v = q.v; m = abs(v) < .1; t = np.where(m, .5, v); w = 1 / (1 + t * t); A = [np.arctan(t), w, -2 * t * w * w, (6 * t * t - 2) * w ** 3]; g = [A[0] / t]
    for k in range(1, 4): g.append((A[k] - k * g[-1]) / t)
    P = np.polynomial.Polynomial([c if i == 0 else 0. for c in SER for i in (0, 1)]); return q.f([np.where(m, P.deriv(k)(v) if k else P(v), g[k]) for k in range(4)])


def slowbox(X, half):
    """(1 / 2 pi) x surface integral of 1 / distance^3 over the box |x_d| < half_d, for points outside."""
    tot = None
    for d in range(3):
        u, v = (d + 1) % 3, (d + 2) % 3
        for sd in (-1., 1.):
            z = coord(X, d, sd * half[d]); z.v = np.where(abs(z.v) < 1e-13, 1e-13, z.v); zz = z * z; n = np.zeros(len(X))
            for su in (-1., 1.):
                x = coord(X, u, su * half[u], su)
                for sv in (-1., 1.):                                    # corner: the quadrant x < 0, y < 0 seen from the corner; the rectangle = plane - ... by signs
                    y = coord(X, v, sv * half[v], sv); r = (x * x + y * y + zz).sqrt(); c = x * y * r.inv(); far = abs(c.v) >= abs(z.v)
                    cc = J(np.where(far, c.v, 1.), c.g, c.H, c.T); ci = cc.inv(); a = arcq(z * ci) * ci * -1.; b = arc(c * z.inv()) * z.inv()
                    k = far.astype(float); e = a * 1.; m = 1 - k; F = J(k * a.v + m * b.v, k[:, None] * a.g + m[:, None] * b.g, k[:, None, None] * a.H + m[:, None, None] * b.H, k[:, None, None, None] * a.T + m[:, None, None, None] * b.T)
                    n += k * np.sign(c.v) * np.sign(z.v); tot = F if tot is None else tot + F
            iz = z.inv(); tot = tot + J(iz.v * n, iz.g * n[:, None], iz.H * n[:, None, None], iz.T * n[:, None, None, None]) * (np.pi / 2)
    return tot * (1 / (2 * np.pi))


MON = [e for o in range(4) for e in itertools.product(range(o, -1, -1), repeat=3) if sum(e) == o]; IM = {e: i for i, e in enumerate(MON)}
PR = np.array([(i, j, IM[tuple(np.add(a, b))]) for i, a in enumerate(MON) for j, b in enumerate(MON) if sum(a) + sum(b) < 4])
FACT = np.array([math.factorial(a) * math.factorial(b) * math.factorial(c) for a, b, c in MON], float)
WH = [IM[tuple(int(v) for v in np.bincount(t, minlength=3))] for t in itertools.product(range(3), repeat=2)]; WT = [IM[tuple(int(v) for v in np.bincount(t, minlength=3))] for t in itertools.product(range(3), repeat=3)]


@nb.njit(cache=False, fastmath=True)
def mul(a, b, c, PR):
    c[:] = 0
    for k in range(len(PR)): c[PR[k, 2]] += a[PR[k, 0]] * b[PR[k, 1]]


@nb.njit(cache=False, fastmath=True)
def comp(a, f0, f1, f2, f3, c, w1, w2, w3, PR):
    # c = f(a) from f, f1 = f', f2 = f'' / 2, f3 = f''' / 6
    w1[:] = a; w1[0] = 0; mul(w1, w1, w2, PR); mul(w2, w1, w3, PR); c[:] = f1 * w1 + f2 * w2 + f3 * w3; c[0] = f0


@nb.njit(cache=False, fastmath=True)
def fastbox(X, h, PR, out):
    # box() with truncated power series, one point at a time
    x, y, z, r, c, q, t, u, e, tot, w1, w2, w3, iz = [np.empty(20) for _ in range(14)]; g = np.zeros(4)
    for p in range(len(X)):
        tot[:] = 0
        for d in range(3):
            a, b = (d + 1) % 3, (d + 2) % 3
            for sd in (-1., 1.):
                z[:] = 0; z[0] = X[p, d] - sd * h[d]; z[1 + d] = 1
                if abs(z[0]) < 1e-13: z[0] = 1e-13
                n = 0.; i = 1 / z[0]; comp(z, i, -i * i, i ** 3, -i ** 4, iz, w1, w2, w3, PR)
                for su in (-1., 1.):
                    for sv in (-1., 1.):
                        x[:] = 0; x[0] = su * (X[p, a] - su * h[a]); x[1 + a] = su; y[:] = 0; y[0] = sv * (X[p, b] - sv * h[b]); y[1 + b] = sv
                        mul(x, x, r, PR); mul(y, y, t, PR); r[:] += t; mul(z, z, t, PR); r[:] += t; i = 1 / r[0]; s = i ** .5; comp(r, s, -.5 * s * i, .375 * s * i * i, -.3125 * s * i ** 3, u, w1, w2, w3, PR); mul(x, y, t, PR); mul(t, u, c, PR)
                        if abs(c[0]) >= abs(z[0]):
                            i = 1 / c[0]; comp(c, i, -i * i, i ** 3, -i ** 4, e, w1, w2, w3, PR); mul(z, e, q, PR); v = q[0]; g[:] = 0
                            if abs(v) < .1:
                                for k in range(14):
                                    cc = (-1.) ** k / (2 * k + 1); m = 2 * k; g[0] += cc * v ** m
                                    if m > 0: g[1] += cc * m * v ** (m - 1); g[2] += cc * m * (m - 1) / 2 * v ** (m - 2)
                                    if m > 2: g[3] += cc * m * (m - 1) * (m - 2) / 6 * v ** (m - 3)
                            else: w = 1 / (1 + v * v); g[0] = np.arctan(v) / v; g[1] = (w - g[0]) / v; g[2] = (-v * w * w - g[1]) / v; g[3] = ((3 * v * v - 1) / 3 * w ** 3 - g[2]) / v
                            comp(q, g[0], g[1], g[2], g[3], t, w1, w2, w3, PR); mul(t, e, u, PR); tot[:] -= u; n += np.sign(c[0]) * np.sign(z[0])
                        else: mul(c, iz, q, PR); v = q[0]; w = 1 / (1 + v * v); comp(q, np.arctan(v), w, -v * w * w, (3 * v * v - 1) / 3 * w ** 3, t, w1, w2, w3, PR); mul(t, iz, u, PR); tot[:] += u
                tot[:] += n * np.pi / 2 * iz
        out[p] = tot / (2 * np.pi)


def box(X, half):
    o = np.empty((len(X), 20)); fastbox(np.ascontiguousarray(X), half, PR, o); o *= FACT; return J(o[:, 0].copy(), o[:, 1:4].copy(), o[:, WH].reshape(-1, 3, 3), o[:, WT].reshape(-1, 3, 3, 3))


def room(X, size=8.):
    t = None
    for d in range(3):
        for q in (coord(X, d, 0.), coord(X, d, size, -1.)): i = q.inv(); t = i if t is None else t + i
    return t


if __name__ == '__main__':
    g = np.random.default_rng(0); h = np.array([1., 1., .25]); X = g.uniform(-2, 2, (60, 3)); X[:20, 2] = -.25 - 10. ** g.uniform(-6, -1, 20); X[20:30, 0] = 1 + 1e-7; X = X[(abs(X) > h).any(1)]; x, w = np.polynomial.legendre.leggauss(400); q = np.zeros(len(X)); near = np.max(abs(X) - h, 1) > .08
    for d in range(3):
        u, v = (d + 1) % 3, (d + 2) % 3
        for s in (-1, 1):
            Y = np.zeros((160000, 3)); Y[:, d] = s * h[d]; Y[:, u] = np.repeat(x, 400) * h[u]; Y[:, v] = np.tile(x, 400) * h[v]; W = np.outer(w, w).ravel() * h[u] * h[v]
            for i in np.flatnonzero(near): q[i] += W @ (((X[i] - Y) ** 2).sum(1) ** -1.5) / (2 * np.pi)
    p = box(X, h); print('value', abs(p.v[near] / q[near] - 1).max(), 'n', near.sum())
    a, b = slowbox(X, h), p; print('two codes', [float((abs(getattr(a, k) - getattr(b, k)).reshape(len(X), -1).max(1) / abs(getattr(a, k)).reshape(len(X), -1).max(1)).max()) for k in 'vgHT'])
    e = 1e-5
    for k in range(3):
        a, b = X.copy(), X.copy(); a[:, k] += e; b[:, k] -= e; A, B = box(a, h), box(b, h); m = near
        print(k, abs((A.v - B.v)[m] / 2 / e - p.g[m, k]).max(), abs((A.g - B.g)[m] / 2 / e - p.H[m, k]).max(), abs((A.H - B.H)[m] / 2 / e - p.T[m, k]).max(), 'size', abs(p.T[m]).max())
    print('film', X[:4, 2] + .25, p.v[:4] * abs(X[:4, 2] + .25))
