"""film functions of a 2-D cut-cell flow solver, made from the solver's own wall potentials only.

For each rigid body b: a divergence-free lift (curl of a stream function that is the lubrication profile between any two walls)
for its three rigid motions, one flux function, and four film-pressure functions on the ring round b (integrals along the ring
where the share of b is one half).  No pair of walls is named, no gap is compared with anything.
"""
import numpy as np
from geo import jit, _rule, _NA, _X, _W, ends


@jit
def phi3(P, nown, X):
    """potentials of the walls with derivatives to third order: f, x, y, xx, xy, yy, xxx, xxy, xyy, yyy"""
    A = np.zeros((len(X), nown, 10))
    L = np.empty(10)
    for i in range(len(X)):
        x, y = X[i, 0], X[i, 1]
        for j in range(len(P)):
            p = P[j]
            L[:] = 0.
            if p[0] == 0:
                Ln = np.hypot(p[4] - p[2], p[5] - p[3])
                ex, ey = (p[4] - p[2]) / Ln, (p[5] - p[3]) / Ln          # along the segment
                wx, wy = p[2] - x, p[3] - y
                d = -ey * wx + ex * wy                                    # normal (-ey, ex) . (y - x)
                d = 1e-15 if abs(d) < 1e-15 else d
                t1 = ex * wx + ey * wy
                a, b, t0, te = 0., abs(d), t1, t1 + Ln
                mode, k, u0, u1 = _rule(a, b, t0, te)
            else:
                dx, dy = x - p[2], y - p[3]
                r, sg = p[4], p[7]
                D = np.hypot(dx, dy)
                if D < 1e-12 * r:
                    dx = 1e-12 * r
                    D = np.hypot(dx, dy)
                d = D - r
                d = 1e-15 if abs(d) < 1e-15 else d
                am = .5 * (p[5] + p[6])
                a = np.arctan2(dy, dx)
                a = am + (a - am + np.pi) % (2 * np.pi) - np.pi
                b = max(abs(np.log(D / r)), 1e-14)
                ex, ey = dx / D, dy / D
                mode, k, u0, u1 = _rule(a, b, p[5], p[6])
            c, h = .5 * (u0 + u1), .5 * (u1 - u0)
            for q in range(_NA[k]):
                u = c + h * _X[k, q]
                w = .5 * h * _W[k, q]
                if mode:
                    ph = b * np.sinh(u)
                    w *= b * np.cosh(u)
                else:
                    ph = u - a
                if p[0] == 0:
                    r0, r1, n0, n1, m = ph, d, 0., 1., d
                else:
                    w *= r
                    s2 = np.sin(.5 * ph) ** 2
                    r0, r1 = -(d + 2 * r * s2), r * np.sin(ph)
                    n0, n1 = -sg * (1 - 2 * s2), -sg * np.sin(ph)
                    m = sg * (d - 2 * D * s2)
                u2 = 1 / (r0 * r0 + r1 * r1)
                a3 = w * u2 * np.sqrt(u2)
                a5 = 3 * a3 * u2
                a7 = 5 * a5 * u2
                a9 = 7 * a7 * u2
                L[0] += m * a3
                L[1] += m * r0 * a5 - n0 * a3
                L[2] += m * r1 * a5 - n1 * a3
                L[3] += -2 * n0 * r0 * a5 - m * a5 + m * r0 * r0 * a7
                L[4] += -(n0 * r1 + n1 * r0) * a5 + m * r0 * r1 * a7
                L[5] += -2 * n1 * r1 * a5 - m * a5 + m * r1 * r1 * a7
                L[6] += 3 * n0 * a5 - 3 * n0 * r0 * r0 * a7 - 3 * m * r0 * a7 + m * r0 ** 3 * a9
                L[7] += n1 * a5 - (2 * n0 * r0 * r1 + n1 * r0 * r0) * a7 - m * r1 * a7 + m * r0 * r0 * r1 * a9
                L[8] += n0 * a5 - (2 * n1 * r1 * r0 + n0 * r1 * r1) * a7 - m * r0 * a7 + m * r1 * r1 * r0 * a9
                L[9] += 3 * n1 * a5 - 3 * n1 * r1 * r1 * a7 - 3 * m * r1 * a7 + m * r1 ** 3 * a9
            # from the local axes e = (ex, ey), t = (-ey, ex) to x, y
            B = A[i, int(p[1])]
            C, S = ex, ey
            B[0] += L[0]
            B[1] += C * L[1] - S * L[2]
            B[2] += S * L[1] + C * L[2]
            B[3] += C * C * L[3] - 2 * C * S * L[4] + S * S * L[5]
            B[4] += C * S * (L[3] - L[5]) + (C * C - S * S) * L[4]
            B[5] += S * S * L[3] + 2 * C * S * L[4] + C * C * L[5]
            B[6] += C ** 3 * L[6] - 3 * C * C * S * L[7] + 3 * C * S * S * L[8] - S ** 3 * L[9]
            B[7] += C * C * S * L[6] + (C ** 3 - 2 * C * S * S) * L[7] + (S ** 3 - 2 * C * C * S) * L[8] + C * S * S * L[9]
            B[8] += C * S * S * L[6] + (2 * C * C * S - S ** 3) * L[7] + (C ** 3 - 2 * C * S * S) * L[8] - C * C * S * L[9]
            B[9] += S ** 3 * L[6] + 3 * C * S * S * L[7] + 3 * C * C * S * L[8] + C ** 3 * L[9]
    return A


class Jet:
    """second-order Taylor jet: rows v, x, y, xx, xy, yy"""
    __slots__ = ('a',)

    def __init__(s, *a): s.a = a
    def __add__(s, o): return Jet(*(p + q for p, q in zip(s.a, o.a))) if isinstance(o, Jet) else Jet(s.a[0] + o, *s.a[1:])
    __radd__ = __add__
    def __neg__(s): return Jet(*(-p for p in s.a))
    def __sub__(s, o): return s + (-o)
    def __rsub__(s, o): return (-s) + o

    def __mul__(s, o):
        if not isinstance(o, Jet): return Jet(*(p * o for p in s.a))
        v, x, y, xx, xy, yy = s.a; V, X, Y, XX, XY, YY = o.a
        return Jet(v * V, x * V + v * X, y * V + v * Y, xx * V + 2 * x * X + v * XX, xy * V + x * Y + y * X + v * XY, yy * V + 2 * y * Y + v * YY)
    __rmul__ = __mul__

    def fn(s, f, f1, f2):
        v, x, y, xx, xy, yy = s.a
        return Jet(f, f1 * x, f1 * y, f2 * x * x + f1 * xx, f2 * x * y + f1 * xy, f2 * y * y + f1 * yy)

    def inv(s): r = 1 / s.a[0]; return s.fn(r, -r * r, 2 * r ** 3)


def blend(e, kind):
    v = e.a[0]
    if kind == 'cubic': return e.fn(v * v * (3 - 2 * v), 6 * v * (1 - v), 6 - 12 * v)
    return e.fn(v ** 3 * (10 - 15 * v + 6 * v * v), 30 * v * v * (1 - v) ** 2, 60 * v * (1 - v) * (1 - 2 * v))


def chunks(f, X, n=60000):
    z = [f(X[i:i + n]) for i in range(0, max(len(X), 1), n)]
    return [np.concatenate([q[k] for q in z]) for k in range(len(z[0]))]


class Films:
    """lift and pressure functions of every rigid body of a scene (scene axes)"""

    def __init__(s, scene, g):
        s.g, s.nr = g, scene.nr
        s.c = [scene.body[b]['c'] for b in scene.rigid]
        s.q = [np.concatenate(scene.body[b]['curves']) for b in scene.rigid]
        s.N = g.N
        s.ring = [Ring(s, i) for i in range(s.nr)]
        s.shift = np.array([r.shift for r in s.ring])                     # constants of the stream functions: zero net film pressure round the ring

    def stream(s, i, X, Y):
        """stream functions of the unit motions (x, y, turn) of body i, shifted: jets"""
        o, z = np.ones_like(X), np.zeros_like(X)
        x, y = X - s.c[i][0], Y - s.c[i][1]
        c = s.shift[i]
        return [Jet(y + c[0], z, o, z, z, z), Jet(-x + c[1], -o, z, z, z, z), Jet(-.5 * (x * x + y * y) + c[2], -x, -y, -o, z, -o)]

    def lift(s, X, kind='cubic', slope=1.):
        """velocity (n, 2, 4 nr) and gradient (n, 2, 2, 4 nr) of the film lifts: three motions and the flux function a body"""
        def f(X):
            F = phi3(s.N, s.g.nown, X)
            T = Jet(*(F[:, :, k].sum(1) for k in range(6))).inv()
            U, D = np.empty((len(X), 2, 4 * s.nr)), np.empty((len(X), 2, 2, 4 * s.nr))
            for i in range(s.nr):
                p = [F[:, i, k] for k in range(10)]
                P = Jet(*p[:6]); sg = P * T; S = blend(sg, kind)
                iP = P.inv(); q3 = iP * iP * iP * -1.
                Nx, Ny = Jet(p[1], p[3], p[4], p[6], p[7], p[8]) * q3, Jet(p[2], p[4], p[5], p[7], p[8], p[9]) * q3      # x minus its foot, near b
                bub = sg * sg * (1 - sg) * (-2. * slope)
                st = s.stream(i, X[:, 0], X[:, 1]); o, z = np.ones(len(X)), np.zeros(len(X))
                x, y = X[:, 0] - s.c[i][0], X[:, 1] - s.c[i][1]
                along = [Ny, -Nx, -(Nx * Jet(x, o, z, z, z, z) + Ny * Jet(y, z, o, z, z, z))]
                for k in range(4):
                    a = (S * st[k] + bub * along[k] if k < 3 else S).a; j = 4 * i + k
                    U[:, 0, j], U[:, 1, j] = a[2], -a[1]
                    D[:, 0, 0, j], D[:, 0, 1, j], D[:, 1, 0, j], D[:, 1, 1, j] = a[4], a[5], -a[3], -a[4]
            return U, D
        return chunks(f, X)

    def pressure(s, X, off=0.):
        """film pressures (n, 4 nr), constant along the normals of each body"""
        return np.concatenate([r.at(X, off) for r in s.ring], 1)


@jit
def foot(P, L, X):
    """arc length of the nearest boundary point of a closed curve"""
    o = np.empty(len(X))
    for i in range(len(X)):
        best = np.inf
        for j in range(len(P)):
            p = P[j]
            if p[0] == 0:
                dx, dy = p[4] - p[2], p[5] - p[3]
                t = min(1., max(0., ((X[i, 0] - p[2]) * dx + (X[i, 1] - p[3]) * dy) / (dx * dx + dy * dy)))
                x, y = p[2] + t * dx, p[3] + t * dy
            else:
                a = np.arctan2(X[i, 1] - p[3], X[i, 0] - p[2])
                am = .5 * (p[5] + p[6])
                a = am + (a - am + np.pi) % (2 * np.pi) - np.pi
                a = min(p[6], max(p[5], a))
                x, y = p[2] + p[4] * np.cos(a), p[3] + p[4] * np.sin(a)
                t = (a - p[5]) / (p[6] - p[5]) if p[7] > 0 else (p[6] - a) / (p[6] - p[5])
            d = np.hypot(X[i, 0] - x, X[i, 1] - y)
            if d < best:
                best = d
                o[i] = L[j] + t * (L[j + 1] - L[j])
    return o


class Ring:
    """the curve round body i where its share is one half, over the arc length of the body; film pressures along it"""

    def __init__(s, F, i):
        s.F, s.i, P = F, i, F.q[i]
        ln = np.where(P[:, 0] == 0, np.hypot(P[:, 4] - P[:, 2], P[:, 5] - P[:, 3]), P[:, 4] * (P[:, 6] - P[:, 5]))
        s.P, s.L = P, np.r_[0, np.cumsum(ln)]
        e = np.concatenate([np.linspace(a, b, max(4, int(np.ceil((b - a) / .25))) + 1)[:-1] for a, b in zip(s.L[:-1], s.L[1:])] + [s.L[-1:]])
        x, w = np.polynomial.legendre.leggauss(5); x, w = .5 * (x + 1), .5 * w
        done = []
        a, b = e[:-1], e[1:]
        for _ in range(40):
            z = (a[:, None] + (b - a)[:, None] * x).ravel()
            G = s.trace(z)[1].reshape(-1, 5)
            bad = (G.max(1) > 1.12 * G.min(1)) & (b - a > 1e-9)
            done.append((a[~bad], b[~bad]))
            if not bad.any(): break
            a, b = a[bad], b[bad]; m = .5 * (a + b); a, b = np.r_[a, m], np.r_[m, b]
        a, b = (np.concatenate(q) for q in zip(*done)); o = np.argsort(a); a, b = a[o], b[o]
        z = (a[:, None] + (b - a)[:, None] * x).ravel()
        M, G, dm = s.trace(z); W = ((b - a)[:, None] * w).ravel() * dm
        st = F_stream(F, i, M, G)                                       # flux of each motion through the section, over the shear part
        I0 = W / G ** 3; J = I0.sum()
        s.shift = -(st[:, :3] * I0[:, None]).sum(0) / J
        Me, Ge, de = s.trace(np.r_[a, b[-1:]]); se = F_stream(F, i, Me, Ge)
        c = np.r_[s.shift, 1.]
        f = lambda st, G: np.c_[st + s.shift, np.ones(len(G))] * (-12 / G ** 3)[:, None]
        dP, de_ = f(st, G) * W[:, None], f(se, Ge) * de[:, None]
        back = W * G; back /= back.sum(); jump = dP.sum(0); jump[:3] = 0.
        dP = dP - jump * back[:, None]; de_ = de_ - jump * (Ge * de / (W * G).sum())[:, None]
        cum = np.r_[np.zeros((1, 4)), np.cumsum(dP.reshape(-1, 5, 4).sum(1), 0)]
        s.s, s.p, s.dp, s.gmin, s.J = np.r_[a, b[-1:]], cum, de_, float(G.min()), J

    def body(s, z):
        j = np.clip(np.searchsorted(s.L, z, side='right') - 1, 0, len(s.P) - 1); p = s.P[j]; t = (z - s.L[j]) / (s.L[j + 1] - s.L[j])
        ln = p[:, 0] == 0; d = p[:, 4:6] - p[:, 2:4]; Ln = np.where(ln, np.hypot(*d.T), 1.)
        a = np.where(p[:, 7] > 0, p[:, 5] + t * (p[:, 6] - p[:, 5]), p[:, 6] - t * (p[:, 6] - p[:, 5])); e = np.stack([np.cos(a), np.sin(a)], 1)
        Y = np.where(ln[:, None], p[:, 2:4] + t[:, None] * d, p[:, 2:4] + p[:, 4:5] * e)
        sg = np.where(p[:, 7] > 0, 1., -1.)
        nu = np.where(ln[:, None], np.stack([d[:, 1], -d[:, 0]], 1) / Ln[:, None], e * sg[:, None])
        return Y, nu, np.where(ln, 0., sg / np.where(ln, 1., p[:, 4]))

    def trace(s, z):
        """point, gap and length ratio of the ring over the boundary points at arc length z"""
        Y, nu, kap = s.body(z); F = s.F; i = s.i
        oth = lambda A: A.sum(1) - A[:, i]
        A = phi3(F.N, F.g.nown, Y + 1e-9 * nu); d = .5 / oth(A)[:, 0]
        for _ in range(60):
            A = phi3(F.N, F.g.nown, Y + d[:, None] * nu); o, b = oth(A), A[:, i]
            h = 1 / b[:, 0] - 1 / o[:, 0]
            dh = -(b[:, 1] * nu[:, 0] + b[:, 2] * nu[:, 1]) / b[:, 0] ** 2 + (o[:, 1] * nu[:, 0] + o[:, 2] * nu[:, 1]) / o[:, 0] ** 2
            st = np.where(dh > 0, -h / np.where(dh > 0, dh, 1), -.3 * np.sign(h) * d); st = np.clip(st, -.5 * d, .5 * d); d = d + st
            if (abs(st) < 1e-13 * d).all(): break
        A = phi3(F.N, F.g.nown, Y + d[:, None] * nu); o, b = oth(A), A[:, i]; e = b - o; tau = np.stack([-nu[:, 1], nu[:, 0]], 1)
        dd = -(1 + kap * d) * (e[:, 1] * tau[:, 0] + e[:, 2] * tau[:, 1]) / (e[:, 1] * nu[:, 0] + e[:, 2] * nu[:, 1])
        return Y + d[:, None] * nu, 4 / A[:, :, 0].sum(1), np.hypot(1 + kap * d, dd)

    def at(s, X, off=0.):
        z = foot(s.P, s.L, np.ascontiguousarray(X)); L = s.L[-1]; z = (z - off) % L if off else z
        j = np.clip(np.searchsorted(s.s, z, side='right') - 1, 0, len(s.s) - 2); h = s.s[j + 1] - s.s[j]; t = ((z - s.s[j]) / h)[:, None]; h = h[:, None]
        return (1 + 2 * t) * (1 - t) ** 2 * s.p[j] + t * (1 - t) ** 2 * h * s.dp[j] + t * t * (3 - 2 * t) * s.p[j + 1] + t * t * (t - 1) * h * s.dp[j + 1]


def F_stream(F, i, M, G):
    x, y = M[:, 0] - F.c[i][0], M[:, 1] - F.c[i][1]
    return np.stack([y, -x, -.5 * (x * x + y * y) + G * G / 8], 1)
