"""Scenes for the squeezed fade. Every flow is known in closed form."""
import numpy as np
from sq import *
def knots(a, b, h, p): n = max(1, int(np.ceil((b - a) / h - 1e-9))); return np.r_[[a] * p, np.linspace(a, b, n + 1), [b] * p]
def openk(e, p): e = np.asarray(e, float); return np.r_[[e[0]] * p, e, [e[-1]] * p]
def lattice(lo, hi, h, p): return [np.r_[[h * np.floor(a / h + 1e-9)] * p, h * np.arange(np.floor(a / h + 1e-9), np.ceil(b / h - 1e-9) + 1), [h * np.ceil(b / h - 1e-9)] * p] for a, b in zip(lo, hi)]
def tiles(lines, n, Q, c, zone, nu, w0=1.):
    """pieces in own coordinates: lines = 3 lists of breaks; n = 3 counts; zone(mid) label; nu(label) stiffness"""
    g = [gauss(m) for m in n]; g3 = np.stack(np.meshgrid(*[a[0] for a in g], indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', *[a[1] for a in g]).ravel(); out = []
    for i in range(len(lines[0]) - 1):
        for j in range(len(lines[1]) - 1):
            for k in range(len(lines[2]) - 1):
                lo = np.array([lines[0][i], lines[1][j], lines[2][k]]); hi = np.array([lines[0][i + 1], lines[1][j + 1], lines[2][k + 1]]); X = lo + (hi - lo) * g3; z = zone((lo + hi) / 2); out.append((X @ Q.T + c, w3 * np.prod(hi - lo), np.full(len(X), nu(z)), z))
    return out
def wave(x, k, ph, a):                           # a sin(k.x + ph)
    k = np.asarray(k, float); t = x @ k + ph; o = np.zeros((10, len(x))); o[0] = a * np.sin(t); o[1:4] = a * np.cos(t) * k[:, None]
    for i in range(3):
        for j in range(i, 3): o[HI[i, j]] = -a * np.sin(t) * k[i] * k[j]
    return o
def trig(L, wall=False, seed=0):
    r = np.random.default_rng(seed); ks = r.normal(size=(3, 2, 3)); ks *= (2 * np.pi / L) / np.linalg.norm(ks, axis=-1, keepdims=True); ph = r.uniform(0, 6, (3, 2))
    def f(x):
        P = [wave(x, ks[m, 0], ph[m, 0], 1.) + wave(x, ks[m, 1], ph[m, 1], 1.) for m in range(3)]
        if wall: z = lin([0, 0, 1], 0, x); zz = mul(z, z); P = [mul(zz, p) for p in P]
        return curlpot(P)
    f.pot = lambda x: [wave(x, ks[m, 0], ph[m, 0], 1.) + wave(x, ks[m, 1], ph[m, 1], 1.) for m in range(3)]; return f
def poly(wall=False):                            # turning, shear and stretch: speeds of first degree (no wall) ; sliding, spin and squeeze film by the gap g are in film()
    def f(x):
        return curlpot(f.pot(x))
    def pot(x):
        a, b, c = (lin(np.eye(3)[i], 0, x) for i in range(3)); return [.5 * mul(b, b) + .3 * mul(b, c), .2 * mul(c, c) - .7 * mul(a, b),   .4 * mul(a, a) + .1 * mul(b, b) - .3 * mul(a, c)]
    f.pot = pot; return f
def slab(a, b, k):                               # exact slow flow between plates: psi(z) with value a, slope b at z = g, still at 0 ; returns function of z jets, g
    def make(g):
        def F(z): S, C = np.sinh(k * z), np.cosh(k * z); t = k * z; f1 = np.where(t < .3, -t**3 / 3 - t**5 / 30 - t**7 / 840 - t**9 / 45360, S - t * C); return np.array([[f1, t * S], [-k * t * S, k * (S + t * C)], [-k * k * (S + t * C), k * k * (2 * C + t * S)]])
        c = np.linalg.solve(F(np.array(g))[:2], [a, b]); return lambda z: np.einsum('dbn,b->dn', F(z), c)
    return make
def film(g, kind, k):
    """plate at z = g over a still wall. kind: 'slideP', 'squeezeP', 'spinP' (rigid plate, polynomial, exact slow flows) ; 'slide', 'squeeze' (soft plate, sine along x turned by .3 in the plane)"""
    e = np.array([np.cos(.3), np.sin(.3), 0]); n = np.array([-np.sin(.3), np.cos(.3), 0])
    if kind[-1] == 'P':
        def f(x):
            z = lin([0, 0, 1], 0, x); i = z[0] < g; s = z / g; s2, s3 = mul(s, s), mul(mul(s, s), s); X, Y = lin([1, 0, 0], 0, x), lin([0, 1, 0], 0, x)
            pick = lambda a, b: np.where(i, a, b)
            if kind == 'slideP': q = pick(.5 * g * s2, z - one(len(x), g / 2)); return curlpot([None, q, None])      # u = z/g ex
            if kind == 'squeezeP': H = pick(3 * s2 - 2 * s3, one(len(x))); return curlpot([.5 * mul(Y, H), -.5 * mul(X, H), None])   # the plate goes down at speed 1
            if kind == 'spinP': H = -.5 * (mul(X, X) + mul(Y, Y)); return curlpot([None, None, mul(H, pick(s, one(len(x))))]) if False else spin(x, pick(s, one(len(x))))
        return f
    a, b = (1 / k, 0.) if kind == 'squeeze' else (0., 1.); F = slab(a, b, k)(g)
    def f(x):
        z = x[:, 2]; t = k * np.maximum(z - g, 0); E = np.exp(-t); up = np.array([(a + (b + k * a) * (z - g)) * E, (b - k * (b + k * a) * (z - g)) * E, (-2 * k * b - k * k * a + k * k * (b + k * a) * (z - g)) * E])
        J = np.where(z < g, F(np.minimum(z, g)), up); q = np.zeros((10, len(x))); q[0], q[3], q[6] = J; c = wave(x, k * e, np.pi / 2 - .4, 1.); p = mul(q, c); return curlpot([n[0] * p, n[1] * p, None])
    return f
def spin(x, s):                                  # u = s (-y, x, 0), s a jet of z
    X, Y = lin([1, 0, 0], 0, x), lin([0, 1, 0], 0, x); a, b = -mul(s, Y), mul(s, X); u = np.stack([a[0], b[0], 0 * a[0]], 1); G = np.zeros((len(x), 3, 3)); G[:, 0] = a[1:4].T; G[:, 1] = b[1:4].T; return u, G
def shellflow(R1, R2, V, W):
    """ball R1 moving at V and turning at W inside a still ball R2, slow flow; exact"""
    M = lambda r: np.array([[r**2, 1, 1 / r, r**-3.], [2 * r, 0, -r**-2., -3 * r**-4.]]); c = np.linalg.solve(np.r_[M(R1), M(R2)], [.5, 0, 0, 0]); d = 1 / (R1**-3. - R2**-3.); V, W = np.asarray(V, float), np.asarray(W, float)
    def f(x):
        r = radius(x, np.zeros(3)); t = r[0]; F = comp(r, c[0] * t**2 + c[1] + c[2] / t + c[3] / t**3, 2 * c[0] * t - c[2] / t**2 - 3 * c[3] / t**4, 2 * c[0] + 2 * c[2] / t**3 + 12 * c[3] / t**5); H = comp(r, d * (R2**-3. * t**2 / 2 + 1 / t), d * (R2**-3. * t - t**-2.), d * (R2**-3. + 2 * t**-3.)); return curlpot([a + b for a, b in zip([mul(F, p) for p in cross(V, x)], [w * H for w in W])])
    return f
def cross(V, x): X = [lin(np.eye(3)[i], 0, x) for i in range(3)]; return [V[1] * X[2] - V[2] * X[1], V[2] * X[0] - V[0] * X[2], V[0] * X[1] - V[1] * X[0]]
