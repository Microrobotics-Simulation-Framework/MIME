"""1-D lubrication model of a squeezed film resolved along and not across.
Discrete flux q_h = (C0 quadratic a leaf) * g^2, rows 1 and x a leaf on q_h' = V,
energy 12 int q^2 / g^3.  Indicators: two-level difference, repaired upper bound,
pressure-Galerkin lower bound.  Own code; a model, not the method."""
import numpy as np, sys, json
GX, GW = np.polynomial.legendre.leggauss(8)

def quad_pts(a, b, lmax):
    n = max(4, int(np.ceil((b - a) / lmax)))
    e = np.linspace(a, b, n + 1)
    x = (e[:-1, None] + e[1:, None]) / 2 + (e[1:, None] - e[:-1, None]) / 2 * GX[None, :]
    w = (e[1:, None] - e[:-1, None]) / 2 * GW[None, :]
    return x.ravel(), w.ravel()

def shape(a, b, x):
    t = (x - a) / (b - a)
    N = np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])
    dN = np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1]) / (b - a)
    return N, dN

def leaves_uniform(xa, xb, H, shift):
    k0 = np.floor((xa - shift) / H)
    e = shift + H * np.arange(k0, k0 + (xb - xa) / H + 3)
    e = e[(e > xa + 1e-15) & (e < xb - 1e-15)]
    e = np.concatenate([[xa], e, [xb]])
    return list(zip(e[:-1], e[1:]))

def leaves_rule(g, xa, xb, shift, kmax=40, cap=None, h=1.0):
    """dyadic leaves, split while larger than the least lam inside; lam from s = max(g/2, D/8), beta 1/8."""
    ys = np.linspace(xa, xb, 20001); gy = g(ys)
    # D: distance to nearest point with gap >= 2 g(y), or to the mouth
    D = np.empty_like(ys)
    order = np.argsort(gy)
    for i in range(len(ys)):
        m = gy >= 2 * gy[i]
        d = np.min(np.abs(ys[m] - ys[i])) if m.any() else np.inf
        D[i] = min(d, ys[i] - xa, xb - ys[i]) if not m.any() else d
    s = np.maximum(gy / 2, D / 8)
    def lam_min(a, b):
        d = np.maximum(0, np.maximum(a - ys, ys - b))
        return np.min(s + 0.125 * d)
    out = []
    def rec(a, b, k):
        if b <= xa or a >= xb: return
        if (b - a) > lam_min(max(a, xa), min(b, xb)) and k < (cap if cap is not None else kmax):
            m = (a + b) / 2; rec(a, m, k + 1); rec(m, b, k + 1)
        else:
            out.append((max(a, xa), min(b, xb)))
    k0 = int(np.floor((xa - shift) / h))
    c = shift + k0 * h
    while c < xb:
        rec(c, c + h, 0); c += h
    return [(a, b) for a, b in out if b - a > 0]

def solve(g, leaves, lam, V=1.0, drop=(), droprow=False):
    nl = len(leaves); nn = 2 * nl + 1
    K = np.zeros((nn, nn)); B = np.zeros((2 * nl, nn)); c = np.zeros(2 * nl)
    for k, (a, b) in enumerate(leaves):
        x, w = quad_pts(a, b, lam / 16)
        N, dN = shape(a, b, x); gg = g(x); idx = [2 * k, 2 * k + 1, 2 * k + 2]
        K[np.ix_(idx, idx)] += 12 * (N * (w * gg)) @ N.T
        xc = (a + b) / 2; Na, _ = shape(a, b, np.array([a, b])); ge = g(np.array([a, b]))
        # row 1: [q]_a^b = V (b-a); row x: [q (x-xc)] - int q = 0
        B[2 * k, idx] = Na[:, 1] * ge[1] ** 2 - Na[:, 0] * ge[0] ** 2
        c[2 * k] = V * (b - a)
        B[2 * k + 1, idx] = (Na[:, 1] * ge[1] ** 2 * (b - xc) - Na[:, 0] * ge[0] ** 2 * (a - xc)) - (N * (w * gg ** 2)).sum(1)
        c[2 * k + 1] = 0.0
        sc = np.abs(B[2 * k:2 * k + 2, idx]).max(1); B[2 * k:2 * k + 2] /= sc[:, None]; c[2 * k:2 * k + 2] /= sc
    keep = np.array([i for i in range(nn) if i not in set(2 * k + 1 for k in drop)])
    if droprow:
        rk = np.array([i for i in range(2 * nl) if i not in set(2 * k + 1 for k in drop)]); B = B[rk]; c = c[rk]
    Kk = K[np.ix_(keep, keep)]; Bk = B[:, keep]
    d = np.sqrt(np.diag(Kk)); Kk = Kk / d[:, None] / d[None, :]; Bk = Bk / d[None, :]
    n = len(keep); m = len(c); A = np.block([[Kk, Bk.T], [Bk, np.zeros((m, m))]])
    sol = np.linalg.lstsq(A, np.concatenate([np.zeros(n), c]), rcond=1e-13)[0]
    pi = np.zeros(nn); pi[keep] = sol[:n] / d
    res = np.abs(B @ pi - c).max()
    return pi, res

def measures(g, leaves, lam, pi, V=1.0):
    """F_h, repaired upper bound, repair energy; exact F on the same quadrature."""
    Fh = Urep = Rep = 0.0; I0 = I1 = I2 = 0.0
    for k, (a, b) in enumerate(leaves):
        x, w = quad_pts(a, b, lam / 16); N, _ = shape(a, b, x); gg = g(x)
        q = (pi[2 * k:2 * k + 3] @ N) * gg ** 2
        qa = pi[2 * k] * g(np.array([a]))[0] ** 2
        qr = qa + V * (x - a)
        Fh += 12 * (w * q ** 2 / gg ** 3).sum(); Urep += 12 * (w * qr ** 2 / gg ** 3).sum()
        Rep += 12 * (w * (q - qr) ** 2 / gg ** 3).sum()
        I0 += (w / gg ** 3).sum(); I1 += (w * x / gg ** 3).sum(); I2 += (w * x * x / gg ** 3).sum()
    F = 12 * V * V * (I2 - I1 * I1 / I0)
    return Fh, Urep, Rep, F

def lower(g, leaves, lam, V=1.0, deg3=False):
    """Galerkin for the pressure (C0 quadratic a leaf, zero at both ends): L = b' A^-1 b <= F."""
    nl = len(leaves); nn = 2 * nl + 1
    A = np.zeros((nn, nn)); bb = np.zeros(nn)
    for k, (a, b) in enumerate(leaves):
        x, w = quad_pts(a, b, lam / 16); N, dN = shape(a, b, x); gg = g(x); idx = [2 * k, 2 * k + 1, 2 * k + 2]
        A[np.ix_(idx, idx)] += (dN * (w * gg ** 3 / 12)) @ dN.T
        bb[idx] += V * (N * w).sum(1)
    A = A[1:-1, 1:-1]; bb = bb[1:-1]
    d = np.sqrt(np.diag(A)); y = np.linalg.solve(A / d[:, None] / d[None, :], bb / d)
    return float((bb / d) @ y)

def run(g, leaves, lam, drop=(), droprow=False):
    pi, res = solve(g, leaves, lam, drop=drop, droprow=droprow)
    Fh, Urep, Rep, F = measures(g, leaves, lam, pi)
    L = lower(g, leaves, lam)
    return dict(F=F, Fh=Fh, Urep=Urep, Rep=Rep, L=L, res=res, n=len(leaves))

def halve(leaves):
    out = []
    for a, b in leaves: out += [(a, (a + b) / 2), ((a + b) / 2, b)]
    return out
