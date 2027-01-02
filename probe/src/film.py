"""film.py: the closed film law between round bodies and flat walls, plane flow, viscosity 1: resistance table R (3n x 3n) by the bodies' speeds (vx, vy, turn), through-flow constant minimised away.
friction = q' R q; force put into the fluid by the bodies = R q. All calls take many places at once (first index). swing: mean of R along the way less R at its end"""
import numpy as np, numba as nb
from scipy.optimize import brentq
GX, GW = np.polynomial.legendre.leggauss(40)
def table(g, R1, R2, n):
    """gaps g (m,), directions n (m, 2) from body 1 to body 2 -> (m, 6, 6). R2 = inf: a flat wall (its columns are dropped by the caller)"""
    m = len(g); t = np.stack([n[:, 1], -n[:, 0]], 1); Rm = min(R1, R2); Re = R1 if np.isinf(R2) else R1 * R2 / (R1 + R2); a = np.sqrt(2 * Re * g)[:, None]; f = np.arctan(Rm / a); p = GX * f; x = a * np.tan(p); w = GW * f * a / np.cos(p)**2
    s1 = np.sqrt(np.maximum(R1**2 - x * x, 0)); k1 = x * x / (R1 + s1); z, o = 0 * x, 1 + 0 * x
    if np.isinf(R2): y2, k2 = z, z
    else: s2 = np.sqrt(np.maximum(R2**2 - x * x, 0)); y2, k2 = -s2, x * x / (R2 + s2)
    h = (g[:, None] + k1 + k2)[..., None]; psi = lambda y: np.stack([y, -x, -(x * x + y * y) / 2], 2); spd = lambda y: np.stack([o, z, -y], 2)      # speeds (along t, along n, turn), each from its own centre
    A1, A2 = spd(s1), spd(y2); c = lambda a, b: np.concatenate([a, b], 2); D = c(-psi(s1), psi(y2)) - h * c(A1, A2) / 2; e = 12 * w / h[..., 0]**3; D = D - (np.einsum('mx,mxi->mi', e, D) / e.sum(1)[:, None])[:, None]
    S = c(-A1, A2); S[..., [2, 5]] += h / 2; K = np.einsum('mxi,mx,mxj->mij', D, e, D, optimize=True) + np.einsum('mxi,mx,mxj->mij', S, w / h[..., 0], S, optimize=True)      # shear less the turning both share: a pair turning as one feels nothing
    T = np.zeros((m, 6, 6)); T[:, 0, :2] = T[:, 3, 3:5] = t; T[:, 1, :2] = T[:, 4, 3:5] = n; T[:, 2, 2] = T[:, 5, 5] = 1; return np.swapaxes(T, 1, 2) @ K @ T
def pair(c1, R1, c2, R2): r = c2[..., :2] - c1[..., :2]; d = np.sqrt((r * r).sum(-1)); return table(d - R1 - R2, R1, R2, r / d[:, None])
class Law:
    def __init__(s, R, L, walls=True): s.R, s.L, s.n, s.walls = list(R), L, len(R), walls
    def gaps(s, C):
        C = np.asarray(C, float).reshape(-1, s.n, 3); g = [np.hypot(*(C[:, i] - C[:, j])[:, :2].T) - s.R[i] - s.R[j] for i in range(s.n) for j in range(i)]
        return np.stack(g + [v for i in range(s.n) for v in (C[:, i, 0] - s.R[i], s.L[0] - C[:, i, 0] - s.R[i], C[:, i, 1] - s.R[i], s.L[1] - C[:, i, 1] - s.R[i])], 1)
    def __call__(s, C):
        C = np.asarray(C, float); one = C.ndim == 1 or C.shape == (s.n, 3); C = C.reshape(-1, s.n, 3); m = len(C); A = np.zeros((m, 3 * s.n, 3 * s.n))
        for i in range(s.n):
            for j in range(i): k = np.r_[3 * j:3 * j + 3, 3 * i:3 * i + 3]; A[np.ix_(range(m), k, k)] += pair(C[:, j], s.R[j], C[:, i], s.R[i])
            for u, e in (((-1., 0), 0), ((1., 0), s.L[0]), ((0, -1.), 0), ((0, 1.), s.L[1])) if s.walls else ():
                u = np.array(u); k = np.r_[3 * i:3 * i + 3]; A[np.ix_(range(m), k, k)] += table(e - C[:, i, :2] @ u - s.R[i], s.R[i], np.inf, np.tile(u, (m, 1)))[:, :3, :3]
        return A[0] if one else A
def places(n=None):
    """n Gauss places, or (none) many, crowded to both ends"""
    if n: x, w = np.polynomial.legendre.leggauss(n); return (x + 1) / 2, w / 2
    b = np.r_[0, 2.**-np.arange(8, 0, -1)]; b = np.r_[b, 1 - b[-2::-1]]; x, w = np.polynomial.legendre.leggauss(6); return np.concatenate([a + (c - a) * (x + 1) / 2 for a, c in zip(b[:-1], b[1:])]), np.concatenate([(c - a) * w / 2 for a, c in zip(b[:-1], b[1:])])
def swing(R, C0, C1, P=None):
    """mean of R over the straight way C0 -> C1 less R(C1); places may be None (many)"""
    u, w = P or places(); C0, C1 = np.asarray(C0, float), np.asarray(C1, float); return np.einsum('m,mij->ij', w, R(C0[None] + u.reshape(-1, *[1] * C0.ndim) * (C1 - C0)[None])) - R(C1)
GS, WS = np.polynomial.legendre.leggauss(24); GS, WS = (GS + 1) / 2, WS / 2
def pairway(g0, g1, R1, R2, n):
    """mean of the table while the gap runs evenly from g0 to g1; n: the mean direction (not a unit vector)"""
    L = np.log(g1 / g0); g = g0 * np.exp(L * GS); w = WS * np.exp(L * GS) * (L / np.expm1(L) if abs(L) > 1e-12 else 1.); return np.einsum('m,mij->ij', w, table(g, R1, R2, np.tile(n, (len(g), 1))))
def waynodes(g0, g1, v0, dt, rev=False):
    """R11CAT: gaps and TIME weights (sum 1) on the film's own way: rate = v0 + b (g^-.5 - g0^-.5), b the one number that brings g0 to g1 in dt. A start rate that points away from the end gap is taken as a tiny one towards it. rev: a planted fault, the way that lingers at the other end"""
    if abs(g1 - g0) < 1e-9 * g0: return np.array([g0]), np.ones(1)
    if rev: g0, g1, v0 = g1, g0, -v0
    D = g1**-.5 - g0**-.5; sg = np.sign(g1 - g0); v = sg * max(sg * v0, 1e-12 * abs(g1 - g0) / dt); X, W = np.polynomial.legendre.leggauss(12); X = (1 + X) / 2; W = W / 2
    y0, y1 = g0**-.5, g1**-.5; K = int(abs(np.log(y1 / y0)) / .4) + 2; yb = np.geomspace(y0, y1, K)                                # panels: even in log g, and even in the log of the rate, crowded to both ends
    def nodes(L):                                                                # L = log(end rate / start rate)
        if abs(L) < 1e-8: d = np.diff(yb); y = (yb[:-1, None] + d[:, None] * X).ravel(); return y**-2, -2 / v * (d[:, None] * W).ravel() * y**-3
        A = abs(L); be = np.expm1(L); e = [0.]; h = 1.
        while e[-1] < A / 2: e.append(min(e[-1] + h, A / 2)); h *= 1.6
        e = np.array(e); f = np.clip(abs(np.log1p(np.maximum(be * (yb[1:-1] - y0) / D, -1 + 1e-16))), 0, A); e = np.unique(np.r_[e, A - e, f]); d = np.diff(e); l = (e[:-1, None] + d[:, None] * X).ravel(); w = (d[:, None] * W).ravel()
        r = np.expm1(-l) / np.expm1(-A) if L < 0 else np.exp(l - A) * np.expm1(-l) / np.expm1(-A); y = y0 + D * r; return y**-2, -2 * D / v * w / abs(be) * y**-3
    T = lambda L: nodes(L)[1].sum() - dt; lo, hi = -1., 1.
    while T(lo) < 0: lo *= 3
    while T(hi) > 0 and hi < 600: hi = min(hi * 3, 600.)
    g, w = nodes(brentq(T, lo, hi, xtol=1e-13, rtol=1e-14) if T(hi) < 0 else hi); return g, w / w.sum()
@nb.njit(cache=True)
def run(z0, v0, b, f, dt, tol, G, W):
    """z = log g: z' = exp(-z)(v0 + b (exp(-z/2) - exp(-z0/2)) + f t), a linearly implicit rule of order 2 with its own step; G, W: middle gaps and lengths"""
    d = 1/(2+2**.5); e32 = 6+2**.5; p0 = np.exp(-z0/2); t = 0.; z = z0; h = dt*1e-6; n = 0
    F = lambda t, z: np.exp(-z)*(v0+b*(np.exp(-z/2)-p0)+f*t)
    while t < dt*(1-1e-14):
        h = min(h, dt-t); F0 = F(t, z); J = -F0-b/2*np.exp(-1.5*z); S = np.exp(-z)*f; w = 1-h*d*J
        if w <= 0: h /= 4; continue
        k1 = (F0+h*d*S)/w; F1 = F(t+h/2, z+h*k1/2); k2 = (F1-k1)/w+k1; y = z+h*k2; F2 = F(t+h, y); k3 = (F2-e32*(k2-F1)-2*(k1-F0)+h*d*S)/w; e = abs(h/6*(k1-2*k2+k3))
        if e <= tol:
            if n >= len(G): return z, -1
            G[n] = np.exp((z+y)/2+h*(F0-F2)/8); W[n] = h; n += 1; t += h; z = y
        h *= min(4., max(.1, .8*(tol/max(e, 1e-300))**(1/3)))
    return z, n
_G, _W = np.zeros(200000), np.zeros(200000)
def pushway(g0, g1, v0, dt, b, tol=1e-9):
    """nodes and weights of the way rate = v0 + b (g^-.5 - g0^-.5) + f t, f fitted so that g(dt) = g1"""
    if g0 == g1 and v0 == 0: return np.array([g0]), np.ones(1)
    z0, z1 = np.log(g0), np.log(g1); end = lambda f: run(z0, v0, b, f, dt, tol, _G, _W)[0]-z1
    f0 = (-(v0+b*(g1**-.5-g0**-.5)))/dt; s = max(abs(f0), abs(v0)/dt, g0/dt**2)*1e-2+1e-12; lo = hi = f0
    if end(f0) > 0:
        while end(lo) > 0: lo -= s; s *= 3
    else:
        while end(hi) < 0: hi += s; s *= 3
    f = brentq(end, lo, hi, xtol=1e-13*max(abs(lo), abs(hi), 1e-9), rtol=1e-13) if hi > lo else lo
    n = run(z0, v0, b, f, dt, tol, _G, _W)[1]; return _G[:n].copy(), _W[:n]/_W[:n].sum()

def timeway(g0, g1, R1, R2, n, v0, dt, rev, b=None):
    """mean of the table's sliding and turning part over the TIME the film's way spends at each gap; its squeezing part over the gap, evenly (pairway). The two don't mix between discs (mirror)"""
    A = pairway(g0, g1, R1, R2, n); g, w = waynodes(g0, g1, v0, dt, rev) if b is None else pushway(g0, g1, v0, dt, b); h = n / np.hypot(*n)
    Q = np.zeros((6, 6)); Q[:2, :2] = Q[3:5, 3:5] = np.outer(h, h); P = np.eye(6) - Q; C = np.einsum('m,mij->ij', w, table(g, R1, R2, np.tile(n, (len(g), 1)))); return Q @ A @ Q + P @ C @ P
def swg(R, C0, C1, fault=None, V0=None, dt=None, rev=False, iv=None, mu=1.):
    """V0: the bodies' speeds at the start: the film's way. iv: one over each body's mass with the water it displaces (nought for a told one): the way with the fitted push"""
    st = lambda Re, i: 6 * np.pi * 2**.5 * mu * Re**1.5 * i
    """the same difference by pairs: every pair's gap runs evenly from start to end, its direction is the mean one: n . way = g1 - g0 exactly"""
    C0, C1 = np.asarray(C0, float), np.asarray(C1, float); A = np.zeros((3 * R.n, 3 * R.n))
    for i in range(R.n):
        for j in range(i):
            r0, r1 = (C[i, :2] - C[j, :2] for C in (C0, C1)); d0, d1 = np.hypot(*r0), np.hypot(*r1); s = R.R[i] + R.R[j]; k = np.r_[3 * j:3 * j + 3, 3 * i:3 * i + 3]; n = r1 / d1 if fault == 'end' else (r0 + r1) / (d0 + d1); A[np.ix_(k, k)] += pairway(d0 - s, d1 - s, R.R[j], R.R[i], n) if V0 is None else timeway(d0 - s, d1 - s, R.R[j], R.R[i], n, r0 @ (V0[i, :2] - V0[j, :2]) / d0, dt, rev, st(R.R[i] * R.R[j] / s, iv[i] + iv[j]) if iv is not None else None)
        for u, e in (((-1., 0), 0), ((1., 0), R.L[0]), ((0, -1.), 0), ((0, 1.), R.L[1])) if R.walls else (): u = np.array(u); k = np.r_[3 * i:3 * i + 3]; a = (e - C0[i, :2] @ u - R.R[i], e - C1[i, :2] @ u - R.R[i], R.R[i], np.inf, u); A[np.ix_(k, k)] += (pairway(*a) if V0 is None else timeway(*a, -u @ V0[i, :2], dt, rev, st(R.R[i], iv[i]) if iv is not None else None))[:3, :3]
    return A - R(C1)
if __name__ == '__main__':                      # checks: known powers; a pair that travels or turns as one body feels nothing; symmetric
    for g in (1e-2, 1e-4): R = table(np.array([g]), 1., np.inf, np.array([[0, -1.]]))[0]; print(g, 'press', R[1, 1] / (12 * 2**1.5 * np.pi / 8 * g**-1.5), 'slide', R[0, 0] * g**.5 / (2**.5 * np.pi), 'slide by turning', R[0, 2] * g**.5)
    c = np.array([[[0, 0, 0], [1., 1.1, 0]]]); L2 = pair(c[:, 0], .8, c[:, 1], .68)[0]; q = np.array([.3, .7, 0, .3, .7, 0]); r = np.array([0, 0, 1, -1.1, 1., 1]); print('travel', q @ L2 @ q, 'as one', r @ L2 @ r, 'largest', L2.max(), abs(L2 - L2.T).max())
    L = Law([.8, .68], (4, 4)); a = np.array([[1.2, 1.2, 0], [2.4, 2.4, 0]]); b = a + [[1e-3, 0, 0], [-.1, -.1, .1]]; print('two ways of the mean, head on', abs(swg(L, a, b) - swing(L, a, b)).max(), abs(swing(L, a, b)).max(), 'gaps', L.gaps(a).min(), L.gaps(b).min())
