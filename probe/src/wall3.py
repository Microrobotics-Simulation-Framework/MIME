"""wall functions of the surfaces and the lifts and weight built from them, each with first and second derivatives: v, x, y, z, xx, yy, zz, xy, yz, zx"""
import numpy as np, numba as nb
jit = nb.njit(cache=True, error_model='numpy')
P1 = np.array([0, 1, 2, 0, 1, 2]); P2 = np.array([0, 1, 2, 1, 2, 0])


@jit
def mul(a, b):
    o = np.empty(10); o[0] = a[0] * b[0]
    for i in range(3): o[1 + i] = a[1 + i] * b[0] + a[0] * b[1 + i]
    for m in range(6): i, j = P1[m], P2[m]; o[4 + m] = a[4 + m] * b[0] + a[0] * b[4 + m] + a[1 + i] * b[1 + j] + a[1 + j] * b[1 + i]
    return o


@jit
def fun(f, f1, f2, a):
    o = np.empty(10); o[0] = f
    for i in range(3): o[1 + i] = f1 * a[1 + i]
    for m in range(6): o[4 + m] = f1 * a[4 + m] + f2 * a[1 + P1[m]] * a[1 + P2[m]]
    return o


@jit
def inv(a): u = 1 / a[0]; return fun(u, -u * u, 2 * u**3, a)
@jit
def root(a): r = np.sqrt(a[0]); return fun(r, .5 / r, -.25 / r**3, a)
@jit
def mhalf(a): r = 1 / np.sqrt(a[0]); return fun(r, -.5 * r**3, .75 * r**5, a)
@jit
def atan(a): x = a[0]; d = 1 / (1 + x * x); return fun(np.arctan(x), d, -2 * x * d * d, a)


@jit
def hat(a):
    """atan(x) / x"""
    x = a[0]
    if abs(x) < .03:
        y = x * x; f = 1 - y / 3 + y**2 / 5 - y**3 / 7 + y**4 / 9; f1 = x * (-2 / 3 + 4 * y / 5 - 6 * y**2 / 7 + 8 * y**3 / 9); f2 = -2 / 3 + 12 * y / 5 - 30 * y**2 / 7 + 56 * y**3 / 9
    else:
        d = 1 / (1 + x * x); t = np.arctan(x); f = t / x; f1 = (d - f) / x; f2 = (-2 * x * d * d - 2 * f1) / x
    return fun(f, f1, f2, a)


@jit
def half(x, y, d2):
    """one half of a corner's share: arctan(y / a) / (a (a + x)) + arctan(d^2 c) / d^2, a^2 = x^2 + d^2, c = y / ((a + x)(x a + y^2))"""
    a = root(mul(x, x) + d2); s = a + x; ia = inv(a); is_ = inv(s)
    t = mul(atan(mul(y, ia)), mul(ia, is_)); q = mul(x, a) + mul(y, y); q[0] += 1e-300; c = mul(mul(y, is_), inv(q))
    return t + mul(c, hat(mul(d2, c)))


@jit
def box(y, hs):
    """(1 / pi) x the integral of 1 / r^4 over the surface of a box, in its own axes"""
    S = np.zeros(10); co = np.zeros((3, 2, 10)); sg = np.zeros((3, 2))
    for i in range(3):
        for e in range(2):                                      # corner minus point
            v = (2 * e - 1) * hs[i] - y[i]; s = 1. if v >= 0 else -1.; sg[i, e] = s; co[i, e, 0] = abs(v); co[i, e, 1 + i] = -s
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        for e in range(2):
            d = co[k, e]; d2 = mul(d, d)
            if abs(y[a]) < hs[a] and abs(y[b]) < hs[b]: S += inv(d2)
            for i in range(2):
                for j in range(2): S -= (2 * i - 1) * (2 * j - 1) * sg[a, i] * sg[b, j] / (2 * np.pi) * (half(co[a, i], co[b, j], d2) + half(co[b, j], co[a, i], d2))
    return S


@jit
def turn(a, R):
    """from the axes of the columns of R to space"""
    o = np.empty(10); o[0] = a[0]; H = np.empty((3, 3))
    for m in range(6): H[P1[m], P2[m]] = H[P2[m], P1[m]] = a[4 + m]
    g = R @ a[1:4].copy(); H = R @ H @ R.T; o[1:4] = g
    for m in range(6): o[4 + m] = H[P1[m], P2[m]]
    return o


@jit
def part(x, p):
    """1 / w^2 of a surface; p: kind, owner, data[18]"""
    k = int(p[0]); J = np.zeros((3, 10))
    if k == 3:                                                  # ball seen from inside: the integral itself, w = (R^2 - D^2) / 2R
        s = np.zeros(10); r = p[5]
        for i in range(3): u = x[i] - p[2 + i]; s[0] -= u * u; s[1 + i] = -2 * u; s[4 + i] = -2
        s[0] += r * r; s /= 2 * r
    elif k == 1:                                                # ellipsoid: f / |grad f| with f = |y / a|^2 - 1
        R = p[8:17].copy().reshape(3, 3); y = R.T @ (x - p[2:5]); f = np.zeros(10); g = np.zeros(10); f[0] = -1
        for i in range(3):
            c = 1 / p[5 + i]**2; f[0] += c * y[i]**2; f[1 + i] = 2 * c * y[i]; f[4 + i] = 2 * c; g[0] += 4 * c * c * y[i]**2; g[1 + i] = 8 * c * c * y[i]; g[4 + i] = 8 * c * c
        s = turn(mul(f, mhalf(g)), R)
    elif k == 2:                                                # box
        R = p[8:17].copy().reshape(3, 3); return turn(box(R.T @ (x - p[2:5]), p[5:8]), R)
    else:                                                       # capsule: the distance
        a = p[2:5]; t = p[8:11]; z = ((x - a) * t).sum(); inn = 0 < z < p[6]; z = min(max(z, 0.), p[6]); q = np.zeros(10)
        for i in range(3): u = x[i] - a[i] - z * t[i]; q[0] += u * u; q[1 + i] = 2 * u
        for m in range(6): i, j = P1[m], P2[m]; q[4 + m] = 2 * ((i == j) - (t[i] * t[j] if inn else 0.))
        s = root(q); s[0] -= p[5]
    s[0] = max(s[0], 1e-15); return inv(mul(s, s))


@jit
def jets(X, S, nb_):
    """X: points; S: surfaces, owner nb_ for the cavity. returns weight W (n, 10) and lifts B (n, nb_, 10)"""
    n = len(X); m = nb_ + 1; oW = np.empty((n, 10)); oB = np.empty((n, nb_, 10)); w = np.empty((m, 10)); P = np.empty((m, 10))
    for a in range(n):
        s = np.zeros((m, 10))
        for p in S: s[int(p[1])] += part(X[a], p)
        for b in range(m): w[b] = mhalf(s[b])
        T = np.zeros(10); pr = np.zeros(10)
        for b in range(m):
            q = np.zeros(10); q[0] = 1.
            for k in range(m):
                if k != b: q = mul(q, w[k])
                if k < b: pr += inv(w[k] + w[b])
            P[b] = q; T += q
        D = inv(T); wt = mul(mul(P[0], w[0]), D); oW[a] = mul(mul(wt, wt), pr)
        for b in range(nb_): q = mul(P[b], D); v = q[0]; oB[a, b] = fun(v * v * (3 - 2 * v), 6 * v * (1 - v), 6 - 12 * v, q)
    return oW, oB


def table(rig, shrink=0.):
    """plain numbers of a rig's surfaces; shrink: every body drawn that share of its size smaller (a planted leak)"""
    S = np.zeros((len(rig.parts) + 1, 18)); f = 1 - shrink
    for i, p in enumerate(rig.parts):
        q = S[i]; q[1] = rig.owner[i]; n = type(p).__name__
        if n == 'Ellipsoid': q[0] = 1; q[2:5] = p.c; q[5:8] = p.r * f; q[8:17] = p.R.ravel()
        elif n == 'Box': q[0] = 2; q[2:5] = p.c; q[5:8] = p.hs * f; q[8:17] = p.R.ravel()
        else: q[0] = 0; q[2:5] = p.p0; q[5] = p.rad * f; q[6] = p.len; q[8:11] = p.t
    c = rig.cavity; assert type(c).__name__ == 'Ellipsoid' and c.ball
    S[-1, :6] = 3, rig.nb, *c.c, c.r[0]; return S


if __name__ == '__main__':
    r = np.random.default_rng(0); Q = np.linalg.qr(r.normal(size=(3, 3)))[0]; S = np.zeros((4, 18)); S[0, :8] = 2, 0, .2, .1, 0, 1.1, .7, .3; S[0, 8:17] = Q.ravel(); S[1, :8] = 1, 1, 3, 0, 0, 1, .6, .5; S[1, 8:17] = Q.ravel(); S[2, :7] = 0, 1, 0, 3, 0, .5, 1.5; S[2, 8:11] = Q[:, 0]; S[3, :6] = 3, 2, 0, 0, 0, 7
    X = r.uniform(-3, 3, (4000, 3)); y = (X - S[0, 2:5]) @ Q; X = X[(abs(y) - S[0, 5:8]).max(1) > 0]; y = (X - S[0, 2:5]) @ Q
    g, wg = np.polynomial.legendre.leggauss(60); v = np.zeros(len(X)); h = S[0, 5:8]
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        for e in (-1, 1): v += h[a] * h[b] * np.einsum('i,j,nij->n', wg, wg, ((y[:, k] - e * h[k])[:, None, None]**2 + (y[:, a, None, None] - h[a] * g[:, None])**2 + (y[:, b, None, None] - h[b] * g)**2)**-2.)
    B = np.array([part(x, S[0]) for x in X]); print('box against 60 points a face side: quantiles', np.quantile(abs(B[:, 0] * np.pi / v - 1), [.5, .8, .9]))
    e = 1e-5
    for nm, F in [('part %d' % i, lambda Z, i=i: np.array([part(z, S[i]) for z in Z])) for i in range(4)] + [('W', lambda Z: jets(Z, S, 2)[0]), ('B', lambda Z: jets(Z, S, 2)[1][:, 0])]:
        A = F(X); sc = abs(A).max(1); D = [(F(X + e * np.eye(3)[i]) - F(X - e * np.eye(3)[i])) / (2 * e) for i in range(3)]
        print(nm, 'derivatives', [float(np.quantile(abs(A[:, 1 + i] - D[i][:, 0]) / sc, .9)) for i in range(3)], [float(np.quantile(abs(A[:, 4 + m] - D[P1[m]][:, 1 + P2[m]]) / sc, .9)) for m in range(6)])
    Z = X[:5].copy(); u = (Z - S[0, 2:5]) @ Q; u[:, 0] = 3 * h[0]; u[:, 1] = h[1] + np.array([1e-1, 1e-3, 1e-5, 1e-7, 1e-9]); u[:, 2] = .1; print('beside the plane of a face', [part(S[0, 2:5] + Q @ q, S[0])[[0, 5]].tolist() for q in u])
