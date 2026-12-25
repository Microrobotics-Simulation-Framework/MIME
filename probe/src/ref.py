"""Reference: steady plane flow (mu 1) between discs in a round container, by complex potentials u = f(z) - z conj(f'(z)) - conj(g(z)), least squares on the boundary.
Each disc: one point force and one couple at its centre, powers about its centre, and powers about the image of every near neighbour inside it (so narrow gaps converge fast).  Container: powers of z / RC, and about the images outside.
The answer's own error: the largest boundary miss, and the change when the numbers of terms and points grow."""
import numpy as np
COND = 1e-11
def image(c, R, b, r, inside):
    """limit point inside the disc (c, R) of the pencil of the circles (c, R) and (b, r)"""
    d = abs(b - c); e = (b - c) / d
    # the two points inverse in both circles: x on the axis from c with x x' = R^2, (x - d)(x' - d) = r^2
    s = (R * R + d * d - r * r) / d; q = np.sqrt(max(s * s / 4 - R * R, 0)); x = s / 2 - q if inside else s / 2 + q
    return c + x * e
def solve(discs, RC, V, nc=24, ni=16, near=.6, np_=1.2, ratio=1.6):
    """panels are made finer until there are at least ratio times as many equations as unknowns; the miss is read at OTHER points than the ones fitted"""
    while True:
        F, e, s = _solve(discs, RC, V, nc, ni, near, np_, ratio)
        if F is not None: return F, e, s
        np_ *= .7
def _solve(discs, RC, V, nc, ni, near, np_, ratio):
    """discs: [(x, y, r)], V: list of motions, each a list of (ux, uy, om) a disc.  -> forces on the fluid's boundary discs F[m, d, 3] exerted BY the fluid, miss"""
    C = [complex(x, y) for x, y, _ in discs]; R = [r for *_, r in discs]; N = len(C); P, W, D = [], [], []
    cen = []                                                                                     # (centre, scale, terms, outer)
    for i in range(N):
        cen.append((C[i], R[i], nc, 0, None))
        for j in range(N):
            if j == i: continue
            g = abs(C[i] - C[j]) - R[i] - R[j]
            if g < near * min(R[i], 8 * R[j]) and R[j] < 4 * R[i] or (R[i] > 4 * R[j] and g < 4 * R[j]):
                a = image(C[i], R[i], C[j], R[j], True); cen.append((a, R[i] - abs(a - C[i]), ni, 0, C[i]))
    cen.append((0j, RC, nc + 16, 1, None))
    for i in range(N):
        g = RC - abs(C[i]) - R[i]
        if g < 1.: a = image(0j, RC, C[i], R[i], False); cen.append((a, abs(a) - RC, ni, 0, 'out'))
    # boundary points: panels graded by the distance to the other circles
    def pts(c, r, others):
        t = np.linspace(0, 2 * np.pi, 17); t = list(zip(t[:-1], t[1:])); o = []; x, w = np.polynomial.legendre.leggauss(8); y = np.linspace(-.97, .97, 5)
        while t:
            a, b = t.pop(); z = c + r * np.exp(1j * np.linspace(a, b, 5)); d = min([abs(abs(z - q) - s).min() for q, s in others] + [9e9])
            if r * (b - a) > np_ * .5 * d: t += [(a, .5 * (a + b)), (.5 * (a + b), b)]
            else: o.append((a, b))
        o = np.array(sorted(o)); th = (o.mean(1)[:, None] + .5 * np.diff(o, axis=1) * x).ravel(); q = (o.mean(1)[:, None] + .5 * np.diff(o, axis=1) * y).ravel(); return np.r_[c + r * np.exp(1j * th), c + r * np.exp(1j * q)], np.r_[(.5 * np.diff(o, axis=1) * w * r).ravel(), np.zeros(len(q))]
    for i in range(N): z, w = pts(C[i], R[i], [(C[j], R[j]) for j in range(N) if j != i] + [(0j, RC)]); P.append(z); W.append(w); D.append(np.full(len(z), i))
    z, w = pts(0j, RC, list(zip(C, R))); P.append(z); W.append(w); D.append(np.full(len(z), -1)); z, w, d = map(np.concatenate, (P, W, D)); cols = []
    if 2 * (w > 0).sum() < ratio * (3 * N + sum(4 * c[2] for c in cen)): return None, 0, 0
    def add(f, fp, g):                                                                           # a real coefficient times (f, g) and times i (f, g)
        u = f - z * np.conj(fp) - np.conj(g); cols.append(u)
    for i in range(N):                                                                          # point force: f = -F/(8 pi) log(z-c), g = conj(F)/(8 pi) log(z-c) - F conj(c).. so that u is single valued
        e = z - C[i]
        for F in (1, 1j): L = np.log(abs(e)); q = F * L; cols.append(-2 * q + e * np.conj(F / e) + 0)     # = -(2 F log|e| - e conj(F)/conj(e)); force strength 1 below
        cols.append(1j * R[i] / np.conj(e))
    for c, s, n, outer, own in cen:
        for k in range(0 if outer else 1, n + 1):
            e = (z - c) / s
            if outer: h, hp = e ** k, k * e ** max(k - 1, 0) / s
            else: h, hp = e ** -k, -k * e ** (-k - 1) / s
            zc = z - c
            for I in (1, 1j):
                cols.append((I * h - zc * np.conj(I * hp)) * (1 / max(k, 1)))                     # f about the own centre
                if k == 1 and own is None and not outer: continue                                 # a net source or a second couple
                cols.append(-np.conj(I * (h - s / (z - own) if k == 1 and isinstance(own, complex) else h)))
    A = np.stack(cols, 1); sw = np.sqrt(w); M = np.concatenate([A.real * sw[:, None], A.imag * sw[:, None]]); M = M[np.r_[w > 0, w > 0]]; sc = np.sqrt((M * M).sum(0)); sc = np.where(sc > 1e-13, 1 / np.maximum(sc, 1e-13), 0); M = M * sc; B = []
    for m in V: ub = np.zeros(len(z), complex); [ub.__setitem__(d == i, complex(*m[i][:2]) + 1j * m[i][2] * (z[d == i] - C[i])) for i in range(N)]; B.append(ub)
    B = np.stack(B, 1); q = np.concatenate([B.real * sw[:, None], B.imag * sw[:, None]]); q = q[np.r_[w > 0, w > 0]]; from scipy.linalg import lstsq
    x = lstsq(M, q, cond=COND, lapack_driver='gelsy')[0]; x = x * sc[:, None]; r = (A @ x - B)[w == 0]; F = np.zeros((len(V), N, 3))
    for i in range(N): F[:, i, :2] = -8 * np.pi * x[3 * i:3 * i + 2].T; F[:, i, 2] = -4 * np.pi * R[i] * x[3 * i + 2]
    return F, float(abs(r).max()), ((w > 0).sum() * 2, A.shape[1])
if __name__ == '__main__':
    import field as fl, time
    # checks: disc in the centre of a round container (exact), and two circles
    a, b = 1., 4.; l = np.log(b / a); F, e, s = solve([(0., 0., 1.)], 4., [[(1, 0, 0)], [(0, 0, 1)]]); print('concentric', F[0, 0, 0], -4 * np.pi / (l - (b * b - a * a) / (b * b + a * a)), F[1, 0, 2], -4 * np.pi / (1 / a ** 2 - 1 / b ** 2), e, s)
    for n in (10, 20):
        S = fl.field(1, n)
        for k in ((20, 14, 3.), (28, 20, 2.)):
            t = time.time(); D = [(.13, 0., 1.)] + S; F, e, s = solve(D, 4., [[(1, 0, 0)] + [(0, 0, 0)] * n, [(0, 1, 0)] + [(0, 0, 0)] * n], *k[:2], np_=k[2]); print(n, k, F[:, 0], F[0, 1], e, s, round(time.time() - t, 1), flush=True)
