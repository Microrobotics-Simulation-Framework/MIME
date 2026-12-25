"""One block of overlapping flat-topped cells round a flat wall and a square plate: curl of a vector potential, energy matrix, exact box cuts.
Taylor algebra in three variables (normalised coefficients), order 3 for the wall potentials, order 2 for the functions."""
import itertools, math
import numpy as np

EX = [e for o in range(4) for e in itertools.product(range(o, -1, -1), repeat=3) if sum(e) == o]
IX = {e: i for i, e in enumerate(EX)}
PAIR = [[(i, j) for i in range(20) for j in range(20) if tuple(map(sum, zip(EX[i], EX[j]))) == EX[k]] for k in range(20)]


def mul(a, b, n=20):
    c = np.zeros((n,) + np.broadcast_shapes(a.shape[1:], b.shape[1:]))
    for k in range(n):
        for i, j in PAIR[k]: c[k] += a[i] * b[j]
    return c


def comp(a, d, n=20):
    """f(a) from the list d of f^(m)(a0) / m!"""
    e = a[:n].copy(); e[0] = 0; r = d[1] * e; r[0] = r[0] + d[0]; p = e
    for q in d[2:]: p = mul(p, e, n); r = r + q * p
    return r


def rec(a, n=20):
    i = 1 / a[0]; return comp(a, [i, -i * i, i ** 3, -i ** 4][:4 if n == 20 else 3], n)


def root(a):
    s = np.sqrt(a[0]); return comp(a, [s, .5 / s, -.125 / s ** 3, .0625 / s ** 5])


def atan(a):
    q = a[0]; w = 1 / (1 + q * q); return comp(a, [np.arctan(q), w, -q * w * w, (3 * q * q - 1) / 3 * w ** 3])


def lin(X, d, p, sg=1.):
    r = np.zeros((20, len(X))); r[0] = sg * (X[:, d] - p); r[1 + d] = sg; return r


def grad(a):
    out = []
    for d in range(3):
        g = np.zeros((10,) + a.shape[1:])
        for k in range(10):
            e = list(EX[k]); e[d] += 1; g[k] = e[d] * a[IX[tuple(e)]]
        out.append(g)
    return out


def rect(X, d, p, lo, hi):
    """(1 / 2 pi) integral over a flat rectangle of 1 / distance^3 = 1 / distance near it."""
    u, v = (d + 1) % 3, (d + 2) % 3; z = lin(X, d, p); z[0] = np.where(abs(z[0]) < 1e-12, 1e-12, z[0]); z2 = mul(z, z); out = np.zeros_like(z); K = np.zeros(len(X)); iz = rec(z)
    for su, a in ((1, hi[u]), (-1, lo[u])):
        x = lin(X, u, a, -1.); x2 = mul(x, x)
        for sv, b in ((1, hi[v]), (-1, lo[v])):
            y = lin(X, v, b, -1.); c = mul(mul(x, y), rec(root(x2 + mul(y, y) + z2))); far = abs(c[0]) >= abs(z[0]); s = su * sv; f = np.zeros_like(z)
            c0 = np.where(far, c[0], 1.); ca = c.copy(); ca[0] = c0; q = mul(z, rec(ca)); t = np.where(far, q[0], 0.)   # atan(z / c) / z = g(z / c) / c, g(t) = atan(t) / t
            m = abs(t) < .05; t1 = np.where(m, .5, t); A = np.arctan(t1); w = 1 / (1 + t1 * t1); p1, p2, p3 = w, -t1 * w * w, (3 * t1 * t1 - 1) / 3 * w ** 3
            g0 = A / t1; g1 = (p1 - g0) / t1; g2 = (p2 - g1) / t1; g3 = (p3 - g2) / t1
            S = [np.zeros_like(t) for _ in range(4)]
            for k in range(10):
                for r in range(4):
                    if 2 * k >= r: S[r] += (-1.) ** k / (2 * k + 1) * math.comb(2 * k, r) * t ** (2 * k - r)
            G = comp(q, [np.where(m, S[0], g0), np.where(m, S[1], g1), np.where(m, S[2], g2), np.where(m, S[3], g3)])
            f = np.where(far, -mul(G, rec(ca)), mul(atan(mul(c, iz)), iz)); K += s * np.where(far, np.sign(c[0]) * np.sign(z[0]), 0.); out += s * f
    return (out + K * (np.pi / 2) * iz) / (2 * np.pi)


class Scene:
    def __init__(s, gap, room=((-2., -2., 0.), (10., 10., 8.)), plate=((3., 3.), (5., 5.), .5)):
        s.g = gap; s.r0, s.r1 = map(np.array, room); (a, b), (c, d), t = plate; s.a = np.array([a, b, gap]); s.b = np.array([c, d, gap + t]); s.c = (s.a + s.b) / 2

    def pot(s, X):
        w = sum(rec(lin(X, d, s.r0[d])) + rec(lin(X, d, s.r1[d], -1.)) for d in range(3)); return w, sum(rect(X, d, p, s.a, s.b) for d in range(3) for p in (s.a[d], s.b[d]))

    def wet(s, m): return bool((m > s.r0).all() and (m < s.r1).all() and not ((m > s.a).all() and (m < s.b).all()))

    def vol(s, lo, hi):
        f = lambda a, b: np.prod(np.maximum(np.minimum(hi, b) - np.maximum(lo, a), 0)); return f(s.r0, s.r1) - f(s.a, s.b)

    def boxes(s, lo, hi, beta, eps):
        """wet boxes of [lo, hi]: cut at the walls' planes, halved towards edges (in the two directions across) and corners (along)."""
        iv = []
        for d in range(3):
            br = sorted({lo[d], hi[d]} | {float(p) for p in (s.r0[d], s.r1[d], s.a[d], s.b[d]) if lo[d] < p < hi[d]}); iv.append(list(zip(br[:-1], br[1:])))
        st = [np.array(b) for b in itertools.product(*iv) if s.wet(np.array([(p + q) / 2 for p, q in b]))]; out = []; P = np.stack([s.a, s.b], 1); e0 = eps * min(s.g, .5)
        while st:
            b = st.pop(); L = b[:, 1] - b[:, 0]; D = np.maximum(np.maximum(P - b[:, 1:], b[:, :1] - P), 0); want = np.full(3, np.inf)   # D[d, side]: distance in d from the box to that plane
            for u in range(3):
                v, w = (u + 1) % 3, (u + 2) % 3; al = max(P[u, 0] - b[u, 1], b[u, 0] - P[u, 1], 0)
                for i in range(2):
                    for j in range(2):
                        t = max(np.sqrt(D[v, i] ** 2 + D[w, j] ** 2 + al ** 2), e0); want[v] = min(want[v], t); want[w] = min(want[w], t)
                        for k in range(2): want[u] = min(want[u], max(np.sqrt(D[u, k] ** 2 + D[v, i] ** 2 + D[w, j] ** 2), e0))
            z = max(b[2, 0], 0); r = L / (beta * want); d = int(np.argmax(r))
            if r[d] > 1: m = b[d].mean(); p, q = b.copy(), b.copy(); p[d, 1] = m; q[d, 0] = m; st += [p, q]
            else: out.append(b)
        return out


NAMES = ['1', 'Gx', 'Gy', 'Gz', 'z', 'zGx', 'zGy', 'zGz', 'T', 'TGx', 'TGy', 'TGz', 'i', 'zi']


def local(sc, X, win=None):
    """lifts (10, 3 potential components, 3 motions, n) and gap factors with the square weight (10, 14, n), and the weight itself."""
    w, p = sc.pot(X); tot = w + p; it = rec(tot); sp, sw = mul(p, it), mul(w, it); G = rec(mul(mul(p, sw), np.array([1.] + [0] * 19)[:, None])); r = rec(p); n = [q for q in grad(r)]
    H = mul(mul(sp, sp, 10), 3 * np.eye(10)[0][:, None] - 2 * sp[:10], 10); L = np.zeros((10, 3, 3, len(X))); x = [lin(X, d, sc.c[d])[:10] for d in range(3)]; R = sum(mul(q, q, 10) for q in x)
    L[:, 0, 0], L[:, 1, 0] = -.5 * mul(H, x[1], 10), .5 * mul(H, x[0], 10)            # speed along 3: a = (-y, x, 0) / 2
    L[:, 1, 1], L[:, 2, 1] = -.5 * mul(H, x[2], 10), .5 * mul(H, x[1], 10)            # speed along 1: a = (0, -z, y) / 2
    L[:, 1, 2] = -.5 * mul(H, R, 10)                                                    # turn about 2
    b = mul(sp, sw, 10); B = mul(b, b, 10); gg = sum(mul(q, q, 10) for q in grad(G)); q1 = gg.copy(); q1[0] += 1; T = mul(gg, rec(q1, 10), 10); z = sp[:10] - sw[:10]; g = G[:10]
    one = np.zeros((10, len(X))); one[0] = 1; Gn = [mul(g, q, 10) for q in n]; ig = rec(g, 10)
    F = [one] + Gn + [z] + [mul(z, q, 10) for q in Gn] + [T] + [mul(T, q, 10) for q in Gn] + [ig, mul(z, ig, 10)]
    s2 = mul(sp, sp); s3 = mul(s2, sp); s4 = mul(s2, s2); V = np.stack(grad(3 * s2 - 2 * s3) + grad(3 * s2 - 6 * s3 + 3 * s4), 1)
    c = one
    if win:                       # smooth window in the sum of the two distances
        a, b = win; u = np.clip((g[0] - a) / (b - a), 0, 1); i = (u > 0) & (u < 1); c = comp(g, [1 - 3 * u ** 2 + 2 * u ** 3, (-6 * u + 6 * u ** 2) / (b - a) * i, (-3 + 6 * u) / (b - a) ** 2 * i], 10); V = mul(V, c[:, None], 10)
    return L, np.stack(F + [c], 1), B, V


def bump(x, c, h):
    """one-dimensional weight of the cell with centre c: 1 on the middle half, 0 beyond 3/4 h; (value, slope, half curvature)."""
    u = (x - c) / h; a = abs(u); t = np.clip((.75 - a) * 2, 0, 1); s = -2 * np.sign(u) / h; i = (a > .25) & (a < .75)
    return 3 * t * t - 2 * t ** 3, (6 * t - 6 * t * t) * s * i, (3 - 6 * t) * 4 / h ** 2 * i


def monos(p): return [e for e in EX if sum(e) <= p]


def strain(H, one=False):
    """rows (6, n, 3 m) of the strain of curl(phi e_k) from second derivatives H (6 normalised coefficients xx xy xz yy yz zz; m; n)."""
    xx, xy, xz, yy, yz, zz = 2 * H[0], H[1], H[2], 2 * H[3], H[4], 2 * H[5]; o = np.zeros_like(xx); r = np.sqrt(2)
    return np.stack([np.concatenate(q) for q in ((o, -r * xz, r * xy), (r * yz, o, -r * xy), (-r * yz, r * xz, o), (xz, -yz, yy - xx), (-xy, xx - zz, yz), (zz - yy, xy, -xz))])


ORD2 = [IX[e] for e in ((2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2))]


def leg(n, C={}):
    if n not in C: x, w = np.polynomial.legendre.leggauss(n); C[n] = (x + 1) / 2, w / 2
    return C[n]


class Block:
    """cells centre + (-w .. w)^3 of the lattice org + h Z^3; deg: polynomial degree of each of the 14 gap factors (-1: absent).
    vec: degrees q of the film functions A = N q grad H and N q grad H2, H = 3 s^2 - 2 s^3, H2' = s (1 - s) (1 - 2 s): speeds grad H x grad(N q), no divergence, zero on every wall."""
    def __init__(s, sc, h, org, at, deg, w=(1, 1, 1), n=6, beta=1., eps=.05, gauge=0., thin=False, win=None, vec=(-1, -1)):
        s.sc, s.h = sc, h; org = np.array(org, float); c0 = np.floor((np.array(at) - org) / h).astype(int); s.c0 = c0
        s.cells = [c for c in itertools.product(*[range(c0[d] - w[d], c0[d] + w[d] + 1) for d in range(3)]) if sc.vol(org + h * (np.array(c) - .25), org + h * (np.array(c) + 1.25)) > 1e-12]; s.cen = s.cells.index(tuple(c0)); s.term = [(f, e) for f in range(len(deg)) for e in monos(deg[f]) if f < 14 or sum(e) == deg[f]] if max(deg) >= 0 else []
        s.vt = [(f, e) for f in range(2) for e in monos(vec[f])] if max(vec) >= 0 else []; s.nv = len(s.vt); s.ns = len(s.term); s.m = 3 * s.ns + s.nv; N = len(s.cells) * s.m; s.K = np.zeros((N, N)); s.b = np.zeros((N, 3)); s.e0 = np.zeros((3, 3)); s.C = np.zeros((N, N)) if gauge else None; s.np = 0; s.pts = {}; s.kink = []
        idx = {c: i for i, c in enumerate(s.cells)}; fs = [f for f, _ in s.term]; ps = sorted({e for _, e in s.term + s.vt}, key=IX.get); pi = [ps.index(e) for _, e in s.term]
        for q in itertools.product(*[range(2 * (c0[d] - w[d]) - 1, 2 * (c0[d] + w[d]) + 2) for d in range(3)]):
            lo = org + h * (np.array(q) / 2 + .25); hi = lo + h / 2; bx = sc.boxes(lo, hi, beta, eps)              # even: flat part of cell q/2, odd: ramp between (q-1)/2 and (q+1)/2
            act = [idx[c] for c in itertools.product(*[(k // 2,) if k % 2 == 0 else (k // 2, k // 2 + 1) for k in q]) if c in idx]
            if not bx: continue
            P, W = [], []
            for c in bx:
                L = c[:, 1] - c[:, 0]; o = [max(3, n - 2 * max(0, int(np.ceil(np.log2(min(sc.g, .5) / v) - .01)))) if thin else n for v in L]; gg = [leg(k) for k in o]
                P.append(np.stack(np.meshgrid(*[c[d, 0] + L[d] * gg[d][0] for d in range(3)], indexing='ij'), -1).reshape(-1, 3)); W.append(np.einsum('i,j,k->ijk', *[L[d] * gg[d][1] for d in range(3)]).ravel())
            P = np.concatenate(P); W = np.concatenate(W); s.np += len(W); s.kink.append((q, len(act), len(bx), len(W)))
            for a in act: s.pts[a] = s.pts.get(a, 0) + len(W)
            col = np.concatenate([np.arange(a * s.m, (a + 1) * s.m) for a in act]); KK = np.zeros((len(col),) * 2); CC = np.zeros_like(KK); bb = np.zeros((len(col), 3)); ch = max(200, min(2000, 1200000 // max(len(col), 1)))
            for i in range(0, len(W), ch):
                X = P[i:i + ch]; r = np.sqrt(W[i:i + ch]); k = len(r); L, F, B, V = local(sc, X, win and (win[0] * h, win[1] * h))
                D0 = sum(strain(np.stack([L[o, c, :, :] for o in ORD2]))[:, [3 * c + j for j in range(3)]] for c in range(3)) * r; D0 = D0.transpose(0, 2, 1).reshape(-1, 3); s.e0 += D0.T @ D0
                if not s.m: continue
                FB = np.stack([mul(F[:, f], B, 10) for f in range(15)], 1); Hs = []; Ps = []; Vs = []
                for a in act:
                    u = [bump(X[:, d], org[d] + h * (s.cells[a][d] + .5), h) for d in range(3)]; N = np.stack([u[0][e[0]] * u[1][e[1]] * u[2][e[2]] for e in EX[:10]]); Y = [lin(X, d, org[d] + h * (s.cells[a][d] + .5))[:10] / h for d in range(3)]; pw = {(0, 0, 0): N}
                    for e in ps:
                        if e not in pw: d = next(d for d in range(3) if e[d]); f = list(e); f[d] -= 1; pw[e] = mul(pw[tuple(f)] if tuple(f) in pw else pw.setdefault(tuple(f), None), Y[d], 10)
                    M = np.stack([pw[e] for e in ps], 1); Hs.append(second(FB, M, fs, pi)); Vs.append([second(V, M, [3 * f + c for f, _ in s.vt], [ps.index(e) for _, e in s.vt]) for c in range(3)])
                    if gauge: Ps.append(second(F, M, fs, pi, True))
                D = np.empty((6 * k, len(col)))
                for j, x in enumerate(Hs):
                    D[:, j * s.m:j * s.m + 3 * s.ns] = (strain(x) * r).transpose(0, 2, 1).reshape(6 * k, 3 * s.ns)
                    if s.nv: D[:, j * s.m + 3 * s.ns:(j + 1) * s.m] = (sum(strain(Vs[j][c])[:, c * s.nv:(c + 1) * s.nv] for c in range(3)) * r).transpose(0, 2, 1).reshape(6 * k, s.nv)
                KK += D.T @ D; bb += D.T @ D0
                if gauge:
                    D = np.empty((3 * k, len(col))); g1 = [B[1 + d] for d in range(3)]
                    for j, x in enumerate(Ps):          # gradient of B d_k psi
                        E = np.zeros((3, s.m, k))
                        for c in range(3):
                            for d in range(3):
                                e = [0, 0, 0]; e[c] += 1; e[d] += 1; E[d, c * s.ns:(c + 1) * s.ns] = B[0] * x[IX[tuple(e)]] * (2 if c == d else 1) + g1[d] * x[1 + c]
                        D[:, j * s.m:(j + 1) * s.m] = (E * r).transpose(0, 2, 1).reshape(3 * k, s.m)
                    CC += D.T @ D
            if s.m:
                ix = np.ix_(col, col); s.K[ix] += KK; s.b[col] += bb
                if gauge: s.C[ix] += CC

    def pick(s, deg, vec=(-1, -1)):
        """columns of a shorter list (every cell)."""
        k = [i for i, (f, e) in enumerate(s.term) if sum(e) <= deg[f]]; one = np.concatenate([c * s.ns + np.array(k, int) for c in range(3)] + [3 * s.ns + np.array([i for i, (f, e) in enumerate(s.vt) if sum(e) <= vec[f]], int)]); return one, np.concatenate([a * s.m + one for a in range(len(s.cells))])


def second(F, M, fs, pi, low=False):
    """coefficients of the products F_f M_e: second order only, or all ten."""
    out = np.zeros((10 if low else 6, len(fs), F.shape[2])); f, m = F[:, fs], M[:, pi]
    for o, k in enumerate(range(10) if low else ORD2):
        for i, j in PAIR[k]: out[o] += f[i] * m[j]
    return out
