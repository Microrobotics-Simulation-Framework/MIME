"""ref.py OUT SHAPE GAP P K SIDE RAT: slow flow in a room (side SIDE, height SIDE) round a plate or a ball over the floor, single layer, a quarter of the scene by mirror.
Three parity classes (++ approach, -+ slide along 1 and turn about 2, -- spin). K: number of graded strips next to edges; RAT: their ratio. Kernels of bi.py unchanged."""
import sys, json, time, math
import numpy as np, scipy.linalg as sl
import bi
from bi import boxes, selfint, add, geo, jit, bary, Wall, lin, FR, Q4, rank1


@jit
def fill2(A, eps, S, selfon, kd, P, MA, MB, X, Y, W, Xc, Rc, x, bw, qx, qw, dx, dw, crit, far):
    """A += eps S K(S X, sources); X targets, Y source points."""
    p, m = len(x), len(kd); p2 = p * p; out, st, wk = np.empty((p, p, 6)), np.empty((400, 4)), np.empty(1); B = np.empty((3, 3))
    for i in range(len(X)):
        xt = S * X[i]
        for k in range(m):
            out[:] = 0
            if selfon and i // p2 == k:
                l = i - k * p2; selfint(kd[k], P[k], MA[k], MB[k], xt, x[l // p], x[l % p], crit, x, bw, qx, qw, dx, dw, out, st, wk)
            else:
                d2 = (Xc[k, 0] - xt[0]) ** 2 + (Xc[k, 1] - xt[1]) ** 2 + (Xc[k, 2] - xt[2]) ** 2
                if d2 > far * far * Rc[k]:
                    for s in range(p):
                        for t in range(p): j = k * p2 + s * p + t; add(xt, Y[j], W[j], out[s, t])
                else:
                    st[0, 0], st[0, 1], st[0, 2], st[0, 3] = -1, 1, -1, 1; boxes(kd[k], P[k], MA[k], MB[k], xt, st, 1, crit, x, bw, qx, qw, out, wk)
            for s in range(p):
                for t in range(p):
                    j = 3 * (k * p2 + s * p + t); o = out[s, t]; B[0, 0], B[1, 1], B[2, 2] = o[0], o[1], o[2]; B[0, 1] = B[1, 0] = o[3]; B[0, 2] = B[2, 0] = o[4]; B[1, 2] = B[2, 1] = o[5]
                    for a in range(3):
                        for b in range(3): A[3 * i + a, j + b] += eps * S[a] * B[a, b]


def strips(edge, end, g, K, rat, out=1):
    """breaks from an edge towards `end`, first width g, ratio rat, K strips, then to the end."""
    o, w = [edge], g; L = abs(end - edge); s = 1 if end > edge else -1; y = 0.
    for _ in range(K):
        if y + 1.6 * w > L: break
        y += w; o.append(edge + s * y); w *= rat
    n = max(1, math.ceil((L - y) / max(1.5 * w, .8 * y, .3) - .1)); return o + [edge + s * (y + (L - y) * k / n) for k in range(1, n + 1)]


def room(side, brk, zb):
    """walls of the room seen from a quarter; brk: breaks along the floor; zb: breaks up the sides."""
    w = Wall(-1, 1.); H = side / 2; E = np.eye(3); mid = [b for b in brk]
    for i in range(len(mid) - 1):
        for j in range(len(mid) - 1): w.put(2, [0, 0, 0], E, (), lin(mid[i], mid[i + 1]), lin(mid[j], mid[j + 1]), lambda X: np.array([0, 0, 1.]))
    c = sorted({0., H / 3, 2 * H / 3, H})
    for a0, a1 in zip(c, c[1:]):
        for b0, b1 in zip(c, c[1:]): w.put(2, [0, 0, side], E, (), lin(a0, a1), lin(b0, b1), lambda X: np.array([0, 0, -1.]))
        for b0, b1 in zip(zb, zb[1:]):
            w.put(2, [H, 0, 0], E[:, [1, 2, 0]], (), lin(a0, a1), lin(b0, b1), lambda X: np.array([-1., 0, 0])); w.put(2, [0, H, 0], E[:, [0, 2, 1]], (), lin(a0, a1), lin(b0, b1), lambda X: np.array([0, -1., 0]))
    return w


def holed(q, g, K, rat, side):
    """plate with a square hole of half side q."""
    H = side / 2; E = np.eye(3); w = Wall(0, .25); zb = [0, side * .12, side * .3, side * .6, side]
    inn = sorted(strips(q, 0., g, 1, rat)); mid = (q + 1) / 2; l = strips(q, mid, g, K, rat); r = sorted(strips(1., mid, g, K, rat)); br = inn + l[1:] + r[1:]; floor = br + strips(1., H, g, K, rat)[1:]
    def gr(t):
        o = [lin(a, b) for a, b in zip(t, t[1:])]; k = t.index(q); o[k - 1] = (t[k], t[k - 1] - t[k], 4, 0., 1.); o[k] = (t[k], t[k + 1] - t[k], 4, 0., 1.); o[-1] = (t[-1], t[-2] - t[-1], 4, 0., 1.); return o
    def face(t, z, n):
        G = gr(t); k = t.index(q)
        for i, a in enumerate(G):
            for j, b in enumerate(G):
                if i >= k or j >= k: w.put(2, [0, 0, z], E, (), a, b, lambda X: np.array([0, 0, n]))
        return G, k
    G, k = face(br, g, -1.); top = sorted({0., q, (1 + 2 * q) / 3, 2 / 3 + q / 3, 1.}); face(top, g + .5, 1.); T = gr(top)
    low = strips(0., .25, g, 1, rat); v = [(g, low[1], 4, 0., 1.)] + [lin(g + a, g + b) for a, b in zip(low[1:], low[2:])] + [lin(g + .25, g + .4), (g + .5, -.1, 4, 0., 1.)]
    for b in v:
        for a in T: w.put(2, [1, 0, 0], E[:, [1, 2, 0]], (), a, b, lambda X: np.array([1., 0, 0])); w.put(2, [0, 1, 0], E[:, [0, 2, 1]], (), a, b, lambda X: np.array([0, 1., 0]))
        for a in G[:k]: w.put(2, [q, 0, 0], E[:, [1, 2, 0]], (), a, b, lambda X: np.array([-1., 0, 0])); w.put(2, [0, q, 0], E[:, [0, 2, 1]], (), a, b, lambda X: np.array([0, -1., 0]))
    return w, room(side, floor, zb), np.array([0, 0, g + .25])


def scene(shape, g, K, rat, side):
    if shape[0] == 'H': return holed(float(shape[1:]) / 2, g, K, rat, side)
    H = side / 2; E = np.eye(3); far = [H / 3 * k for k in range(4)]; zb = [0, side * .12, side * .3, side * .6, side]
    if shape == 'plate':
        inn = sorted(strips(1., 0., g, K, rat)); out = strips(1., H, g, K, rat); br = inn + out[1:]; w = Wall(0, .25)
        gr = lambda t: [(1 - (1 - a) if 0 else lin(a, b)) for a, b in zip(t[:-2], t[1:-1])] + [(t[-1], t[-2] - t[-1], 4, 0., 1.)]     # last strip graded to the edge
        for a in gr(inn):
            for b in gr(inn): w.put(2, [0, 0, g], E, (), a, b, lambda X: np.array([0, 0, -1.]))
        top = gr(sorted(strips(1., 0., .15, 2, 2.)))
        for a in top:
            for b in top: w.put(2, [0, 0, g + .5], E, (), a, b, lambda X: np.array([0, 0, 1.]))
        low = strips(0., .25, g, K, rat); v = [(g + low[0], low[1] - low[0], 4, 0., 1.)] + [lin(g + a, g + b) for a, b in zip(low[1:], low[2:])]; up = [lin(g + .25, g + .4), (g + .5, -.1, 4, 0., 1.)]
        for a in top:
            for b in v + up: w.put(2, [1, 0, 0], E[:, [1, 2, 0]], (), a, b, lambda X: np.array([1., 0, 0])); w.put(2, [0, 1, 0], E[:, [0, 2, 1]], (), a, b, lambda X: np.array([0, 1., 0]))
        c = np.array([0, 0, g + .25])
    else:
        q = math.sqrt(2 * g); c = np.array([0, 0, g + 1.]); w = Wall(0, 1.); br = [0.]; d = .9 * q
        while br[-1] + 1.5 * d < H: br.append(br[-1] + d); d *= rat
        br.append(H)
        for F in FR:
            for e in bi.cuts(-Q4, Q4, 2):
                for f in bi.cuts(-Q4, Q4, 2):
                    X = bi.xp(0, np.r_[c, F.T.ravel(), np.zeros(12)], np.array(e, float), np.array(f, float), 0., 0.)
                    if X[0] > 0 and X[1] > 0: w.put(0, c, F, (), e, f, lambda X: X - c)
        k = 0
        while k < len(w.kd):
            a, b = w.size(k); C = w.cloud(k, 9); d = C[:, 2].min()
            if max(a, b) > max(1.5 * d, .9 * q) and max(a, b) > .3 * q: w.halve(k, 0 if a >= b else 1)
            else: k += 1
    return w, room(side, br, zb), c


def main(fn, shape, g, p, K, side, rat, probe=True):
    g, p, K, side, rat = float(g), int(p), int(K), float(side), float(rat); t0 = time.time(); body, wall, c = scene(shape, g, K, rat, side); walls = [body, wall]; cat = lambda n: np.array([v for w in walls for v in getattr(w, n)]); kd, P, MA, MB, sg = cat('kd'), cat('P'), cat('ma'), cat('mb'), cat('sg'); m = len(kd); x, w = np.polynomial.legendre.leggauss(p); X, N = np.empty((m * p * p, 3)), np.empty((m * p * p, 3)); D, Y = np.empty((2, 3)), np.empty(3); Xc, Rc = np.empty((m, 3)), np.zeros(m)
    for k in range(m):
        geo(kd[k], P[k], MA[k], MB[k], 0., 0., Y, D); Xc[k] = Y
        for u in (-1., 0., 1.):
            for v in (-1., 0., 1.): geo(kd[k], P[k], MA[k], MB[k], u, v, Y, D); Rc[k] = max(Rc[k], ((Y - Xc[k]) ** 2).sum())
        for a in range(p):
            for b in range(p): i = (k * p + a) * p + b; geo(kd[k], P[k], MA[k], MB[k], x[a], x[b], Y, D); X[i], N[i] = Y, sg[k] * np.cross(D[0], D[1])
    W = np.tile(np.outer(w, w).ravel(), m); nb_ = len(body.kd) * p * p; n = 3 * len(X); J = np.linalg.norm(N, axis=1); qx, qw = np.polynomial.legendre.leggauss(p + 6); dx, dw = np.polynomial.legendre.leggauss(p + 10); arg = (x, bary(x), qx, qw, .5 * (dx + 1), .5 * dw, 1.5, 7.); print('patches', len(body.kd), len(wall.kd), 'n', n, flush=True)
    r = X[:nb_] - c; U = np.zeros((n, 6))
    for t in range(3): e = np.eye(3)[t]; U[t:3 * nb_:3, t] = 1; U[:3 * nb_, 3 + t] = np.cross(e, r).ravel()
    pts = points(shape, g); q = pts - np.array([4., 4., 0]) if shape != 'ball' or side == 8 else pts[:0]
    out = dict(shape=shape, gap=g, p=p, K=K, side=side, rat=rat, n=n, patches=[len(body.kd), len(wall.kd)], R={}, speed={}, pts=pts.tolist())
    for name, ex, ey, mot in (('++', 1, 1, [2]), ('-+', -1, 1, [0, 4]), ('--', -1, -1, [5])):
        A = np.zeros((n, n), order='F'); V = np.zeros((3 * len(q), n), order='F')
        for sx in (1, -1):
            for sy in (1, -1):
                e = float((ex if sx < 0 else 1) * (ey if sy < 0 else 1)); S = np.array([sx, sy, 1.]); fill2(A, e, S, sx > 0 and sy > 0, kd, P, MA, MB, X, X, W, Xc, Rc, *arg)
                if len(q): fill2(V, e, S, False, kd, P, MA, MB, q, X, W, Xc, Rc, *arg)
        if name == '++':
            for a, b in ((0, nb_), (nb_, len(X))): rank1(A, a, b, N / J[:, None], W, 1 / (J * W)[a:b].sum() ** .5)
        f = sl.lu_solve(sl.lu_factor(A, overwrite_a=True, check_finite=False), 8 * math.pi * U[:, mot]); G = 4 * U[:, mot].T @ (np.repeat(W, 3)[:, None] * f); out['R'][name] = G.tolist(); out['speed'][name] = (V @ f / 8 / math.pi).reshape(-1, 3, len(mot)).tolist(); print(name, mot, G.tolist(), round(time.time() - t0), flush=True); del A, V; json.dump(out, open(fn, 'w'))


def points(shape, g):
    """in the film, at its rim, beside the film, beside the plate, over it; room coordinates, x, y over 4."""
    return np.array([(4 + a, 4 + b, z) for a, b, z in [(.31, .23, g / 2), (.31, .23, g / 4), (.72, .53, g / 2), (.93, .41, g / 2), (1 - g / 2, .41, g / 2), (1 + g / 2, .41, g / 2), (1 + 2 * g, .41, g / 2), (1.07, .33, g + .04), (1.15, .33, .15), (1.4, .33, .3), (1.3, 1.2, .3), (.3, .4, g + .6), (2.2, .6, 1.)]])


if __name__ == '__main__': main(*sys.argv[1:8])
