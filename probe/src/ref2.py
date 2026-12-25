"""reference: a disc or ellipse translating in a box, by point forces inside the body and outside the box (least squares on the walls).
returns the 2 x 2 resistance (viscosity 1) and the largest boundary residual at points not used in the fit"""
import numpy as np


def stokeslet(X, S):
    dx, dy = X[:, 0:1] - S[:, 0], X[:, 1:2] - S[:, 1]
    r2 = dx * dx + dy * dy
    l = -0.5 * np.log(r2)
    a = l + dx * dx / r2
    b = dx * dy / r2
    c = l + dy * dy / r2
    return np.block([[a, b], [b, c]]) / (4 * np.pi)


def ref(O, c, a, b, th, nb=160, nw=60, dist=0.35):
    Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    f = np.sqrt(abs(a * a - b * b))

    def body(n, k, off=0.5):                      # confocal curves: k = 1 the wall, k < 1 inside
        t = 2 * np.pi * (np.arange(n) + off) / n
        if a == b:
            A = B = a * k
        else:
            u = np.arctanh(min(a, b) / max(a, b)) * k
            A, B = f * np.cosh(u), f * np.sinh(u)
            if b > a:
                A, B = B, A
        return np.array(c) + np.stack([A * np.cos(t), B * np.sin(t)], 1) @ Q.T

    def wall(n, off, ext=0.0, clus=True):
        s = (np.arange(n) + off) / n
        s = 0.5 * (1 - np.cos(np.pi * s)) if clus else s
        x0, x1, y0, y1 = O
        X, Y = x0 + (x1 - x0) * s, y0 + (y1 - y0) * s
        o = np.ones(n)
        e = ext * np.sqrt(np.maximum(s * (1 - s), 0)) * 2 + ext * 0.1 if ext else 0 * s     # sources approach the corners
        return np.concatenate([np.stack([X, y0 - e], 1), np.stack([X, y1 + e], 1), np.stack([x0 - e, Y], 1), np.stack([x1 + e, Y], 1)]) if ext else \
            np.concatenate([np.stack([X, y0 * o], 1), np.stack([X, y1 * o], 1), np.stack([x0 * o, Y], 1), np.stack([x1 * o, Y], 1)])
    best = None
    for k in (0.4, 0.55, 0.7, 0.82):
        S = np.concatenate([body(nb, k), wall(nw, 0.5, dist)])
        Xb, Xw = body(2 * nb, 1.0), wall(3 * nw, 0.5)
        X = np.concatenate([Xb, Xw])
        M = stokeslet(X, S)
        n, nX = len(Xb), len(X)
        F = np.zeros((2 * nX, 2))
        F[:n, 0] = 1
        F[nX:nX + n, 1] = 1
        s = np.linalg.norm(M, axis=0)
        q = np.linalg.lstsq(M / s, F, rcond=1e-14)[0] / s[:, None]
        Xc = np.concatenate([body(2 * nb, 1.0, 0.0), wall(3 * nw, 0.27)])
        E = np.zeros((2 * nX, 2))
        E[:n, 0] = 1
        E[nX:nX + n, 1] = 1
        e = float(np.abs(stokeslet(Xc, S) @ q - E).max())
        A = np.array([[q[:nb, j].sum(), q[len(S):len(S) + nb, j].sum()] for j in (0, 1)])
        if best is None or e < best[1]:
            best = (0.5 * (A + A.T), e, k, float(abs(A - A.T).max()))
    return best


def refbox(O, cx, cy, a, b, th, ns=44, nw=70, dist=0.45, sig=3.2):
    """a rectangle with sharp corners: point forces crowding towards each corner along its bisector, and on an inner ring"""
    Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c0 = np.array([cx, cy])
    V = np.array([(-a, -b), (a, -b), (a, b), (-a, b)])
    r = 0.9 * min(a, b)
    d = r * np.exp(-sig * (np.sqrt(ns) - np.sqrt(np.arange(1, ns + 1))))
    S = np.concatenate([v - np.sign(v)[None] * d[:, None] * z for v in V for z in (np.array([1.0, 0.55]), np.array([0.55, 1.0]))])
    t = 2 * np.pi * np.arange(60) / 60
    S = np.concatenate([S, np.stack([0.75 * a * np.cos(t), 0.6 * b * np.sin(t)], 1)])
    nb = len(S)
    u = np.concatenate([np.exp(-np.linspace(0, 1, 160) * sig * 1.15 * np.sqrt(ns)), np.linspace(0.02, 1, 60)])       # share of a half side from the corner

    def sides(u):
        P = []
        for i in range(4):
            A, B = V[i], V[(i + 1) % 4]
            M = (A + B) / 2
            P += [A + (M - A) * u[:, None], B + (M - B) * u[:, None]]
        return np.concatenate(P)
    n = nw
    s = 0.5 * (1 - np.cos(np.pi * (np.arange(n) + 0.5) / n))
    e = 2 * dist * np.sqrt(s * (1 - s)) + 0.1 * dist
    x0, x1, y0, y1 = O

    def wall(s, e):
        X, Y = x0 + (x1 - x0) * s, y0 + (y1 - y0) * s
        return np.concatenate([np.stack([X, y0 - e], 1), np.stack([X, y1 + e], 1), np.stack([x0 - e, Y], 1), np.stack([x1 + e, Y], 1)])
    S = np.concatenate([c0 + S @ Q.T, wall(s, e)])

    def sys(u, z):
        Xb = c0 + sides(u) @ Q.T
        X = np.concatenate([Xb, wall(z, 0 * z)])
        F = np.zeros((2 * len(X), 2))
        F[:len(Xb), 0] = 1
        F[len(X):len(X) + len(Xb), 1] = 1
        return stokeslet(X, S), F
    M, F = sys(u, 0.5 * (1 - np.cos(np.pi * (np.arange(3 * n) + 0.5) / (3 * n))))
    k = np.linalg.norm(M, axis=0)
    q = np.linalg.lstsq(M / k, F, rcond=1e-14)[0] / k[:, None]
    M, F = sys(np.sqrt(u[1:] * u[:-1]), 0.5 * (1 - np.cos(np.pi * (np.arange(3 * n) + 0.17) / (3 * n))))
    e = float(np.abs(M @ q - F).max())
    A = np.array([[q[:nb, j].sum(), q[len(S):len(S) + nb, j].sum()] for j in (0, 1)])
    return 0.5 * (A + A.T), e, ns, float(abs(A - A.T).max())


if __name__ == '__main__':
    import sys, json
    from run import shape, O0
    lo, hi = [int(v) for v in sys.argv[2].split('-')]
    for sd in range(lo, hi):
        k, p = shape(sd)
        if k == 2:
            R = [refbox(O0, *p), refbox(O0, *p, ns=60, nw=90, dist=0.35), refbox(O0, *p, ns=34, nw=60, dist=0.6)]
        else:
            R = [ref(O0, p[:2], *p[2:], 120, 80, .5), ref(O0, p[:2], *p[2:], 160, 110, .4), ref(O0, p[:2], *p[2:], 90, 60, .7)]
        R.sort(key=lambda r: r[1])
        sp = max(float(abs(r[0] - R[0][0]).max() / R[0][0][0, 0]) for r in R[1:])
        o = dict(seed=sd, kind=k, A=R[0][0].tolist(), wall=R[0][1], spread=sp, second=float(abs(R[1][0] - R[0][0]).max() / R[0][0][0, 0]))
        print(json.dumps(o), file=open(sys.argv[1], 'a'), flush=True)
