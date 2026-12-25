"""Force on a body replaced by polynomial panels: 2-D Stokes flow between a moving body and a round vessel,
by point forces outside the fluid (least squares on the walls).  Use: f2.py [GAPCASE]
The body: a disc of radius 1 at (0.3, 0.2) (or nearer the wall), moving with (1, 0); vessel radius 3, at rest."""
import sys
import numpy as np
import w2


def kern(P, Q):
    r = P[:, None, :] - Q[None, :, :]
    r2 = (r ** 2).sum(-1); L = -0.5 * np.log(r2)
    n, m = len(P), len(Q)
    A = np.empty((2 * n, 2 * m))
    A[0::2, 0::2] = L + r[..., 0] ** 2 / r2; A[0::2, 1::2] = r[..., 0] * r[..., 1] / r2
    A[1::2, 0::2] = A[0::2, 1::2]; A[1::2, 1::2] = L + r[..., 1] ** 2 / r2
    return A


def circle(c, R, n, ph=0.0):
    t = ph + 2 * np.pi * np.arange(n) / n
    return np.stack((c[0] + R * np.cos(t), c[1] + R * np.sin(t)), 1)


def wall_points(panels, c, npan):
    s = np.cos(np.pi * (np.arange(npan) + 0.5) / npan)       # Chebyshev points of each panel
    out = []
    for p in panels:
        X, Y = p.body(s)
        out.append(np.stack((c[0] + np.real(X), c[1] + np.real(Y)), 1))
    return np.concatenate(out)


def force(Pb, c, Ro=3.0, ni=120, no=200, rin=0.55, rout=1.7):
    Qi = circle(c, rin, ni, 0.01); Qo = circle((0, 0), rout * Ro, no, 0.02)
    Po = circle((0, 0), Ro, 3 * no, 0.005)
    P = np.concatenate((Pb, Po)); Q = np.concatenate((Qi, Qo))
    A = kern(P, Q)
    A = np.concatenate((A, np.tile(np.eye(2), (len(P), 1))), 1)          # a constant velocity as well
    b = np.zeros(2 * len(P)); b[0:2 * len(Pb):2] = 1.0
    sc = np.linalg.norm(A, axis=0); x = np.linalg.lstsq(A / sc, b, rcond=None)[0] / sc
    res = np.abs(A @ x - b).max()
    f = x[:2 * ni].reshape(ni, 2).sum(0)
    return f, res


def main():
    ecc = float(sys.argv[1]) if len(sys.argv) > 1 else 0.36
    c = (ecc * np.cos(0.6), ecc * np.sin(0.6)); R = 1.0
    arcs = lambda K, R_: [w2.Arc(0, 0, R_, R_, 0.3 + 2 * np.pi * k / K, 0.3 + 2 * np.pi * (k + 1) / K) for k in range(K)]
    ncol = 720
    true = wall_points(arcs(8, R), c, ncol // 8)
    F0, r0 = force(true, c)
    F0b, r0b = force(true, c, ni=160, no=260)
    F0c, _ = force(wall_points(arcs(6, R), c, 150), c)
    print('F2 gap %.3f: force on the true disc (%.12f, %.12f), wall residual %.1e | with more point forces: relative change %.1e | other wall points: %.1e'
          % (3 - ecc - 1, F0[0], F0[1], r0, np.linalg.norm(F0b - F0) / np.linalg.norm(F0), np.linalg.norm(F0c - F0) / np.linalg.norm(F0)))
    for dR in (1e-6, 1e-4):
        F1, _ = force(wall_points(arcs(8, R + dR), c, ncol // 8), c)
        print('F2 control: radius + %.0e changes the force by %.3e (relative), per unit %.3f' % (dR, np.linalg.norm(F1 - F0) / np.linalg.norm(F0), np.linalg.norm(F1 - F0) / np.linalg.norm(F0) / dR))
    for d in (1, 2, 3, 4, 6, 8):
        prev = None; row = []
        for K in (4, 8, 16, 32):
            panels = [w2.to_poly(a, d) for a in arcs(K, R)]
            Pb = wall_points(panels, c, max(4, ncol // K))
            F, res = force(Pb, c)
            Fb, _ = force(Pb, c, ni=160, no=260)
            e = np.linalg.norm(F - F0) / np.linalg.norm(F0); eb = np.linalg.norm(Fb - F0b) / np.linalg.norm(F0)
            # the replaced body's area error, for comparison
            s, w = np.polynomial.legendre.leggauss(40); ar = 0.0
            for p in panels:
                X, Y = p.body(s); dX, dY = p.dbody(s); ar += np.sum(w * 0.5 * (X * dY - Y * dX))
            ea = abs(ar - np.pi) / np.pi
            row.append('K=%d: force %.2e (again %.2e, residual %.0e) area %.2e%s' % (K, e, eb, res, ea, '' if prev is None else ' falls %.1f / %.1f' % (prev[0] / e, prev[1] / ea)))
            prev = (e, ea)
        print('F2 d=%d  ' % d + ' | '.join(row))


if __name__ == '__main__':
    main()
