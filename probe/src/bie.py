"""bie.py: reference in space. Slow flow of a body of revolution standing over the plane z = 0: forces spread on its skin (Blake's kernel, no slip on the plane), azimuth waves 0 and 1, polynomials on panels packed to the rim.
python bie.py SHAPE gap[,gap] LEVELS: SHAPE ball or cyl:R:h (half height h). Prints towards / 6 pi, along / 6 pi, turning / 8 pi (about the middle)."""
import numpy as np, sys, json, time
PI = np.pi
def blake(x, y):
    """x: (..., 3) places, y: sources above z = 0. u_i = G_ij f_j / (8 pi)"""
    I = np.eye(3); r = x - y; h = y[..., 2]; R = r.copy(); R[..., 2] = x[..., 2] + h; a = 1 / np.sqrt((r * r).sum(-1)); b = 1 / np.sqrt((R * R).sum(-1)); o = lambda p, q: p[..., :, None] * q[..., None, :]; e = lambda v: v[..., None, None]
    G = e(a) * I + e(a**3) * o(r, r) - e(b) * I - e(b**3) * o(R, R); z = np.broadcast_to(I[2], R.shape); R3 = R[..., 2]
    d1 = e(b**3) * I - 3 * e(b**5) * o(R, R)                                    # d(R_i / R^3) / dR_k
    d2 = -e(b**3) * o(z, R) + e(b**3) * (e(R3) * I + o(R, z)) - 3 * e(b**5 * R3) * o(R, R)
    return G + 2 * e(h) * (e(h) * d1 - d2) * np.array([1., 1., -1.])
def curve(shape, gap):
    """pieces of the outline from the bottom's middle to the top's, each a map t in [0,1] -> (rho, z), and whether each end is a rim"""
    if shape == 'ball': return [(lambda t: np.stack([np.sin(PI * t), 1 + gap - np.cos(PI * t)], -1), lambda t: PI + 0 * t, 0, 0)], 1 + gap
    R, h = map(float, shape.split(':')[1:]); c = gap + h; return [(lambda t: np.stack([R * t, gap + 0 * t], -1), lambda t: R + 0 * t, 0, 1), (lambda t: np.stack([R + 0 * t, gap + 2 * h * t], -1), lambda t: 2 * h + 0 * t, 1, 1), (lambda t: np.stack([R * (1 - t), gap + 2 * h + 0 * t], -1), lambda t: R + 0 * t, 1, 0)], c
def solve(shape, gap, lev, p=6, nd=10):
    P, c = curve(shape, gap); x, w = np.polynomial.legendre.leggauss(p); x = (x + 1) / 2; w = w / 2; pan = []
    for q, (f, j, a, b) in enumerate(P):
        k = 2 + lev if shape != 'ball' else 6 + 4 * lev; t = np.linspace(0, 1, k + 1)
        if shape == 'ball': t = t**1.5 if gap < .05 else t
        if a: t = np.r_[0, t[1] * .3**np.arange(3 + 2 * lev, 0, -1), t[1:]]
        if b: t = np.r_[t[:-1], 1 - (1 - t[-2]) * .3**np.arange(1, 4 + 2 * lev), 1]
        pan += [(q, u, v) for u, v in zip(t[:-1], t[1:])]
    N = len(pan); L = np.polynomial.legendre.legvander(2 * x - 1, p - 1); Li = np.linalg.inv(L); g8, w8 = np.polynomial.legendre.leggauss(10); g8 = (g8 + 1) / 2; w8 = w8 / 2; e = np.r_[0, .35**np.arange(nd + 4, -1, -1)]; ph = (e[:-1, None] + np.diff(e)[:, None] * g8).ravel() * PI; pw = (np.diff(e)[:, None] * w8).ravel() * PI; ph = np.r_[ph, -ph]; pw = np.r_[pw, pw]
    A = {0: np.zeros((2 * N * p, 2 * N * p)), 1: np.zeros((3 * N * p, 3 * N * p))}; X = np.concatenate([P[q][0](u + (v - u) * x) for q, u, v in pan]); W = np.concatenate([(v - u) * w * P[q][1](u + (v - u) * x) for q, u, v in pan]) * X[:, 0]
    for i in range(N * p):
        for m, (q, u, v) in enumerate(pan):                           # break the panel at the place nearest to the target, packed to it
            f, jac = P[q][:2]; s = np.linspace(u, v, 33); d = np.hypot(*(f(s) - X[i]).T); k = d.argmin(); t0 = u + (v - u) * x[i % p] if i // p == m else s[k]; near = i // p == m or d.min() < 1.5 * (v - u) * jac(u); E = np.r_[0, .3**np.arange(nd if near else 0, -1, -1)] if near else np.array([0, 1.]); br = np.unique(np.r_[t0 - (t0 - u) * E, t0 + (v - t0) * E]) if near else np.array([u, v]); a, l = br[:-1], np.diff(br); a, l = a[l > 1e-15], l[l > 1e-15]; s = (a[:, None] + l[:, None] * g8).ravel(); ws = (l[:, None] * w8).ravel() * jac(s); Y = f(s); B = np.polynomial.legendre.legvander(2 * (s - u) / (v - u) - 1, p - 1) @ Li
            for wave in (0, 1):
                for tq in ((0.,) if wave == 0 else (0., PI / 2)):
                    a_ = tq + ph; C, S = np.cos(a_), np.sin(a_); y = np.stack([Y[:, :1] * C, Y[:, :1] * S, Y[:, 1:] + 0 * C], -1); xx = np.array([X[i, 0] * np.cos(tq), X[i, 0] * np.sin(tq), X[i, 1]]); K = blake(xx, y); er = np.stack([C, S, 0 * C], -1); ep = np.stack([-S, C, 0 * C], -1); Kr, Kp, Kz = np.einsum('spij,pj->spi', K, er), np.einsum('spij,pj->spi', K, ep), K[..., 2]; M = lambda Kq, tr: np.einsum('spi,p,s,sk->ik', Kq, pw * tr, ws * Y[:, 0], B, optimize=True)
                    J = np.arange(m * p, m * p + p); n = N * p
                    if wave == 0: r, z = M(Kr, 0 * C + 1), M(Kz, 0 * C + 1); A[0][np.ix_([i, n + i], J)] += r[[0, 2]]; A[0][np.ix_([i, n + i], n + J)] += z[[0, 2]]
                    else:
                        o = [M(Kr, C), M(Kp, S), M(Kz, C)]
                        for h, z in enumerate(o):
                            if tq == 0: A[1][np.ix_([i, 2 * n + i], h * n + J)] += z[[0, 2]]
                            else: A[1][np.ix_([n + i], h * n + J)] += -z[[0]]         # azimuth direction there is -x
    n = N * p; z = X[:, 1] - c; o = np.ones(n); s0 = np.linalg.lstsq(A[0], np.r_[0 * o, o], rcond=1e-13)[0] * 8 * PI; U = np.stack([np.r_[o, -o, 0 * o], np.r_[z, -z, -X[:, 0]]], 1); s1 = np.linalg.lstsq(A[1], U, rcond=1e-13)[0] * 8 * PI; F0 = 2 * PI * W @ s0[n:]; fr, fp, fz = s1[:n], s1[n:2 * n], s1[2 * n:]; Fx = PI * W @ (fr - fp); T = PI * (W * z) @ (fr - fp) - PI * (W * X[:, 0]) @ fz
    return F0 / (6 * PI), Fx[0] / (6 * PI), T[1] / (8 * PI), dict(n=n, sym=float('%.1e' % abs(Fx[1] - T[0])), left=float('%.1e' % abs(A[1] @ s1 / (8 * PI) - U).max()))
if __name__ == '__main__':
    x = np.array([.3, -.2, 0.]); y = np.array([.1, .4, .7]); assert abs(blake(x, y)).max() < 1e-14
    for g in sys.argv[2].split(','):
        for l in sys.argv[3].split(','): t = time.time(); *r, i = solve(sys.argv[1], float(g), int(l)); print(json.dumps(dict(who='bie', shape=sys.argv[1], gap=float(g), lev=int(l), R=[round(v, 6) for v in r], **i, t=round(time.time() - t))), flush=True)
