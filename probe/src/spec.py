"""Reference for two equal elastic discs (radius 1, plane strain) on the closing-gap law: boundary answers of a disc from Fourier modes, dense Newton on the pressure points.
Shares only the law with the mesh code. Lengths: radius. Stresses: Young's modulus = 1. Each disc is balanced by a uniform body force; approach = motion of the mean of each disc."""
import numpy as np
from lawg import pressure, slope
class Disc:
    def __init__(s, N, nu=.3):
        s.N, s.nu = N, nu; mu = 1 / (2 * (1 + nu)); la = nu / ((1 + nu) * (1 - 2 * nu)); ka = 3 - 4 * nu; s.mu, s.la, s.ka = mu, la, ka
        n = np.arange(2, N // 2 + 1, dtype=float); s.th = 2 * np.pi * np.arange(N) / N
        # answers to S cos(n t) and T sin(n t): phi = a z^(n+1), psi = c z^(n-1)
        def UV(S, T): a = (S + T) / (2 * (n + 1)); c = (T - n * (n + 1) * a) / (n - 1); return (ka * a - (n + 1) * a - c) / (2 * mu), (ka * a + (n + 1) * a + c) / (2 * mu)
        s.n = n; s.US, s.VS = UV(1., 0.); s.UT, s.VT = UV(0., 1.)
    def col(s, S, T):
        """radial traction S and tangential T (functions of the angle, symmetric / antisymmetric sums allowed) -> u_r, u_t; zero mean motion. S, T must balance"""
        N, n, mu, ka = s.N, s.n, s.mu, s.ka; Sh, Th = np.fft.rfft(S) / N * 2, np.fft.rfft(T) / N * 2
        if N % 2 == 0: Sh[-1] /= 2; Th[-1] = 0
        # S = sum S_n e^{int}; T sin-part: T_n -> i sign
        U, V = np.zeros_like(Sh), np.zeros_like(Sh); i = 1j; Tq = i * Th[2:]                                  # T = Re(sum Th e^{int}); sin(nt) = Re(-i e^{int}) so amplitude on sin is i Th
        U[2:] = s.US * Sh[2:] + s.UT * Tq; W = s.VS * Sh[2:] + s.VT * Tq; V[2:] = -i * W
        U[0] = Sh[0] * (ka - 1) / (4 * mu); a = Sh[1] / 2; U[1] = (ka - 1) * a / (2 * mu); V[1] = -i * (ka + 1) * a / (2 * mu)
        f = lambda Z: np.fft.irfft(np.r_[Z[0], Z[1:-1], Z[-1] * 2] * N / 2, N); return f(U), f(V)
def kernel(D, m):
    """axial surface motion at points |k| <= m (angles k dt about the axis) from unit axial forces (towards the centre) at the same points, body force balancing"""
    N, th, mu, la = D.N, D.th, D.mu, D.la; k = np.arange(-m, m + 1); w = 2 * np.pi / N; d = np.zeros(N); d[0] = 1 / w
    # single radial and single tangential unit force at angle 0, their modes 0 and >= 2 only (circulants); mode 1 by hand with the body force
    M = lambda q: q - (np.fft.irfft(np.r_[0, np.fft.rfft(q)[1], np.zeros(N // 2 - 1)], N))
    Srr, Srt = D.col(M(d), 0 * d); Str, Stt = D.col(0 * d, M(d)); dif = (k[:, None] - k[None]) % N; Srr, Srt, Str, Stt = (q[dif] for q in (Srr, Srt, Str, Stt))
    t = k * w; c, si = np.cos(t), np.sin(t)                                                              # axis x from the centre to the contact; force on the surface = -1 along x: radial -cos, tangential +sin
    ur = -Srr * c[None] + Str * si[None]; ut = -Srt * c[None] + Stt * si[None]; G = ur * c[:, None] - ut * si[:, None]            # axial motion
    # mode 1 of the point force and the balancing body force +1/pi along x
    A = -(1 / np.pi) / (2 * (la + 2 * mu))                                                                # particular motion u_x = A x^2 (body force f = 1/pi), mean A/4
    for j in range(len(k)):
        # traction modes left: mode 1 of the point force minus the particular solution's traction
        S1c, S1s, T1c, T1s = -c[j] * np.cos(t[j]) / np.pi, -c[j] * np.sin(t[j]) / np.pi, si[j] * np.cos(t[j]) / np.pi, si[j] * np.sin(t[j]) / np.pi
        S1c -= 2 * A * (la + 1.5 * mu); T1s -= -A * mu; S3, T3 = -A * mu, A * mu                             # residual after subtracting: 2A[(la + 1.5 mu) cos + .5 mu cos 3t], -A mu (sin + sin 3t)
        a = .5 * S1c; r = (D.ka - 1) * a / (2 * mu) * c; q = (D.ka + 1) * a / (2 * mu) * si                    # needs S1c = T1s (balance along x)
        a2 = .5 * S1s; r = r + (D.ka - 1) * a2 / (2 * mu) * si; q = q - (D.ka + 1) * a2 / (2 * mu) * c          # odd part: a torque-free pair (T1c = -S1s)
        n = 3.; b = (S3 + T3) / (2 * (n + 1)); e = (T3 - n * (n + 1) * b) / (n - 1); r = r + (D.ka * b - (n + 1) * b - e) / (2 * mu) * np.cos(3 * t); q = q + (D.ka * b + (n + 1) * b + e) / (2 * mu) * np.sin(3 * t)
        G[:, j] += r * c - q * si + A * c ** 2 - A / 4
    return G, t
def solve(F, s, p0, E=1., N=2 ** 15, xm=.2, shape=None, two=True):
    """F: load a length over (E R); s over R; p0 over E. returns approach (mean to mean, from first touch of the smooth shapes, both discs), and the pressure"""
    D = Disc(N); m = int(np.ceil(np.arcsin(min(xm, .95)) / (2 * np.pi / N))); G, t = kernel(D, m); x = np.sin(t); w = np.cos(t) * 2 * np.pi / N; h = 2 * (1 - np.cos(t))
    # gap = h - d - 2 G (p w), G < 0 near the load means the surface goes in: axial motion of the surface point towards the centre is negative
    p = np.zeros(len(x)); d = -s * 8; hist = 0; P = np.zeros(len(x)); q = np.r_[P, d]
    lo = max(s, F * 3); path = [];                                                                         # path in s for a safe Newton
    while lo > s * 1.0001: path.append(lo); lo *= .3
    d = None
    for sg in path + [s]:
        if d is None: g = np.full(len(x), 5 * sg) + h; d = -5 * sg; f = np.zeros(len(x)); f[:] = 0
        # unknown: forces f at the points and d; residual of f = w p0 P(g), sum f = F, in the gap variable z
        for it in range(200):
            g = h - d - 2 * (G @ f); 
            if it == 0 and g.min() <= 0: d -= -g.min() + sg * .2; g = h - d - 2 * (G @ f)
            z = g / sg; P = pressure(z); k = w * p0 * P * (1 + P) / sg; r1 = w * p0 * P - f; r2 = F - f.sum()
            # df + k (-dd - 2 G df) ... f = w p(g): df = r1 - k dg, dg = -dd - 2 G df
            A = np.eye(len(x)) - 2 * k[:, None] * G; B = np.zeros((len(x) + 1,) * 2); B[:-1, :-1] = A; B[:-1, -1] = -k; B[-1, :-1] = 1; y = np.linalg.solve(B, np.r_[r1, r2]); df, dd = y[:-1], y[-1]
            dg = -dd - 2 * (G @ df); neg = dg < 0; st = 1.
            if neg.any(): st = min(1., .9 * float((-g[neg] / dg[neg]).min()))
            f = f + st * df; d += st * dd; hist += 1
            if st > .99 and abs(dg).max() < 1e-10 * sg + 1e-15: break
    g = h - d - 2 * (G @ f); p = f / w; return dict(approach=d, x=x, p=p, w=w, g=g, its=hist)
def stats(o, s):
    x, p, w = o['x'], o['p'], o['w']; F = (p * w).sum(); return dict(load=F, approach=o['approach'], width=2 * np.sqrt((p * w * x ** 2).sum() / F), peak=p[len(p) // 2], gc=o['g'][len(p) // 2] / s)
def laws(name, s, p0, pm):
    """continuations of the law above its last measured pressure pm: p and -dp/dg as functions of the gap (all monotone, all closed at gap 0)"""
    gm = s * np.log1p(p0 / pm); km = pm * (1 + pm / p0) / s
    def f(g):
        z = np.maximum(g, 1e-30) / s; P = pressure(z); p, k = p0 * P, p0 * P * (1 + P) / s; b = g < gm; H = 300 * km
        if name == 'hard': p, k = np.where(b, pm + H * (gm - g), p), np.where(b, H, k)                      # the layer stops giving at pm
        if name == 'soft': e = 1e-3 * km; c = g < 0; p, k = np.where(b, pm + e * (gm - g), p), np.where(b, e, k); p, k = np.where(c, pm + e * gm - H * g, p), np.where(c, H, k)      # the layer collapses at pm, then solid
        if name == 'linear': p, k = np.where(b, pm + km * (gm - g), p), np.where(b, km, k)                    # stiffness stays; may pass gap 0
        return p, k
    return f
def solve_law(F, s, law, start, N, xm, rigid=False):
    D = Disc(N); m = int(np.ceil(np.arcsin(min(xm, .95)) / (2 * np.pi / N))); G, t = kernel(D, m); x = np.sin(t); w = np.cos(t) * 2 * np.pi / N; h = 2 * (1 - np.cos(t)); f, d = start['p'] * w, start['approach']; n = len(x); G = G * (0. if rigid else 1.)
    def res(f, d): g = h - d - 2 * (G @ f); p, k = law(g); return np.r_[w * p - f, F - f.sum()], w * k, g
    r, k, g = res(f, d)
    for it in range(300):
        B = np.zeros((n + 1,) * 2); B[:-1, :-1] = np.eye(n) - 2 * k[:, None] * G; B[:-1, -1] = -k; B[-1, :-1] = 1; y = np.linalg.solve(B, r); al = 1.; e = np.abs(r).sum()
        while al > 1e-4:
            r1, k1, g1 = res(f + al * y[:-1], d + al * y[-1])
            if np.abs(r1).sum() < (1 - .1 * al) * e: break
            al *= .5
        f, d, r, k, g = f + al * y[:-1], d + al * y[-1], r1, k1, g1
        if np.abs(r).sum() < 1e-10 * F: break
    return dict(approach=d, x=x, p=f / w, w=w, g=g, its=it + 1, err=np.abs(r).sum() / F)
if __name__ == '__main__':
    import sys
    Es = 1 / (1 - .3 ** 2) / 2
    for N in (2 ** 12, 2 ** 13):                                                                             # against line contact: tiny s
        F = 1e-3; b = np.sqrt(4 * F * .5 / (np.pi * Es)); r = stats(solve(F, 1e-6, .1, N=N, xm=.1), 1e-6); print(N, b, r['width'] / b - 1, r['peak'] / (2 * F / np.pi / b) - 1, r, 2 * (F * (1 - .09) / np.pi) * (2 * np.log(4 / b) - 1))
