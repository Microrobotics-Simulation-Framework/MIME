"""stokes_sphere (sl84, wave 84): the exact unbounded Stokes field of a rigid sphere, the reference for the slice's held solve.
Radius a, centre c, viscosity mu, fluid at rest at infinity [from memory: Stokes 1851; checked below, not by citation]:
  translation U:  u = A(r) U + B(r) (U.x) x,  A = 3a/4r + a^3/4r^3,  B = 3a/4r^3 - 3a^3/4r^5;  p = (3 mu a / 2) (U.x) / r^3
  rotation W:     u = a^3 (W x x) / r^3,  p = 0
  x = X - c, r = |x|. Drive wrench (what the body puts into the fluid): F = 6 pi mu a U, T = 8 pi mu a^3 W.
  CTL stokeslet: the translation field without its source doublet (the a^3 terms): the wrong-data control.
usage: python -I -B stokes_sphere.py selfcheck <out.json>
Self-checks (40 digits, mpmath): R1 the skin value; R2 div u; R3 the momentum residual mu lap u - grad p; R4 the analytic
gradient (the engine's float64 code path) against mp.diff; R5 the wrench by the traction's surface integral on r = a and r = 2
(Gauss-Legendre in cos(theta) x uniform phi, float64 from the analytic gradient) against the closed form; R6 the control: the
stokeslet field's skin value misses U (it must)."""
import sys, json, hashlib
import numpy as np


def field(X, c, mode, a=1.0, mu=1.0, kind='exact', grad=False):
    """float64, vectorised: u (n, 3), p (n,), and (grad) G[n, i, j] = d u_i / d x_j, for the unit rigid mode `mode` (0-2: translation
    e_k; 3-5: rotation e_k). kind 'stokeslet' drops the doublet (translation only)."""
    x = np.atleast_2d(np.asarray(X, float)) - np.asarray(c, float); r = np.linalg.norm(x, axis=1); e = np.zeros(3); e[mode % 3] = 1.0
    d = 0.0 if kind == 'stokeslet' else 1.0
    if mode < 3:
        A = 0.75 * a / r + d * 0.25 * a ** 3 / r ** 3; Bc = 0.75 * a / r ** 3 - d * 0.75 * a ** 3 / r ** 5; ux = x @ e
        u = A[:, None] * e + (Bc * ux)[:, None] * x; p = 1.5 * mu * a * ux / r ** 3
        if not grad:
            return u, p
        Ap = -0.75 * a / r ** 2 - d * 0.75 * a ** 3 / r ** 4; Bp = -2.25 * a / r ** 4 + d * 3.75 * a ** 3 / r ** 6
        G = (Ap / r)[:, None, None] * e[None, :, None] * x[:, None, :] + ((Bp / r) * ux)[:, None, None] * x[:, :, None] * x[:, None, :]
        G += Bc[:, None, None] * (x[:, :, None] * e[None, None, :] + ux[:, None, None] * np.eye(3)[None])
        return u, p, G
    wx = np.cross(e, x); u = a ** 3 * wx / r[:, None] ** 3; p = np.zeros(len(x))
    if not grad:
        return u, p
    Wm = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
    G = a ** 3 * (Wm[None] / r[:, None, None] ** 3 - 3 * wx[:, :, None] * x[:, None, :] / r[:, None, None] ** 5)
    return u, p, G


def wrench(c, mode, R, mu=1.0, a=1.0, n=48, kind='exact'):
    """drive force and torque about c = -int_{|x - c| = R} sigma n dA (n out of the body), sigma = -p I + mu (G + G^T)"""
    ct, wt = np.polynomial.legendre.leggauss(n); ph = np.arange(2 * n) * np.pi / n; T_, P_ = np.meshgrid(ct, ph, indexing='ij')
    st = np.sqrt(1 - T_ ** 2); nv = np.stack([st * np.cos(P_), st * np.sin(P_), T_], -1).reshape(-1, 3)
    w = (np.repeat(wt, 2 * n) * (np.pi / n)) * R ** 2; X = np.asarray(c) + R * nv
    u, p, G = field(X, c, mode, a=a, mu=mu, kind=kind, grad=True)
    sig = -p[:, None, None] * np.eye(3)[None] + mu * (G + np.swapaxes(G, 1, 2)); t = np.einsum('nij,nj->ni', sig, nv)
    return -(w[:, None] * t).sum(0), -(w[:, None] * np.cross(R * nv, t)).sum(0)


def selfcheck(out):
    import mpmath as mp
    mp.mp.dps = 40; a, mu = mp.mpf(1), mp.mpf(1)
    rng = np.random.default_rng(1851); pts = []
    for r in (1.0, 1.3, 2.0, 2.5, 3.7, 5.0, 9.0, 1.05):
        v = rng.standard_normal(3); pts.append(r * v / np.linalg.norm(v))
    c = np.array([0.317, 0.21, -0.13])

    def ump(xs, mode, kind='exact'):
        x = [mp.mpf(xs[k]) for k in range(3)]; r = mp.sqrt(sum(t * t for t in x)); e = [mp.mpf(0)] * 3; e[mode % 3] = mp.mpf(1)
        d = 0 if kind == 'stokeslet' else 1
        if mode < 3:
            A = 3 * a / (4 * r) + d * a ** 3 / (4 * r ** 3); B = 3 * a / (4 * r ** 3) - d * 3 * a ** 3 / (4 * r ** 5); ux = sum(x[k] * e[k] for k in range(3))
            return [A * e[k] + B * ux * x[k] for k in range(3)], 3 * mu * a * ux / (2 * r ** 3)
        wx = [e[1] * x[2] - e[2] * x[1], e[2] * x[0] - e[0] * x[2], e[0] * x[1] - e[1] * x[0]]
        return [a ** 3 * wx[k] / r ** 3 for k in range(3)], mp.mpf(0)

    def comp(mode, i, kind='exact'):
        return lambda x0, x1, x2: ump([x0, x1, x2], mode, kind)[0][i]
    res = dict(R1=0.0, R2=0.0, R3=0.0, R4=0.0, R6=None); worst = {}
    for mode in range(6):
        for P in pts:
            x0 = [mp.mpf(t) for t in P]; r = float(np.linalg.norm(P))
            # R1: skin value (rescale to r = a)
            if abs(r - 1.0) < 1e-12:
                u, _ = ump(P, mode); e = np.zeros(3); e[mode % 3] = 1
                ub = e if mode < 3 else np.cross(e, P)
                res['R1'] = max(res['R1'], max(abs(float(u[k]) - ub[k]) for k in range(3)))
            J = [[mp.diff(comp(mode, i), x0, tuple(int(j == k) for k in range(3))) for j in range(3)] for i in range(3)]
            div = J[0][0] + J[1][1] + J[2][2]; sc = max(abs(J[i][j]) for i in range(3) for j in range(3))
            res['R2'] = max(res['R2'], float(abs(div) / sc))
            lap = [sum(mp.diff(comp(mode, i), x0, tuple(2 * int(j == k) for k in range(3))) for j in range(3)) for i in range(3)]
            pf = lambda x0_, x1_, x2_: ump([x0_, x1_, x2_], mode)[1]
            gp = [mp.diff(pf, x0, tuple(int(j == k) for k in range(3))) for j in range(3)]
            # scale: the law's own terms, each second derivative and the pressure gradient in absolute value (run 1 used max(|mu lap|,
            # |grad p|, 1e-30), which is 0 for the rotlet: its 2.3e-11 was rounding over the 1e-30 floor; recorded as a slip)
            d2 = [sum(abs(mp.diff(comp(mode, i), x0, tuple(2 * int(j == k) for k in range(3)))) for j in range(3)) for i in range(3)]
            mom = max(abs(mu * lap[i] - gp[i]) for i in range(3)); msc = max(max(mu * d2[i] + abs(gp[i]) for i in range(3)), mp.mpf(10) ** -60)
            res['R3'] = max(res['R3'], float(mom / msc))
            _, _, G = field(np.asarray(P) + c, c, mode, grad=True)
            res['R4'] = max(res['R4'], float(max(abs(G[0, i, j] - float(J[i][j])) for i in range(3) for j in range(3)) / float(sc)))
    u, _ = ump([1.0, 0.0, 0.0], 1, 'stokeslet'); u2, _ = ump([0.0, 1.0, 0.0], 1, 'stokeslet')
    res['R6'] = dict(stokeslet_skin_at_e1=[float(t) for t in u], stokeslet_skin_at_e2=[float(t) for t in u2])
    R5 = {}
    for mode in range(6):
        for R in (1.0, 2.0):
            F, T = wrench(c, mode, R); ex = np.zeros(6); ex[mode] = 6 * np.pi if mode < 3 else 8 * np.pi
            got = np.r_[F, T]; R5['m%d_R%g' % (mode, R)] = float(np.abs(got - ex).max() / ex[mode])
    for mode in range(3):
        F, T = wrench(c, mode, 2.0, kind='stokeslet'); R5['ctl_stokeslet_m%d_R2' % mode] = float(np.abs(np.r_[F, T][mode] - 6 * np.pi) / (6 * np.pi))
    res['R5'] = R5
    lines = dict(R1=1e-15, R2=1e-30, R3=1e-28, R4=1e-14, R5=1e-13)
    ok = {k: bool(res[k] <= lines[k]) for k in ('R1', 'R2', 'R3', 'R4')}
    ok['R5'] = bool(max(v for k, v in R5.items() if not k.startswith('ctl')) <= lines['R5'])
    ok['R6'] = bool(abs(res['R6']['stokeslet_skin_at_e1'][1] - 1) > 0.1)       # the control must miss the skin value
    code = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()
    rec = dict(script_sha256=code, dps=40, results=res, lines=lines, ok=ok, all_ok=all(ok.values()))
    json.dump(rec, open(out, 'w'), indent=1, default=float); print(json.dumps(rec, default=float)[:3000])
    return rec['all_ok']


if __name__ == '__main__':
    if sys.argv[1] == 'selfcheck':
        sys.exit(0 if selfcheck(sys.argv[2]) else 1)
