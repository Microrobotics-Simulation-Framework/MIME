"""Two balls in unbounded slow flow: outside solutions of each ball, fitted to told speeds on both skins (least squares), ring by ring in the angle.
Told: any speed field; only its parts even or once-round matter for force and torque. Units: force / (6 pi), torque / (6 pi)."""
import numpy as np, sys
def leg(N, m, x):
    P = np.zeros((N + 2, len(x))); s = np.sqrt(1 - x * x); P[m] = 1. if m == 0 else s
    if m + 1 <= N + 1: P[m + 1] = (2 * m + 1) * x * P[m]
    for n in range(m + 1, N + 1): P[n + 1] = ((2 * n + 1) * x * P[n] - (n + m) * P[n - 1]) / (n - m + 1)
    return P
def basis(m, N, zc, R, rho, z, shell=1):
    """speeds (rho, phi, z parts) of outside solutions; part cos mf for rho and z, sin mf for phi. list of n"""
    dz = z - zc; r = np.hypot(rho, dz); x = dz / r; s = rho / r; P = leg(N, m, x); out = []; tag = []
    er = (s, x); et = (x, -s)
    for n in range(max(1, m), N + 1):
        nm = 1. / max(n, 1) ** m; f = nm * P[n] * (R / r) ** (n + 1); fr = -(n + 1) * f / r; dP = nm * (n * x * P[n] - (n + m) * P[n - 1]) / s; ft = dP * (R / r) ** (n + 1) / r
        fp = -m * f / rho                                    # d/dphi of cos, over rho  (times sin)
        g = np.array([fr * er[0] + ft * et[0], fp, fr * er[1] + ft * et[1]])
        out.append(g / n); tag.append((1, n))                # slope of a harmonic
        p = f; rr = np.array([rho, 0 * rho, dz])
        out.append(-(n - 2) / (2 * n * (2 * n - 1)) * r ** 2 * g + (n + 1) / (n * (2 * n - 1)) * rr * p); tag.append((3, n))
        if m:                                                # curl (r chi), chi ~ sin mf : = grad chi x r
            cr, ct, cp = fr, ft, m * f / rho                 # parts of grad chi: sin, sin, cos
            # (a x r): a = (cr er + ct et + cp ep), r = r er :  et x er = - ep, ep x er = et
            out.append(np.array([cp * r * et[0], -ct * r, cp * r * et[1]]) / n); tag.append((2, n))
        else:
            out.append(np.array([0 * r, -ft * r, 0 * r]) / n); tag.append((2, n))
    return np.array(out), tag
class Two:
    def __init__(s, gap, N, R=(1., 1.), nn=3):
        s.z = (-R[0] - gap / 2, R[1] + gap / 2); s.R = R; s.N = N; s.A = {}
        x, w = np.polynomial.legendre.leggauss(nn * N); s.w = w
        s.pt = [(R[b] * np.sqrt(1 - x * x), s.z[b] + R[b] * x) for b in (0, 1)]
        for m in (0, 1):
            C = []; s.tag = {}
            for b in (0, 1):
                L = [basis(m, N, s.z[b], R[b], *s.pt[c]) for c in (0, 1)]; C.append(np.concatenate([l[0] for l in L], 2)); tg = L[0][1]
            s.tg = getattr(s, 'tg', {}); s.tg[m] = tg; A = np.concatenate(C).reshape(2 * len(tg), -1).T; W = np.tile(np.sqrt(np.concatenate([w, w])), 3); A = A * W[:, None]; sc = np.linalg.norm(A, axis=0); s.A[m] = (A / sc, sc, W)
    def solve(s, speeds):
        """speeds: list of functions (ball, x [n,3]) -> [n,3]. Answer [k, 2 balls, 6] force and torque put INTO the water / 6 pi, about each middle"""
        nf = 8; f = 2 * np.pi * np.arange(nf) / nf; out = np.zeros((len(speeds), 2, 6)); s.res = 0; rhs = {}
        cyl = np.zeros((len(speeds), 2, nf, 3, len(s.w)))
        for k, sp in enumerate(speeds):
            for b in (0, 1):
                for q, a in enumerate(f):
                    rho, z = s.pt[b]; u = sp(b, np.stack([rho * np.cos(a), rho * np.sin(a), z], 1)); cyl[k, b, q] = [u[:, 0] * np.cos(a) + u[:, 1] * np.sin(a), -u[:, 0] * np.sin(a) + u[:, 1] * np.cos(a), u[:, 2]]
        # m = 0 ; m = 1 along x (rho, z even) ; m = 1 along y (turned by 90 degrees)
        for part, m, ph in (('z', 0, 0.), ('x', 1, 0.), ('y', 1, np.pi / 2)):
            A, sc, W = s.A[m]; c, si = np.cos(m * (f - ph)), np.sin(m * (f - ph)); nz = (1 / nf if m == 0 else 2 / nf)
            if m == 0: h = np.einsum('kbqan->kban', cyl) * nz
            else: h = np.stack([np.einsum('kbqn,q->kbn', cyl[:, :, :, 0], c), np.einsum('kbqn,q->kbn', cyl[:, :, :, 1], si), np.einsum('kbqn,q->kbn', cyl[:, :, :, 2], c)], 2) * nz
            y = (h.transpose(0, 2, 1, 3).reshape(len(speeds), -1) * W).T; X, _, rk, sv = np.linalg.lstsq(A, y, rcond=1e-15); s.res = max(s.res, abs(A @ X - y).max()); X = X / sc[:, None]; nt = len(s.tg[m])
            for b in (0, 1):
                for i, (kind, n) in enumerate(s.tg[m]):
                    if n == 1:
                        v = X[b * nt + i]; R2 = s.R[b] ** 2      # p = R^2 cos / r^2 = F.r / (4 pi r^3)
                        if kind == 3: out[:, b, {'z': 2, 'x': 0, 'y': 1}[part]] = 4 * np.pi * R2 * v / (6 * np.pi)
                        if kind == 2:                             # grad chi x r, chi = v R^2 (e.r)/r^3 : = v R^2 e x r / r^3 = Tq x r / (8 pi r^3)
                            out[:, b, {'z': 5, 'x': 4, 'y': 3}[part]] = 8 * np.pi * R2 * v / (6 * np.pi) * (1 if part != 'y' else -1)
        return out
def rigid(b0, k):
    def f(b, x, z=None):
        u = np.zeros_like(x)
        if b == b0:
            r = x - f.c[b]
            if k < 3: u[:, k] = 1
            else: e = np.zeros(3); e[k - 3] = 1; u = np.cross(e, r)
        return u
    return f
if __name__ == '__main__':
    np.set_printoptions(linewidth=160, precision=7, suppress=True)
    from at3 import told_speed
    for g in [float(a) for a in sys.argv[1].split(',')]:
        for N in [int(a) for a in sys.argv[2].split(',')]:
            T = Two(g, N); cs = [np.array([0, 0, z]) for z in T.z]
            sp = [(lambda b, x, b0=b0, k=k: told_speed(x, cs[b])[:, k] * (b == b0)) for b0 in (0, 1) for k in range(9)]
            R = T.solve(sp); print('gap', g, 'N', N, 'worst miss of speed (weighted)', T.res)
        M = R.reshape(18, 12)[[0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14]]; print('symmetric to', abs(M - M.T).max(), 'power>0', np.linalg.eigvalsh(M).min() > 0)
        for b0 in (0,): print(R[b0 * 9:b0 * 9 + 9].reshape(9, 12))
        np.save(('out/' if __import__('os').path.isdir('out') else '') + 'two_%g.npy' % g, R)
