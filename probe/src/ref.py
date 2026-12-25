"""Reference drag of bodies in the unit box, 2-D Stokes: rational least squares with poles crowded at corners (Goursat form)."""
import numpy as np


def poles(kind, p, n):
    """kind 'poly' (corner polygon) or 'disc' (centre c, r)"""
    if kind == 'disc': return np.array([])
    z = p[:, 0] + 1j * p[:, 1]; m = len(z); P = []
    W = min(abs(z[(k + 1) % m] - z[k]) for k in range(m))
    for k in range(m):
        a, b = z[(k - 1) % m] - z[k], z[(k + 1) % m] - z[k]; d = a / abs(a) + b / abs(b); d /= abs(d)
        P += [z[k] + d * .7 * W * np.exp(-3.6 * (np.sqrt(n) - np.sqrt(j))) for j in range(1, n + 1)]
    L = max(abs(z[(k + 1) % m] - z[k]) for k in range(m))
    if L > 1.5 * W:                       # poles along the middle line of a long box
        c = z.mean(); k = int(np.argmax([abs(z[(k + 1) % m] - z[k]) for k in range(m)])); t = (z[(k + 1) % m] - z[k]) / L
        P += list(c + t * np.linspace(-(L - W) / 2, (L - W) / 2, max(4, int(3 * L / W))))
    return np.array(P)


def bpts(p, nq, tiny=1e-9):
    z = p[:, 0] + 1j * p[:, 1]; m = len(z); out = []
    s = np.tanh(np.linspace(-9.5, 9.5, nq)); s = .5 * (s + 1)
    W = min(abs(z[(k + 1) % m] - z[k]) for k in range(m))
    for k in range(m):
        L = abs(z[(k + 1) % m] - z[k]); q = np.r_[s, (np.arange(int(8 * L / W)) + .5) / int(8 * L / W)] if L > 1.5 * W else s
        out.append(z[k] + (z[(k + 1) % m] - z[k]) * q)
    return np.concatenate(out)


def drag(shapes, mov=0, n=36, nq=260, deg=26, nl=14):
    """shapes: ('disc', c, r, a, th) or ('poly', pts). returns the 2 x 2 drag matrix of shape mov and the largest boundary misfit"""
    c0 = .5 + .5j; bd = []; box = np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]); Z = [bpts(box, 140)]; own = [np.full(len(Z[0]), -1)]
    P = []; cen = []; lau = []
    for k, s in enumerate(shapes):
        if s[0] == 'poly':
            z = bpts(s[1], nq); P.append(poles('poly', s[1], n)); cen.append(complex(*s[1].mean(0)))
        else:
            t = 2 * np.pi * np.arange(3 * nq) / (3 * nq); a = s[3] if len(s) > 3 else 1.; th = s[4] if len(s) > 4 else 0.
            z = complex(*s[1]) + np.exp(1j * th) * s[2] * (np.cos(t) + 1j * a * np.sin(t)); cen.append(complex(*s[1]))
            if a != 1:
                e = np.sqrt(abs(1 - a * a)) * s[2]; P.append(complex(*s[1]) + np.exp(1j * th) * (1 if a < 1 else 1j) * e * np.cos(np.pi * (np.arange(24) + .5) / 24))
            else: lau.append((complex(*s[1]), s[2]))
        Z.append(z); own.append(np.full(len(z), k))
    z = np.concatenate(Z); own = np.concatenate(own); zc = np.conj(z); cols = []
    F, dF, G1 = [], [], []                          # complex bases: f, f' and g'
    for j in range(deg + 1): F.append(((z - c0) / .75) ** j); dF.append(j * ((z - c0) / .75) ** max(j - 1, 0) / .75 if j else 0 * z)
    # reflected images outside the box help bodies near walls
    Pi = np.concatenate(P) if P else np.array([])
    dist = np.array([np.abs(z - p).min() for p in Pi]) if len(Pi) else np.array([])
    for p, d in zip(Pi, dist): F.append(d / (z - p)); dF.append(-d / (z - p) ** 2)
    for c, r in lau:
        for j in range(1, nl + 1): F.append((r / (z - c)) ** j); dF.append(-j / r * (r / (z - c)) ** (j + 1))
    F, dF = np.array(F).T, np.array(dF).T
    def col(f, df, g): w = zc * df + g; return np.r_[np.real(w - f), -np.imag(w + f)]
    zz = 0 * z; cs = []
    for k in range(F.shape[1]):
        for u in (1, 1j): cs.append(col(u * F[:, k], u * dF[:, k], zz)); cs.append(col(zz, zz, u * dF[:, k])) if k <= deg else cs.append(col(zz, zz, u * F[:, k]))
    for c in cen: cs.append(col(zz, zz, 1j / (z - c)))
    for p, d in zip(Pi, dist):
        for u in (1, 1j): cs.append(col(zz, zz, u * (d / (z - p)) ** 2))
    n0 = len(cs)
    for c in cen:
        lg = np.log(np.abs(z - c)) + 1j * np.angle(z - c)
        for u in (1, 1j): cs.append(col(u * lg, u / (z - c), -np.conj(u) * lg))
    A = np.array(cs).T; sc = np.linalg.norm(A, axis=0); sc[sc == 0] = 1
    m = own == mov; rhs = np.zeros((2 * len(z), 2)); rhs[:len(z), 0] = m; rhs[len(z):, 1] = m
    x = np.linalg.lstsq(A / sc, rhs, rcond=1e-14)[0]; mis = np.abs(A / sc @ x - rhs).max(); x = x / sc[:, None]
    return 8 * np.pi * x[n0 + 2 * mov:n0 + 2 * mov + 2] , mis


if __name__ == '__main__':
    from geo import box, disc
    c = (.47, .52)
    for nm, s in (('disc', ('disc', c, .15)), ('box', ('poly', box(c, .3, .2, .4))), ('plate', ('poly', box(c, .4, .02, .5)))):
        for n, d in ((20, 20), (36, 26), (50, 30)): R, e = drag([s], n=n, deg=d); print(nm, n, R.ravel(), '%.1e' % e)
