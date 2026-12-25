"""Exact Stokes flow between two spheres (radius a moving in a fixed one of radius b), six motions, by multipoles about both
centres and least squares on both surfaces. Local frame: z along the line of centres, origin at the inner centre, outer centre at -e z.
u = grad(chi) + grad(x . B) - 2 B + curl(z psi), p = 2 div B, chi, psi and the parts of B harmonic."""
import numpy as np


def legendre(c, N):
    P = np.zeros((4, N + 1, len(c)))
    P[0, 0] = 1
    if N:
        P[0, 1], P[1, 1] = c, 1
    for n in range(1, N):
        P[0, n + 1] = ((2 * n + 1) * c * P[0, n] - n * P[0, n - 1]) / (n + 1)
        for k in (1, 2):
            P[k, n + 1] = P[k, n - 1] + (2 * n + 1) * P[k - 1, n]
    return P


def harm(X, N, m, R0, sing):
    """scaled solid harmonics of azimuthal order m (0, or 1 as cos phi) about the origin: values (N, n) and gradients (N, 3, n)."""
    r = np.sqrt((X**2).sum(1))
    c = X[:, 2] / r
    P = legendre(c, N)
    n = np.arange(N + 1)[:, None]
    lr = np.log(r / R0)
    R = np.exp(-(n + 1) * lr) if sing else np.exp(n * lr)
    dR = R / r * (-(n + 1) if sing else n)
    er = X / r[:, None]
    dc = -c[:, None] * er / r[:, None]                       # grad of c = z / r
    dc[:, 2] += 1 / r
    if m == 0:
        v = R * P[0]
        g = (dR * P[0])[:, None] * er.T[None] + (R * P[1])[:, None] * dc.T[None]
        return v, g
    s = 1 / np.maximum(n, 1)**2                              # keeps the sizes even
    H = s * R * P[1] / r * R0
    dH = (s * R0 * (dR / r - R / r**2) * P[1])[:, None] * er.T[None] + (s * R0 * R / r * P[2])[:, None] * dc.T[None]
    v = H * X[:, 0]
    g = dH * X[:, 0]
    g[:, 0] += H
    return v[1:], g[1:]


class Exact:
    def __init__(s, e, a=3.0, b=7.0, N=None):
        s.a, s.b, s.e = a, b, e
        z1 = ((b * b - a * a + e * e) / (2 * e) - e) if e > 1e-9 else 1e9
        rate = np.arcsinh(np.sqrt(z1**2 - a**2) / a)
        s.N = N or int(min(max(62 / rate, 40), 420))
        s.fit()

    def basis(s, X, kind, part=(0, 1)):
        """velocity (cols, 3, n) and pressure (cols, n); kind 'z', 'swirl', 'x'."""
        U, Q = [], []
        for j in part:
            sing = j == 0
            Y = X if sing else X + np.array([0, 0, s.e])
            R0 = s.a if sing else s.b
            if kind == 'swirl':
                v, g = harm(Y, s.N, 0, R0, sing)
                U.append(np.stack([g[:, 1], -g[:, 0], 0 * g[:, 0]], 1))
                Q.append(0 * v)
                continue
            fam = [('c', 0), (2, 0)] if kind == 'z' else [('c', 1), (0, 0), (2, 1)]
            for t, m in fam:
                v, g = harm(Y, s.N, m, R0, sing)
                if t == 'c':
                    U.append(g), Q.append(0 * v)
                else:
                    u = g * Y[:, t]
                    u[:, t] -= v
                    U.append(u), Q.append(2 * g[:, t])
        return np.concatenate(U), np.concatenate(Q)

    def surf(s, n):
        """collocation points, crowded towards the gap (theta = 0)."""
        t = (np.arange(n) + .5) / n
        th = np.pi * t**2 * (1.5 - .5 * t)
        ph = 2.399963 * np.arange(n) + .3
        E = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
        return s.a * E, s.b * E - np.array([0, 0, s.e])

    def fit(s):
        s.co, s.miss = {}, {}
        n = 4 * s.N
        X0, X1 = s.surf(n)
        Y0, Y1 = s.surf(n + 137)
        z = np.zeros
        for kind in ('z', 'swirl', 'x'):
            A = s.basis(np.concatenate([X0, X1]), kind)[0]
            sc = np.linalg.norm(A.reshape(len(A), -1), axis=1)
            sc[sc == 0] = 1
            M = (A.reshape(len(A), -1) / sc[:, None]).T

            def data(X, k):
                V = z((len(X), 3))
                if kind == 'z':
                    V[:, 2] = 1
                elif kind == 'swirl':
                    V[:, 0], V[:, 1] = -X[:, 1] / s.a, X[:, 0] / s.a
                elif k == 0:
                    V[:, 0] = 1
                else:                                        # spin about y
                    V[:, 0], V[:, 2] = X[:, 2] / s.a, -X[:, 0] / s.a
                return V
            ks = (0, 1) if kind == 'x' else (0,)
            rhs = np.stack([np.concatenate([data(X0, k), z((n, 3))]).T.ravel() for k in ks], 1)
            c = np.linalg.lstsq(M, rhs, rcond=1e-16)[0] / sc[:, None]
            s.co[kind] = c
            u = np.einsum('kin,kj->nij', s.basis(np.concatenate([Y0, Y1]), kind)[0], c)
            w = np.stack([np.concatenate([data(Y0, k), z((len(Y1), 3))]) for k in ks], 2)
            s.miss[kind] = float(abs(u - w).max())
        s.R = s.matrix()

    def matrix(s):
        """6 x 6 in the local frame, order Tx Ty Tz Rx Ry Rz, spins with surface speed 1."""
        a, N = s.a, s.N
        R = np.zeros((6, 6))
        R[2, 2] = 8 * np.pi * a * abs(s.co['z'][N + 1, 0])
        g, w = np.polynomial.legendre.leggauss(40)
        ph = 2 * np.pi * np.arange(8) / 8
        T, P = np.meshgrid(np.arccos(g), ph, indexing='ij')
        E = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
        W = np.repeat(w, 8) * np.pi / 4 * a * a

        def torque(kind, k):                                 # from the part singular inside the body
            A = s.basis(a * E, kind, (0,))[0]
            u = np.einsum('kin,k->ni', A, s.co[kind][:len(A), k])
            return 3 / a * (W[:, None] * np.cross(a * E, u)).sum(0)
        R[5, 5] = torque('swirl', 0)[2] / a
        f = -8 * np.pi * a * s.co['x'][N, :]                 # force along x by Tx and by Ry
        R[0, 0], R[0, 4] = f
        R[4, 0], R[4, 4] = torque('x', 0)[1] / a, torque('x', 1)[1] / a
        R[1, 1], R[3, 3] = R[0, 0], R[4, 4]
        R[1, 3], R[3, 1] = -R[0, 4], -R[4, 0]
        return R

    def field(s, X):
        """as raw(), the pressure read from its value at one point across the wide side (its constant is free in the fit)."""
        if not hasattr(s, 'p0'):
            s.p0 = s.raw(np.array([[0.1, 0.2, -(s.a + s.b + s.e) / 2]]))[1]
        U, P = s.raw(X)
        return U, P - s.p0

    def raw(s, X):
        """velocity (n, 3, 6) and pressure (n, 6) at local points, order as in matrix()."""
        n = len(X)
        U, Q = np.zeros((n, 3, 6)), np.zeros((n, 6))
        for kind, t in (('z', 2), ('swirl', 5)):
            A, q = s.basis(X, kind)
            U[:, :, t], Q[:, t] = np.einsum('kin,k->ni', A, s.co[kind][:, 0]), q.T @ s.co[kind][:, 0]
        G = np.array([[1., 0, 0], [0, 1, 0], [0, 0, 1]])
        A, q = s.basis(X, 'x')
        u = np.einsum('kin,kj->nij', A, s.co['x'])
        U[:, :, 0], U[:, :, 4] = u[:, :, 0], u[:, :, 1]
        Q[:, [0, 4]] = q.T @ s.co['x']
        # turn by 90 degrees about z: x -> y; spin about y -> spin about -x
        Rz = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        A, q = s.basis(X @ Rz, 'x')
        u = np.einsum('kin,kj->nij', A, s.co['x'])
        u = np.einsum('ab,nbj->naj', Rz, u)
        U[:, :, 1], U[:, :, 3] = u[:, :, 0], -u[:, :, 1]
        q = q.T @ s.co['x']
        Q[:, 1], Q[:, 3] = q[:, 0], -q[:, 1]
        return U, Q


def frame(d):
    """columns: local x, y, z in the lab."""
    t = np.eye(3)[int(np.argmin(abs(d)))]
    x = np.cross(t, d)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(d, x), d], 1)


if __name__ == '__main__':
    from geom import f_exact
    for e in (3.97, 3.9, 3.0, 2.0, .5):
        E = Exact(e)
        R, F = E.R, f_exact(e)
        print(e, 'N', E.N, 'wall miss', {k: '%.1e' % v for k, v in E.miss.items()}, 'Rzz/series-1 %.1e' % (R[2, 2] / F - 1), 'asym %.1e' % (abs(R - R.T).max() / abs(R).max()))
        print(np.round([R[2, 2], R[0, 0], R[0, 4], R[4, 0], R[4, 4], R[5, 5]], 6))
    # curl/pressure check: momentum by differences at a point
    E = Exact(3.0)
    x = np.array([[1.0, 3.4, 1.2]])
    h = 1e-3
    S = np.concatenate([x + h * k * v for v in np.eye(3) for k in (-1, 0, 1)])
    U, Q = E.field(S)
    U, Q = U.reshape(3, 3, 3, 6), Q.reshape(3, 3, 6)
    lap = ((U[:, 0] - 2 * U[:, 1] + U[:, 2]) / h**2).sum(0)
    gp = (Q[:, 2] - Q[:, 0]) / (2 * h)
    div = sum((U[i, 2, i] - U[i, 0, i]) / (2 * h) for i in range(3))
    print('momentum by motion', abs(lap - gp).max(0), abs(gp).max(0), abs(lap).max(0), 'div', abs(div).max())
