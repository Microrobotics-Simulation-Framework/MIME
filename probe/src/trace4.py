"""Reduced model of the plane over a layer of thin cut cells with unequal heights.  Unknowns: nodal normal values of a
continuous Q2 trace on n x n faces.  Energy: identity + sum over faces of (1 / e_f) (mean, x-moment, y-moment)^2.
Subspaces: vertex stars, optionally rows of faces.  Eigenvalues of (symmetric sweep) x (energy)."""
import numpy as np, scipy.linalg as sla
np.set_printoptions(linewidth=200, precision=3)
w = np.array([1, 4, 1]) / 6.0; xm = np.array([-1, 0, 1]) / 12.0
def model(n, ef):
    m = 2 * n; N = m * m; idx = lambda a, b: (a % m) * m + (b % m); A = np.eye(N)
    for i in range(n):
        for j in range(n):
            d = [idx(2 * i + a, 2 * j + b) for a in range(3) for b in range(3)]
            for cx, cy in ((w, w), (xm, w), (w, xm)):
                r = np.outer(cx, cy).ravel(); r = r / np.linalg.norm(r); A[np.ix_(d, d)] += np.outer(r, r) / ef[i, j]
    stars = [[idx(2 * i + a, 2 * j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)] for i in range(n) for j in range(n)]
    rx = [[idx(a, 2 * j + 1) for a in range(m)] for j in range(n)]; ry = [[idx(2 * j + 1, a) for a in range(m)] for j in range(n)]
    return A, stars, rx, ry
def spec(A, subs):
    N = len(A); inv = [(np.array(c), np.linalg.inv(A[np.ix_(c, c)])) for c in subs]
    X = np.zeros((N, N)); R = np.eye(N)
    for c, Ai in inv + inv[::-1]:
        dx = Ai @ (R[c] - A[c] @ X); X[c] += dx
    L = np.linalg.cholesky(A); return np.sort(np.linalg.eigvalsh(L.T @ ((X + X.T) / 2) @ L))
n = 8; ii, jj = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing='ij')
cases = {'uniform 1e-6': np.full((n, n), 1e-6), 'uniform 1e-3': np.full((n, n), 1e-3), 'tilt s 1e-2': 1e-9 + 1e-2 * ii, 'tilt s 1e-4': 1e-9 + 1e-4 * ii,
         'tilt both ways 1e-2, 3e-3': 1e-9 + 1e-2 * ii + 3e-3 * jj, 'curved 0.05 r^2': 1e-9 + 0.05 * ((ii - n / 2) ** 2 + (jj - n / 2) ** 2),
         'curved 0.005 r^2': 1e-9 + 0.005 * ((ii - n / 2) ** 2 + (jj - n / 2) ** 2)}
for name, ef in cases.items():
    A, stars, rx, ry = model(n, ef)
    for sname, subs in (('stars', stars), ('stars + rows x', stars + rx), ('stars + rows x and y', stars + rx + ry)):
        ev = spec(A, subs); print('%-26s %-22s under 0.05: %3d, least %.2e, next %s' % (name, sname, (ev < 0.05).sum(), ev[0], np.array2string(ev[1:5])), flush=True)
