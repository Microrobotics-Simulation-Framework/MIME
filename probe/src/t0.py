"""local checks of the pieces: spline derivatives, disc quadrature, symmetry."""
import numpy as np
from scipy.interpolate import BSpline
import vol2d as v
n = 8; t = v.knots(n); rng = np.random.default_rng(0); c = rng.standard_normal(n + 3)
x = rng.uniform(0.001, 0.999, 50); B0, B1, B2 = v.basis1d(n, x); s = BSpline(t, c, 3)
print('deriv check', abs(B0 @ c - s(x)).max(), abs(B1 @ c - s(x, 1)).max(), abs(B2 @ c - s(x, 2)).max())
for n in (8, 16, 32):
    x, y, w = v.disc_points(n, 0.513, 0.4931, 0.2)
    print(n, len(x), 'area err', w.sum() - np.pi * 0.04, 'x4 moment err', (w * ((x - .513) ** 4)).sum() - np.pi * 0.2 ** 6 / 8)
for mode in 'TV':
    m = v.Model(8, 0.513, 0.4931, 0.2, mode); M, E = m.mats(1, 10, 1, 1)
    print(mode, m.npsi, m.nz, 'sym', abs(M - M.T).max(), 'min eig M', np.linalg.eigvalsh(M.toarray()).min(),
          'eigs K low', np.sort(np.linalg.eigvalsh(m.K.toarray()[m.npsi:, m.npsi:]))[:3])
