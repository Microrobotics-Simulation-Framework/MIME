"""First checks: derivatives, a free soft disc, tree against one frame."""
import numpy as np, sys, time
from mesh import *; from form import *; from ref import verlet
rng = np.random.default_rng(0)
for kind in ('N', 'F', 'lin'):
    A = np.ones(5); L = Law(kind, 1.0, np.array([1, .3, 1e-2, 1e-6, 0.]) if kind == 'N' else np.array([1, 1, .3, .1, .01]), A, 1); K0 = .3 * rng.normal(size=(5, 4)); L.start(K0)
    print(kind, 'touch', L.major(K0)[0] - L.true(K0))
    K = K0 + .2 * rng.normal(size=(5, 4)); v, g, H = L.major(K); d = rng.normal(size=(5, 4)); h = 1e-5
    print(' above', v - L.true(K), 'grad', (L.major(K + h * d)[0] - L.major(K - h * d)[0]) / 2 / h - (g * d).sum(),
          'hess', np.abs((L.major(K + h * d)[1] - L.major(K - h * d)[1]) / 2 / h - np.einsum('cij,cj->ci', H, d)).max(), 'psd', np.linalg.eigvalsh(H).min())
X, T, ring, rim = disc(4)
part = np.where(ring <= 2, 0, -1)
for form in 'MWT':
    B = Body(X, T, part, [1.0, 0.1], form, dt=.05); v = 0.5 * jr(B.X) + .1 * np.stack([B.X[:, 0] * B.X[:, 1], -B.X[:, 0] ** 2], 1) + .3 * jr(B.X) * (np.hypot(*B.X.T) < .6)[:, None]
    B.set(v); x0, v0 = B.world(); print(form, 'set', np.abs(v0 - v + (B.m[:, None] * v).sum(0) / B.m.sum()).max() if form != 'T' else np.abs(v0 - v).max())
    e = [sum(B.energy())]; t = time.time()
    for i in range(80): B.step(); e.append(sum(B.energy()))
    x, w = B.world(); print(' E', e[0], e[-1], 'up', np.diff(e).max(), 'L err', (B.m[:, None] * jr(x) * w).sum() / B.L - 1, B.log, B.spectrum(), 's', time.time() - t)
    if form == 'M': xM = x
    print(' vs M', np.abs(x - xM).max())
r, en = verlet(X, T, part, [1.0, 0.1], x0, v0, .002, 2000, 2000); print('ref', np.abs(r[-1] - x).max(), en)
