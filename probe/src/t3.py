"""Check of the wedge functions: no-slip on both faces, biharmonic by finite differences, jets against differences."""
import numpy as np, zk
be = 0.75 * np.pi
for lam, fn in zk.wedge_modes(be):
    def S(x, y):
        r = np.hypot(x, y); th = np.arctan2(y, x)
        return r**(lam + 1) * fn(lam, th, be)
    # faces at theta = +-beta
    for sg in (1, -1):
        t = np.array([0.3, 0.7]); fx, fy = np.cos(sg * be), np.sin(sg * be); nx, ny = -fy, fx
        e = 1e-5
        print(lam, "face", sg, "value", S(t * fx, t * fy), "normal slope", (S(t * fx + e * nx, t * fy + e * ny) - S(t * fx - e * nx, t * fy - e * ny)) / (2 * e))
    # biharmonic at a fluid point, 13-point stencil
    x, y, h = 0.31, 0.12, 2e-2
    lap = lambda x, y: (S(x + h, y) + S(x - h, y) + S(x, y + h) + S(x, y - h) - 4 * S(x, y)) / h**2
    bi = (lap(x + h, y) + lap(x - h, y) + lap(x, y + h) + lap(x, y - h) - 4 * lap(x, y)) / h**2
    print(lam, "biharmonic", bi, "scale", S(x, y) / 0.33**4)
