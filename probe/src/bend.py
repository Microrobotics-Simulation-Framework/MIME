"""How far may a sheet bend in the worn grid? No flow: exact constant-volume plane bends (curvature K cos(k X + ph), sheet's own thickness) are given to the body's map; read the least volume ratio
where the grid is worn (one coat w and to 1.35 w) and the map's own miss on the body.   python bend.py"""
import numpy as np, scene3 as sc
from march3 import March
from scipy.integrate import cumulative_simpson
def bent(X, K, k, ph):                              # midline by its angle; places across by constant volume: s - K s^2/2 = X3 -> s = (1 - sqrt(1 - 2 K X3))/K
    u = np.linspace(-2.2, 2.2, 8801); th = cumulative_simpson(K * np.cos(k * u + ph), x=u, initial=0); th -= np.interp(0, u, th); mx, mz = cumulative_simpson(np.cos(th), x=u, initial=0), cumulative_simpson(np.sin(th), x=u, initial=0); mx, mz = mx - np.interp(0, u, mx), mz - np.interp(0, u, mz); f = lambda v: np.interp(X[:, 0], u, v)
    a, c = f(th), K * np.cos(k * X[:, 0] + ph); s = 2 * X[:, 2] / (1 + np.sqrt(1 - 2 * c * X[:, 2])); return np.stack([f(mx) - s * np.sin(a), X[:, 1], f(mz) + s * np.cos(a)], 1)
def least(half, h, k, K, ph, mh=.5, near=(.05, .15)):
    b = sc.box('s', 1, (4, 3, 3), half); M = March(dict(name='s', room=[8., 6., 6.], bodies=[b]), [1.], 10., None, h=h, near=near, n=4, nr=3, mh=mh); B = M.m.bd[0]; g = [np.linspace(0 if d == 1 else -1, 1, 41 if d == 0 else 5 if d == 1 else 3) * (half[d]) for d in range(3)]; out = []
    r = []
    for K_ in K:
        B.c = B.X0 + B.fit(bent(M.Xa, K_, k, ph) - M.Xa); miss = np.abs(B.at(M.Xa)[0] - bent(M.Xa, K_, k, ph)).max()
        for reach in (1., 1.35):
            e = [np.linspace(-half[d] - reach * h, half[d] + reach * h, (61, 7, 31)[d]) for d in range(3)]; e[1] = e[1][e[1] >= 0]; Y = np.stack(np.meshgrid(*e, indexing='ij'), -1).reshape(-1, 3); r.append(float(np.linalg.det(B.at(Y)[1]).min()))
        r.append(float('%.1e' % miss))
    return r
if __name__ == '__main__':
    for half in ((2., 1., .15), (2., 1.5, .05)):
        for h in (1., .5):
            for lam in (4., 2.):
                for ph in (0., np.pi / 2):
                    K = [.2, .4, .6, .8, 1.]; r = least(half, h, 2 * np.pi / lam, K, ph); print('thick %.2f cell %.1f wave %.0f phase %.1f |' % (2 * half[2], h, lam, ph), ' '.join('K%.1f: %.2f %.2f (%.0e)' % (K[i], *r[3 * i:3 * i + 3]) for i in range(5)), flush=True)
