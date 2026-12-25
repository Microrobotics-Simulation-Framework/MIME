"""control in time: a disc turning with changing speed in a still ring, against a one-dimensional spectral solve with the same steps; the mesh is another one every step"""
import sys, time, numpy as np, ref, iface
from fem import *
def exact(rho, dt, N, Om, a=.7, b=2., n=60):
    x = np.cos(np.pi * np.arange(n + 1) / n); c = np.r_[2, np.ones(n - 1), 2] * (-1) ** np.arange(n + 1); D = np.outer(c, 1 / c) / (x[:, None] - x + np.eye(n + 1)); D -= np.diag(D.sum(1)); r = (a + b) / 2 + (b - a) / 2 * x; D *= 2 / (b - a); L = D @ D + np.diag(1 / r) @ D - np.diag(1 / r ** 2); F = []
    def sol(al, f, om): A = L - al * np.eye(n + 1); g = -al * f; A[0] = 0; A[0, 0] = 1; g[0] = 0; A[-1] = 0; A[-1, -1] = 1; g[-1] = om * a; return np.linalg.solve(A, g)
    u = sol(0., 0 * r, Om(0))
    for k in range(1, N + 1): u = sol(rho / dt, u, Om(k * dt)); F.append(-2 * np.pi * a * a * ((D @ u)[-1] - u[-1] / a))
    return np.array(F)
if __name__ == '__main__':
    for rho, dt, N in ((100., 1 / 32, 24), (100., 1 / 512, 12), (10., 1 / 128, 12)):
        P = dict(v=[0, 0, 1.], a=[0, 0, .5], om=6.); sc = iface.scene('', '', iface.wall(iface.rect(-2, -2, 2, 2)), [iface.disc((0, 0), .7)], [P], rho); G = exact(rho, dt, N, lambda t: iface.rate(sc, t)[0, 2])
        for p, h, lay in ((3, .5, 6.), (4, .5, 4.), (6, .5, 4.)):
            t = time.time(); c = [0]
            def flow(sc, P, p, alpha=0., h=.5, **k): c[0] += 1; k.pop('eps', 0); return Flow(dict(room=('disc', (0, 0), 2.), bodies=[dict(shapes=[('disc', (0, 0), .7)], c=(0, 0))], mu=1., rho=rho), p, alpha, h=h * (1 - .23 * (c[0] % 3) / 2), **k)
            ref.flow = flow; r = ref.path(sc, h, dt=dt, steps=N, p=p, lay=lay); e = r['F'][:, 0, 2] - G; g = np.sqrt((G ** 2).mean()); print('rho %g dt 1/%d p%d lay %g n %d: worst error %.1e, largest change of it %.1e, side force %.1e, missed %d, %.1f s' % (rho, 1 / dt, p, lay, r['n'], abs(e).max() / g, abs(np.diff(e)).max() / g, abs(r['F'][:, 0, :2]).max() / g, r['miss'], time.time() - t), flush=True)
