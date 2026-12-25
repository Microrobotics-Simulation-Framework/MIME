"""One linear wave, frequency w, step dt, y = w dt. Rule: work slope = mean slope + g (change - q0), q1 = r change + (1 - r) q0, for the stress (S) and for the rate (V).
rho = share of an unresolved wave left after a step (double root); rho 0 is the two-step backward formula, rho 1 the mean slope alone."""
import numpy as np
def coef(rho): a = (1 - rho) ** 2 / ((3 - rho) * (1 + rho)); q = a - rho ** 2 * (1 + a); return a / 2, 1 - q      # g, r
def amp(y, gs, rs, gv, rv):
    # state (e, v, P, Q); unknown d = e1 - e0; d = y (vm + gv (dv - Q)), dv = -y (em + gs (d - P))
    A = np.array([[1., -y * (.5 + gv)], [y * (.5 + gs), 1.]]); B = np.array([[0, y, 0, -y * gv], [-y, 0, y * gs, 0]]); D = np.linalg.solve(A, B)          # d, dv
    return np.array([D[0] + [1, 0, 0, 0], D[1] + [0, 1, 0, 0], rs * D[0] + [0, 0, 1 - rs, 0], rv * D[1] + [0, 0, 0, 1 - rv]])
def loss(N, *c):
    z = np.linalg.eigvals(amp(2 * np.pi / N, *c)); k = np.argmin(abs(np.angle(z) - 2 * np.pi / N)); return 100 * (1 - abs(z[k]) ** (2 * np.pi / np.angle(z[k]))), 100 * (np.angle(z[k]) * N / 2 / np.pi - 1)
if __name__ == '__main__':
    ys = np.logspace(-1, 6, 400)
    for rho in (0, .2, .3, .5, .7, .8, 1.):
        g, r = coef(rho); r = r if rho < 1 else 1.
        for both in (0, 1):
            c = (g, r, g * both, r); print('rho %.1f %s' % (rho, 'stress and rate' if both else 'stress only    '), 'g %.4f r %.3f' % (g, r), 'loss %% a period at 23, 46, 93: %.3f %.3f %.4f' % tuple(loss(N, *c)[0] for N in (23, 46, 93)), 'frequency off %.2f' % loss(46, *c)[1], 'left after a step at y=3,10,100,1e6: %s' % ' '.join('%.3f' % max(abs(np.linalg.eigvals(amp(y, *c)))) for y in (3, 10, 100, 1e6)))
    # F2: share w of the end slope, w = dt / (dt + T): g = w / 2, no memory (r = 0, P = 0)
    for name, w in (('F2 share at a compact body, y = 1.57 T-scaled', None),):
        print('F2, slender 20: loss at 23, 46, 93 by its formula pi^2 w / N: see SCORE; left after a step at y = 10, 100, 1e6, w -> 1:', [round(max(abs(np.linalg.eigvals(amp(y, .5, 0, 0, 0)[:2, :2]))), 4) for y in (3, 10, 100, 1e6)])
