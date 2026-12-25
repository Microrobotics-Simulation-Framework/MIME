"""size of the snapped step against the cell size, the level edge at a fixed physical distance from the datum.  no args"""
import numpy as np
from lev1d import Line, theta_of
for R2 in (0.05, 0.09375, 0.15):
    for N in (8, 16, 32, 64, 128):
        H = 1.0 / N; ln = Line(N); J = []
        # every cell edge event in one cell of travel: solve just before and just after each change of the split set
        Xs = 0.40 + H * np.linspace(0, 1, 2001)
        th = [theta_of(X, N, R2, H, 'snap') for X in Xs]
        for k in range(1, len(Xs)):
            if (th[k] != th[k - 1]).any():
                Xm = 0.5 * (Xs[k] + Xs[k - 1])
                Fa = ln.step(Xm, th[k - 1], 'hard')['F']; Fb = ln.step(Xm, th[k], 'hard')['F']
                ua = ln.step(Xm, th[k - 1], 'hard')['u']; ub = ln.step(Xm, th[k], 'hard')['u']; d = ub - ua
                J.append((abs(Fb - Fa) / abs(Fb), float(np.sqrt(d @ ln.M @ d) / np.sqrt(ub @ ln.M @ ub))))
        Fr = Line(4 * N).step(0.45, np.ones(4 * N), 'hard')['F']; Fc = ln.step(0.45, theta_of(0.45, N, R2, H, 'snap'), 'hard')['F']
        J = np.array(J)
        print('edge at %.4f  N %3d  events %d  step of the read-out / F: largest %.2e   step of the field (mass norm) / field: largest %.2e   error of the read-out %.2e' % (R2, N, len(J), J[:, 0].max(), J[:, 1].max(), abs(Fc / Fr - 1)), flush=True)
