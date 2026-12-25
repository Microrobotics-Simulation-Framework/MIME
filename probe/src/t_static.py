"""quasi-static path: second differences of the read-out at dX and dX/4.  args: N R2cells Wcells"""
import sys, numpy as np
from lev1d import Line, theta_of
N = int(sys.argv[1]); R2c = float(sys.argv[2]); H = 1.0 / N
for comp in ('plain', 'orth'):
    ln = Line(N, comp=comp)
    for arm, kind, mode, Wc in (('fixed', 'all', 'hard', 1), ('snap', 'snap', 'hard', 1), ('weight', 'ramp', 'hard', 1), ('fade W=1', 'ramp', 'fade', 1), ('fade W=1/4', 'ramp', 'fade', .25),
                                ('fade W=1/16', 'ramp', 'fade', 1 / 16), ('smooth W=1', 'smooth', 'fade', 1), ('smooth W=1/4', 'smooth', 'fade', .25), ('smooth2 W=1', 'smooth2', 'fade', 1)):
        o = []
        for dX in (H / 160, H / 640, H / 2560):
            Xs = 0.40 + dX * np.arange(int(round(3.2 * H / dX)) + 1)
            F = np.array([ln.step(X, theta_of(X, N, R2c * H, Wc * H, kind), mode)['F'] for X in Xs])
            o.append((np.abs(np.diff(F)).max(), np.abs(np.diff(F, 2)).max(), np.abs(F).mean()))
        print('%-5s %-13s d1 %.2e %.2e %.2e  d2 %.2e %.2e %.2e  ratios d2 %.2f %.2f  d2/F %.1e' % (comp, arm, o[0][0], o[1][0], o[2][0], o[0][1], o[1][1], o[2][1], o[0][1] / o[1][1], o[1][1] / o[2][1], o[2][1] / o[2][2]), flush=True)
