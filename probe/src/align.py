"""a body whose sides lie exactly along the lattice (tilt 0) or nearly (tilt): a whole row of cells is born at once.  Step J at offset x, and slope jump, against x"""
import sys
from bf import *
Q = Quad(8); cache = {}; rg = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0); y0 = 6.2 + rg.random(); of = rg.uniform(0.9, 1.5, 4)
for tilt in [float(v) for v in sys.argv[1].split(',')]:
  for regs, nm in (((), 'one level'), (((4, 4, 8, 9),), 'levels')):
    me = Mesh(14, 14, regs); U = np.array([0.8, 0.6])
    for fm in sys.argv[2].split(','):
        F = lambda x: Sys(Pose(me, [polybody((6 + of[2] + x, y0), tilt + np.pi / 2 * np.arange(4), of)], 1.0, fm), Q, cache)
        # the left side stands at x = 6: moving right by x > 0 bares a strip of width x in column 5..6? no: in the column right of the line 6
        o = []
        for x in (1e-3, 1e-5, 1e-7, 1e-9):
            f = {k: F(k * x).drag(U)[0] for k in (-2, -1, 1, 2)}; n = np.linalg.norm(f[1]); o.append('%.0e: J %.1e k %.1e' % (x, np.linalg.norm(2 * (f[1] - f[-1]) - (f[2] - f[-2])) / n, np.linalg.norm(f[2] - f[1] - f[-1] + f[-2]) / x / n))
        S = F(1e-6); S.drag(U); d = S.K.diagonal(); k = np.where((d > 0) & S.ok)[0]; sc = 1 / np.sqrt(d[k]); e = np.linalg.eigvalsh(S.K[k][:, k].toarray() * sc[:, None] * sc)[0]
        print('tilt %.0e %-9s %-6s' % (tilt, nm, fm), ' | '.join(o), '| least eig at 1e-6 %.1e res %.0e' % (e, S.res), flush=True)
