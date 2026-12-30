"""en.py SCENE T=..: is any energy unseen? The flow at time T, its viscous loss and moving energy summed again with many more points"""
import sys, numpy as np, multi as m, sc
o = dict(v.split('=') for v in sys.argv[2:]); T = float(o.pop('T', .5)); dt = float(o.pop('dt', .05)); d = sc.load(sys.argv[1]); s, p, r, _ = sc.form(d, dict(o)); m.march2(s, dt, T, p, r); x = s.x; q = p(T); k0, f0 = m.KF, m.FAN; out = []
for gt, gs, gr, KF, FAN in ((s.gt, s.gs, s.gr, k0, f0), (12, 12, 14, 2 * k0, 2 * f0), (18, 18, 20, 3 * k0, 3 * f0)): s.gt, s.gs, s.gr, m.KF, m.FAN = gt, gs, gr, KF, FAN; M, K = s.assemble(q); out.append((x @ K @ x, x @ M @ x / 2))
print(sys.argv[1:], 'viscous loss, more points over own %.6f %.6f' % (out[1][0] / out[0][0], out[2][0] / out[0][0]), 'moving energy %.6f %.6f' % (out[1][1] / out[0][1], out[2][1] / out[0][1]), flush=True)
