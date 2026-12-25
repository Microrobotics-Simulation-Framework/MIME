"""Rigid limit: distance of the end state (places, turning) to the run with zero softness, same code path."""
import sys, numpy as np
import cases
for dim in (2, 3):
    for sch in ('C', 'C2'):
        for K in ('10', 'inf'):
            p = dict(cases.A, dim=dim, sch=sch, K=float(K), v=0., spin=1., T=4., nx=2 if dim == 2 else 1, ny=1); r = {}
            for e in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 0.):
                p['e'] = e; o, x = cases.run('block', p, .1); r[e] = (o, x)
            for e, (o, x) in r.items():
                print(dim, sch, K, 'softness %.0e' % e**2, 'dist %.3e' % np.abs(x - r[0.][1]).max(), 'per softness %.4f' % (np.abs(x - r[0.][1]).max() / e**2 if e else 0),
                      'E-1 %.1e' % (o['E'] - 1), 'up %.1e' % o['up'], 'pass', o['pmax'], 'bad', o['bad'], flush=True)
