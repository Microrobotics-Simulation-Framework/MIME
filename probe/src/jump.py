"""step of the answer when a lattice line passes an event: the middle of a slit, a lowest corner, a face"""
import sys, math, json
import numpy as np
import rim
A = (sys.argv[1] if len(sys.argv) > 1 else 'Pb,Mb:2*0d1000,Zb:2').split(',')
for kind, g, x0, name in (('chamber', .1, 2 + .05 / 2 ** .5, 'slit middle'), ('chamber', .1, 2., 'ledge face'), ('edge', .1, 3.0, 'middle of the film'), ('edge', .1, 2.92, 'plate face'), ('box5', .05, 2.2, 'lowest corner')):
    f = (-x0) % 1.
    R = {e: rim.run(kind, g, 1., 0., (f + e, .21), A)['res'] for e in (-2e-3, -1e-3, -1e-7, 1e-7, 1e-3, 2e-3)}
    for a in A:
        D = lambda p, q: float(abs(np.array(R[p][a]['R'])[1, 1] / np.array(R[q][a]['R'])[1, 1] - 1))
        r = dict(kind=kind, event=name, arm=a, step=D(1e-7, -1e-7), slope_l=D(-2e-3, -1e-3), slope_r=D(2e-3, 1e-3)); print(json.dumps(r), flush=True)
