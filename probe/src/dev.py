"""development scenes: dev.py NAME ORDERS_A ORDERS_B [SHRINK]"""
import sys, time, json, resource, numpy as np
from geom import Ellipsoid, Capsule, Box, Body
from upper3 import *
from d3geo import bodies
T = json.load(open('table.json')); nm = sys.argv[1]; oa, ob = (tuple(int(i) for i in a.split(',')) for a in sys.argv[2:4]); sh = float(sys.argv[4]) if len(sys.argv) > 4 else 0
if nm.startswith('conc'):
    a, b = 3., 7.; k = a / b; bd = [Body([Ellipsoid([.1, .2, .3], a)], [.1, .2, .3], a)]; cv = Ellipsoid([.1, .2, .3], b); mid = np.array([3.3, .2, .3]); L = int(nm[4:] or 0)
    f = 6 * np.pi * a * (1 - k**5) / (1 - 9 * k / 4 + 5 * k**3 / 2 - 9 * k**5 / 4 + k**6); t = 8 * np.pi * a / (1 - k**3); R = np.diag([f] * 3 + [t] * 3); err = 1e-12
else:
    q = T[nm]; c = q['geometry']; c = {**c, 'bodies': [b if 'parts' in b else dict(b, parts=[b]) for b in c['bodies']]}; bd = bodies(c); cv = Ellipsoid(c['cavity']['c'], c['cavity']['r']); R = np.array(q['R']); err = q['error']; gap = c.get('gap') or .1; L = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    mid = np.array(c['mid']) if 'mid' in c else None
    if mid is None: X = np.random.default_rng(0).uniform(-7, 7, (400000, 3)); 
    if mid is None and len(bd) == 1:                              # the place of the least gap to the cavity
        f, x = bd[0].farthest(cv.c); mid = x + .5 * (cv.r[0] - f) * (x - cv.c) / f
    elif mid is None: mid = .5 * (bd[0].centre + bd[1].centre)
t0 = time.time(); A = Points(bd, cv, mid, 1., L, 3., oa); t1 = time.time(); B = Points(bd, cv, mid, 1., L, 3., ob); t2 = time.time(); F = Field(A, B, sh).solve(A); t3 = time.time(); U = F.value(A); t4 = time.time(); V = F.value(B); t5 = time.time()
sc = np.sqrt(np.diag(R)); import scipy.linalg as sla; e = lambda M: (sla.eigvalsh(M, R) - 1)
print(nm, 'L', L, 'leaves', len(A.lv), 'points', A.n, B.n, F.info, 't %.0f %.0f %.0f %.0f %.0f' % (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4), 'peak %.1f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
print(' over the truth (err %.0e): diag' % err, np.round(100 * (np.diag(V) / np.diag(R) - 1), 4).tolist(), '% least, most motion', '%.2e %.2e' % tuple(e(V)[[0, -1]]), 'point change', '%.1e' % abs((V - U) / np.outer(sc, sc)).max(), flush=True)
