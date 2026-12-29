"""The map alone, no flow: least volume ratio where the grid is worn (one coat; 1.35 coats). python scan.py bend|arc|turn PAY.."""
import sys, numpy as np, scene3 as sc, still, bend
from march3 import March
pays = [float(v) for v in sys.argv[2:]] or [0., 1e-7, 1e-6, 1e-5]
import os; HC = float(os.environ.get('HC', '1'))
def one(half, h, pay, mh=.5): return March(dict(name='s', room=[8., 6., 6.], bodies=[sc.box('s', 1, (4, 3, 3), half)]), [1.], 10., None, h=h, near=(.05, .15), n=4, nr=3, mh=mh, pay=pay)
def low(M): return '%.2f %.2f' % (still.least(M, 1.), still.least(M))
if sys.argv[1] == 'arc':
    for R in (((3., 2., 1.5, 1.25, 1., .7) if HC == 1. else (1.5, 1.25, 1., .7))):
        for t in (.1, .3):
            S = sc.get('roll-1-%g-%g-None-0' % (t, R)); print('arc 4 long, radius %.2f thick %.1f |' % (R, t), ' ; '.join('pay %.0e: %s miss %.0e' % (p, low(M), m) for p in pays for M, m in [still.arc(S, dict(n=4, nr=3, h=HC, pay=p))]), flush=True)
if sys.argv[1] == 'bend':
    for half in ((2., 1., .15), (2., 1., .05)):
        for h in (1., .5):
            for lam in (8., 4., 2.):
                for ph in (0., np.pi / 2):
                    r = []
                    for p in pays:
                        M = one(half, h, p); B = M.m.bd[0]; c0 = B.c - B.X0; f = [9., 9.]; miss = 0
                        for K in np.arange(.1, 3.01, .1):
                            if K * half[2] > .45: break
                            B.c = B.X0 * 1.; Y = bend.bent(M.Xa, K, 2 * np.pi / lam, ph); B.c = B.X0 + B.fit(Y - M.Xa); d = still.least(M, 1.)
                            for i, z in enumerate((.3, 0.)):
                                if d < z and f[i] > 8: f[i] = K
                            if f[1] < 8: break
                            miss = np.abs(B.at(M.Xa)[0] - Y).max()
                        r.append('pay %.0e: under .3 at %.1f, folds at %.1f (miss %.0e)' % (p, *f, miss))
                    print('thick %.1f cell %.1f wave %.0f phase %.1f |' % (2 * half[2], h, lam, ph), ' ; '.join(r), flush=True)
if sys.argv[1] == 'turn':                          # a body turned stiffly in small told steps: the map must stay a turning
    for half in ((1., 1., 1.), (2., 1., .05)):
        for p in pays:
            M = one(half, 1., p); B = M.m.bd[0]; c = B.c.mean((0, 1, 2)); o = []
            for i in range(1, 91):
                a = np.pi / 90; x = B.at(M.Xa)[0] - c; C, S = np.cos(a), np.sin(a); v = x @ np.array([[C, 0, -S], [0, 1, 0], [S, 0, C]]) - x; B.c = B.c + B.fit(v); B.last = None
                if i % 30 == 0: o.append('%d deg: %s' % (2 * i, low(M)))
            print('turned', half, 'pay %.0e |' % p, ' ; '.join(o), flush=True)
