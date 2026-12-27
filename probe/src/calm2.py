"""The lattice slides under a fixed scene: largest change (%) of any drag number between neighbouring places, for steps of 1e-1 to 1e-5 cell, along a path; and the spread along the path."""
import sys, json
from lean2 import *
kw = dict(a.split('=') for a in sys.argv[2:]); kind, g, h = kw['kind'], float(kw['g']), float(kw['h']); f = lambda o, L, win: np.diag(Case(kind, g, h, L, win, D=float(kw.get('D', 0)), sh=(.37 + o, .21 + .6 * o), th=float(kw.get('th', 25)), rad=float(kw.get('rad', 4))).solve()[0]); Q = np.diag(REF[kind, g])
for L in map(int, kw['L'].split(',')):
    for win in map(int, kw.get('win', '0,1').split(',')):
        n = int(kw.get('n', 50)); A = np.array([f(.02 * i, L, win) for i in range(n + 1)]) / Q[None] if n else np.zeros((2, 3)); d = abs(np.diff(A, axis=0)).max(1) * 100; r = dict(kind=kind, g=g, h=h, L=L, win=win, mean=(100 * (A.mean(0) - 1)).round(3).tolist(), spread=(100 * np.ptp(A, axis=0)).round(4).tolist(), step_max=float('%.3g' % d.max()), step_med=float('%.3g' % np.median(d)), at=int(d.argmax()))
        # halve the interval of the largest step down to 1e-6 cell: a jump stays, a smooth change dies
        a, b = .02 * r['at'], .02 * r['at'] + .02; fa, fb = f(a, L, win), f(b, L, win); z = []
        for _ in range(14):
            m = (a + b) / 2; fm = f(m, L, win)
            if (abs(fm - fa) / Q).max() > (abs(fb - fm) / Q).max(): b, fb = m, fm
            else: a, fa = m, fm
            z.append(float('%.2g' % (100 * (abs(fb - fa) / Q).max())))
        r['halved'] = z; r['jump'] = z[-1]; open(sys.argv[1], 'a').write(json.dumps(r) + '\n'); print(r, flush=True)
