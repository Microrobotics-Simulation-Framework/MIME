"""python cross.py H M key=value ..: change of energies (x, y, spin, old flow) and flow over a move of 1e-9 cell ACROSS each lattice event of the scenes, beside the same move just before it"""
import sys, numpy as np, scenes, vform as vel, t1
from vform import Form as Vel
h = float(sys.argv[1])
for z in sys.argv[2:]: k, v = z.split('='); vel.OPT[k] = type(vel.OPT[k])(float(v))
def events(mk):
    """travel s at which a corner of the body, or a level side, sits on a lattice line"""
    def f(s): sc, P, off = mk(s); from iface import placed; p = np.array(placed(sc, P)[0]['conv'][0]); return ((p-np.array(off))/h).ravel()
    s = np.linspace(0, 1, 198); F = np.array([f(x) for x in s]); o = []
    for j in range(F.shape[1]):
        for i in range(197):
            a, b = F[i, j], F[i+1, j]; n = np.round((a+b)/2)
            if (a-n)*(b-n) < 0:
                lo, hi = s[i], s[i+1]; sa = np.sign(a-n)
                for _ in range(60):
                    m = (lo+hi)/2
                    if np.sign(f(m)[j]-n) == sa: lo = m
                    else: hi = m
                o.append((round(lo, 10), 'corner %d %s' % (j//2, 'xy'[j % 2])))
    d = {}
    for a, b in sorted(o): d.setdefault(a, []).append(b)
    return d
for n in ('lift', 'side', 'split', 'along', 'corner', 'riseplate'):
    mk = scenes.MOVE[n]; y = t1.asker(Vel(), mk, h, 1e4)
    for s, w in events(mk).items():
        A, B, C = y(s-3e-9), y(s-1e-9), y(s+1e-9); f = lambda P, Q: ('%.1e' % np.abs(Q[0]/P[0]-1).max(), '%.1e' % (np.sqrt(((Q[1]-P[1])**2).sum((1, 2))/(P[1]**2).sum((1, 2))).max())); print(n, '%.4f' % s, 'across', *f(B, C), ' before', *f(A, B), ' ', '; '.join(w), flush=True)
