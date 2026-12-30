import sys, time, numpy as np, os
from g2 import *
Q = np.array([-.4, -.2, -.1, -.05, -.02, -.01, 0, .01, .02, .05, .1, .2, .4]); t0 = time.time()
def go(nt, ne, h, form='F2', qr=4, ql=5, L=.2, gap=GAP, Q=Q, dl=.5):
    n = 'x_%s_%d_%d_%g_%d%d_%g_%g_%g.npy' % (form, nt, ne, h, qr, ql, L, gap, dl)
    if os.path.exists(n) and len(np.load(n)) == len(Q): return np.load(n)
    P = Prob([Disc(RR, L, nt, ne, dl) for _ in 'ab'], h, form=form, qr=qr, ql=ql); X = np.array([resist(P, pair(q, gap), (0., 2000., 20000.)) for q in Q]); np.save(n, X); print(n, 'unknowns', P.nu, 'points', P.np, 's %.0f' % (time.time()-t0), flush=True); return X
if __name__ == '__main__':
    for a in sys.argv[1:]: v = a.split(','); go(int(v[0]), int(v[1]), float(v[2]), *(v[3:4] or ['F2']), *[int(z) for z in v[4:6]], *[float(z) for z in v[6:]])
