import sys, time, numpy as np
from g2 import *
from t2 import Q
for a in sys.argv[1:]:
    h, nt, ne, L, b0, grow, sub, ql = ([float(v) for v in a.split(',')]+[5.])[:8]; t0 = time.time(); P = Prob([Disc(RR, L, int(nt), int(ne), b0=b0, grow=grow) for _ in 'ab'], h, form='F3', sub=int(sub), ql=int(ql)); X = np.array([resist(P, pair(q), (0., 2000., 20000.)) for q in Q])
    np.save('x_F3_h%g_%d_%d_L%g_b%g_g%g_s%d_l%d.npy' % (h, nt, ne, L, b0, grow, sub, ql), X); print(a, 'unknowns', P.nu, 'room', P.nroom, 'points', P.np, 's %.0f' % (time.time()-t0), flush=True)
