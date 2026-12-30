"""discs of radius .8 and .32, least gap .0008: form nt ne h ring1 ring2"""
import sys, numpy as np
from g2 import *
f, nt, ne, h, L1, L2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *[float(v) for v in sys.argv[4:7]]; F3 = f == 'F3'; X = []
P = Prob([Disc(RR, L1, nt, ne, b0=.2 if F3 else .5, grow=1.12 if F3 else 1.), Disc(.4*RR, L2, nt, ne, b0=.2 if F3 else .5, grow=1.12 if F3 else 1.)], h, form=f, sub=8 if F3 else 1, qr=4 if F3 else 8, ql=10 if F3 else 9)
for q in (-.2, -.05, 0., .02, .1): X.append(resist(P, pair(q, R1=.4*RR), (0., 2000., 20000.))); print(q, P.nu, P.np, flush=True)
np.save('u_%s_%d_%d_%g_%g_%g.npy' % (f, nt, ne, h, L1, L2), np.array(X))
