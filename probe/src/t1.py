"""Throwaway check: which band functions exist and act, sideways case of launch g0 (left, dd = +-1e-5)."""
import numpy as np
from geo3 import wall_rig
N = 8; h = 1 / N
for dd in (1e-5, -1e-5):
    for var in ('Xf', 'Xbr'):
        R = wall_rig(N, var, 0.3, 0.0 + dd, 5 * h + 0.5 * h, n=7)
        o = R.solve()
        print(var, dd, 'drag %.8f' % o['S'][0, 0], 'nU nE nR', R.nU, R.nE, R.nR, 'npf', len(R.pf), 'tipcells', R.tipcells, 'alpha', R.alpha)
        if R.pf:
            uf = o['uf'][:, 0]
            for k, p in enumerate(R.pf):
                i = R.nU + R.ne0 + k
                print('   ', p[0], p[4], 'along %.5f %.5f' % (p[1], p[2]), 'across %.7f %.7f %.7f' % (p[5], p[6], p[7]), 'coef %.2e %.2e' % (uf[2 * i], uf[2 * i + 1]))
