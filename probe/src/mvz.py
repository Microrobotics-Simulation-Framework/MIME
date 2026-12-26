"""the same march with the frozen second form (independent code): python mvz.py CASE H STEPS_A_CELL STEPS"""
import sys, numpy as np, zpot, scenes
from mv import case
h, N, n = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); r = zpot.path(case(sys.argv[1]), h, scenes.OFF, 1/N, n, count=0, tell=False)
print({k: np.shape(v) for k, v in r.items()}) if 'F' not in r else print('second form', *sys.argv[1:], 'Fx', np.round(np.array(r['F'])[:, 0, 0], 1), 'Fy', np.round(np.array(r['F'])[:, 0, 1], 1))
