"""march with options, force and flow energy a step: python mvo.py CASE H STEPS_A_CELL STEPS [key=val]"""
import sys, numpy as np, vform, scenes
from mv import case
for z in sys.argv[5:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
h, N, n = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); r = vform.path(case(sys.argv[1]), h, scenes.OFF, 1/N, n)
print(*sys.argv[1:], 'Fx', np.round(r['F'][:, 0, 0], 1), 'Fy', np.round(r['F'][:, 0, 1], 1), 'K', np.round(r['K'], 1), 'old K read again', np.round(r['Kw'], 1), flush=True)
