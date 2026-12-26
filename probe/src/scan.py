"""rest work numbers (slide, push, spin) while the gap passes one and two cells: python scan.py SHAPE H gaps [key=val]"""
import sys, numpy as np, near, vform, scenes
from wide import make, work
for z in sys.argv[4:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
F = near.FORMS['V']()
for g in map(float, sys.argv[3].split(',')): R = work(F, make(sys.argv[1], g), 1, float(sys.argv[2])); print(sys.argv[1], 'h', sys.argv[2], 'gap %.4f' % g, np.round(np.diag(R), 4), 'rows', F.info['rows'], 'unknowns', F.info['unknowns'], 'points', F.info['points'], 'res %.0e' % F.info['res'], flush=True)
