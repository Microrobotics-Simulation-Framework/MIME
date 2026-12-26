"""parallel faces, dense step, gap through one and two cells: python lift.py H A gaps [key=val]  -> four least energies"""
import sys, numpy as np, vform, scenes
from wide import make
for z in sys.argv[4:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
h, a = float(sys.argv[1]), float(sys.argv[2])
for g in map(float, sys.argv[3].split(',')):
    po = vform.Pose(make('level', g), np.zeros((1, 3)), h, scenes.OFF, a, scenes.swirl if a else None); E = po.solve(np.eye(4)[:3] if a else np.eye(3), 3 if a else None); p = po.sp[0]; print('h %g a %g gap/h %.6f' % (h, a, g/h), np.round(E, 4), 'unknowns', len(p.act), 'rows', int(p.ok.sum()), 'unpaid %.0e' % p.unpaid, 'res %.0e' % p.res, flush=True)
