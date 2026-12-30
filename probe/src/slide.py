"""slide.py N PLACES PRESS START STEP: B carried sideways past A at gap .001 (B on the line y = 2 + gap); forces, counts"""
import sys, json, os
from gv import *
n, m, pr, x0, st = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5]); os.makedirs('out', exist_ok=True)
for i in range(m):
    A, B, R = scene(.001, 1., 0, n, dx=x0+i*st); F = Flow(A, B, R, 'V', 'cubic', press=pr); d = dict(n=n, press=pr, x=x0+i*st)
    for a in (0., 1280.): q = F.solve(a); d['F%g' % a] = np.diag(q['R']).tolist(); d.update(nv=q['nv'], np=q['np'], npts=q['npts'])
    open('out/slide_%s_%d_%g.jsonl' % (pr, n, st), 'a').write(json.dumps(d)+'\n')
