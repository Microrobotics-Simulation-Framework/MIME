"""addwall.py: FADEcut, one step from rest beside a wall (unit speeds), on the judge's wall scenes: FILE.json ... at REST, FLAGSHIP, HARD, cells 1, .5, .25; prints the same line as one.py"""
import sys, json, math, time, numpy as np, scene9, os, resource
from two import held
from run9 import form
C = [float(c) for c in os.environ.get('CELLS', '1 .5').split()]
for f in sys.argv[1:]:
    d = json.load(open(f)); P = np.array(d['bodies'][0]['rest']); c = d['bodies'][0]['pose']['c']; box = len(P) == 4; e = P[1]-P[0]; th = math.atan2(e[1], e[0]) if box else 0.; k = dict(box=(float(np.hypot(*e)), float(np.hypot(*(P[2]-P[1]))))) if box else dict(R=float(np.hypot(*P[0])))
    for cell in C:
        for p in ('REST', 'FLAGSHIP', 'HARD'):
            t = time.time(); a = scene9.POINT[p]/.05
            try: s = form('box' if box else 'disc', cell, a, L=tuple(d['room']), **k); g = lambda V: held(s, (c[0], c[1], th), a, V); r = {w: np.asarray(g((*v, 0.)))[:2].tolist() for w, v in d['dirs'].items()}; r['turn'] = [float(g((0, 0, 1.))[2])]; x = dict(n=int(s.nun), pts=int(sum(s.npt)))
            except Exception as ex: r, x = None, dict(failed=repr(ex)[:200])
            print(json.dumps(dict(who='add', scene=os.path.basename(f)[:-5].replace('old-', ''), point=p, cell=cell, k={}, F=r, **x, sec=round(time.time()-t), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2))), flush=True)
