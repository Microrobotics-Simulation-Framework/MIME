# smoothness: forces along a path of places; what is left after a cubic fit on 9 places, at three spacings (a jump does not shrink with the spacing)
import sys, json, numpy as np
from form import solve; from scene import scene
for arg in sys.argv[1:]:
    o = dict(kv.split('=') for kv in arg.split(',')); var = o.pop('var'); at = [float(v) for v in o.pop('at').split(':')]; o['cond'] = 0
    for q0 in at:
        for st in (1e-2, 1e-4, 1e-6):
            q = q0+st*np.arange(9); F = []
            for v in q: p = dict(o); p[var] = repr(float(v)); R, i = solve(scene(p), p); F.append(np.diag(R))
            F = np.array(F); t = np.arange(9)/8; left = max(abs(F[:, k]-np.polyval(np.polyfit(t, F[:, k], 3), t)).max()/abs(F[:, k]).max() for k in range(3))
            print(json.dumps(dict(kind='slide', **o, var=var, at=q0, step=st, left=float(left), slope=[float(np.polyfit(q-q0, F[:, k], 2)[1]/F[0, k]) for k in range(3)])), flush=True)
