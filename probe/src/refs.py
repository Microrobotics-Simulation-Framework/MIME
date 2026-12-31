"""refs.py: fitted reference. python refs.py SCENE GAP POINT ... (gap in radii). Uses fem8, scene8, scene9 beside it."""
import sys, json, time, math, numpy as np
import scene9, fem8
from scene8 import Scene
R = .8; PI = math.pi
def scene(kind, g, a):
    fine = lambda m: scene9.disc(n=600, fine=(m, .5, .001 if g < .03 else .004)) if g < .03 else scene9.disc(n=1200)
    if kind == 'wall': B = [scene9.body(fine(-PI/2), (4.03, R+g*R))]
    else: n = .75*PI; N = np.array([math.cos(n), math.sin(n)]); c = np.array([4.15, 3.05])-N*(R+.0004)*.75; B = [scene9.body(fine(n), c), scene9.body(fine(n+PI), c+N*(2*R+g*R))]
    return Scene(dict(name='%s-%g-%g' % (kind, g, a), kind='film', room=[8., 6.], mu=1., rho=a, bodies=B, loads=scene9.loads(B)))
for s in sys.argv[1:]:
    kind, g, a = s.split(','); g, a = float(g), float(a); S = scene(kind, g, a)
    for f in (1.45, 1.):
        t = time.time(); M = fem8.mesh([b.outline for b in S.bodies], S.room, 3. if f == 1 else 2., 1. if f == 1 else f/1.45*1.4, a**-.5 if a else None)
        for fem8.DEL in (1e-7, 1e-6, 1e-5):
            F = fem8.Fem(S, M)
            if np.isfinite(F.P).all() and F.last < 1e-6: break
        X = scene9.resistance(S, F.P); print(json.dumps(dict(kind=kind, gap=g, a=a, f=f, tri=F.nt, last=F.last, R=X.tolist(), sec=round(time.time()-t))), flush=True)
