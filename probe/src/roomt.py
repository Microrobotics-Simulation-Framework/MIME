"""the walls' lines: do the split families hold what the full product holds beside one wall; volume of the points; counts"""
from form3 import *; from scene3 import Scene3; import sys
for n in ('box3-100', 'ball3-1000', 'joined-14'):
    S = Scene3('scenes3/%s.json' % n); w = S.d.get('welds') or []
    for wall in (1, 2): f = Form3(S.bodies, S.room, S.al, wall=wall, depth=2, welds=w); print(n, wall, 'ramps', len(f.ws)-1, f.parts, f.N, flush=True)
    f = Form3(S.bodies, S.room, S.al, depth=0, welds=w, kap=1.); f.points(S); print('points', f.npt, 'tets', f.ne, 'volumes', sum(f.vol)+0, 8*6*6-sum(b.vol for b in S.bodies if b.rigid), 'shell', f.t.round(3).tolist(), flush=True)
