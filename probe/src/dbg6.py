import numpy as np
from bf import *
from dbg_setup import setup2
from audit import events, state
Q = Quad(8); me, body, c0, dr = setup2(504, 'square')
s = min((e[0] for e in events(me, body, c0, dr, .2)), key=lambda x: abs(x - 0.10230007864634545))
for f in ('BS', 'BW'):
    for x in (1e-12, 1e-14, 1e-15, 3e-16, 0.0, -3e-16, -1e-15, -1e-14):
        p = Pose(me, [polybody(c0 + (s + x) * dr, *body)], 1.0, f); S = Sys(p, Q, {}); F = S.drag((0.8, .6))[0]
        print(f, '%8.0e F %.8e n %d %d' % (x, F[0], S.nk, S.nr), 'leaf 99 wet', bool(p.wet[99]), float(S.area[99]) if p.wet[99] else None, [(ff, float(p.fd[ff]['l']), p.fd[ff]['bits'], float(p.wlen(ff))) for ff, _ in me.cf[99] if p.fd[ff]], [P.tolist() for P, _ in p.geo.get(99, [])], flush=True)
