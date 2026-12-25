"""Poses of the rig: a box 2 x 1, a moving block left, a held block right, a thin wall hanging from the top between them."""
from et4 import Rig, VAR

MOV = (0.41, 0.73, 0.29, 0.63, 1)
HELD = (1.31, 1.62, 0.36, 0.67, 2)


def wall_rig(N, var, toh, off, ytip, **kw):
    """Wall of thickness toh cells, left face at 1 + off cells, from ytip to the top (ytip <= 0: sealed)."""
    h = 1.0 / N
    x0 = 1.0 + off * h
    x1 = x0 + toh * h
    y0 = max(ytip, 0.0)
    tips = [(.5 * (x0 + x1), y0, 1)] if ytip > 0 else []
    opt = dict(VAR[var])
    opt.update(kw)
    if not tips and opt.get('keep'):
        tips = [(.5 * (x0 + x1), 0.0, 1)]
        opt['closed'] = True
    if not tips:
        opt.pop('enr', None)
    return Rig(N, 2.0, [MOV, HELD, (x0, x1, y0, 1.0, 0)], tips=tips, **opt)
