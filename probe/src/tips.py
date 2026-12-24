"""extra shapes: sharp notches, grooves, a flat film"""
import numpy as np, cases25 as C
def sharp(P, rad, c):
    K = C.Curve; got = []
    C.Curve = lambda L, *a: got.append(L) or L
    try: C.rounded(P, rad, c)
    finally: C.Curve = K
    return K([v for v in got[0] if not (v[0] == 'a' and v[2] == 0)], c)
B = C.box(-18, 18, 0, 24); Bo = C.box(-18, 18, 0, 24, left='t', right='t'); base = dict(letter='X', eq='stokes', motions=C._wallmotions)
def notch(w): return sharp([(-4, -3), (-w, -3), (0, 0), (w, -3), (4, -3), (4, 3), (-4, 3)], [1., .3, 0., .3, 1., 1., 1.], (0, 9))
def tipsource(x): r2 = (np.asarray(x)[..., 0] ** 2 + (np.asarray(x)[..., 1] - 9) ** 2) / .49; return np.where(r2 < 1, (1 - np.minimum(r2, 1)) ** 4, 0.)
def groove(w): return sharp([(-4, -3), (-w / 2, -3), (-w / 2, 0), (w / 2, 0), (w / 2, -3), (4, -3), (4, 3), (-4, 3)], [1., 0., 0., 0., 0., 1., 1., 1.], (0, 9))
two = sharp([(-4, -3), (-2, -3), (-.2, 0), (-.3, -3), (.3, -3), (.2, 0), (2, -3), (4, -3), (4, 3), (-4, 3)], [1.] + [0.] * 6 + [1., 1., 1.], (0, 9))
for n, w in (('n27', 1.5), ('n9', .5)):
    C.CASES[n] = dict(base, box=B, bodies=[C.rigid(notch(w))]); C.CASES[n + 's'] = dict(base, box=Bo, bodies=[C.rigid(notch(w))], motions=dict(flow={}), source=tipsource, P_left=0., P_right=0.)
for e in (3, 4, 5, 6): C.CASES[f'g{e}'] = dict(base, box=B, bodies=[C.rigid(groove(10. ** -e))])
C.CASES['flat5'] = dict(base, box=B, bodies=[C.rigid(C.stadium(4., 3., (0, 3 + 1e-5)))])
C.CASES['two'] = dict(base, box=B, bodies=[C.rigid(two)])
def oddtip(s):
    P = [(-1.1, -.1), (5.3, -.1), (5.3, 3.2), (-1.1, 3.2), (-1.1, 1.4), (.5 + s, .75), (-1.1, .1)]; return dict(base, box=C.box(-18.3, 18.3, -12.4, 12.4), bodies=[C.rigid(C.polygon(P), (2., 1.4))], split=[(0, 0)])
def make(n):
    """notch:w  groove:w  flat:g  odd:s  -> a case made on call"""
    if n in C.CASES: return
    k, z = n.split(':'); z = float(z); C.CASES[n] = dict(notch=lambda: dict(base, box=B, bodies=[C.rigid(notch(z))]), groove=lambda: dict(base, box=B, bodies=[C.rigid(groove(z))]), flat=lambda: dict(base, box=B, bodies=[C.rigid(C.stadium(4., 3., (0, 3 + z)))]), odd=lambda: oddtip(z))[k]()
    if k == 'odd' and z < 0: C.CASES[n] = dict(oddtip(-z), box=C.box(-18, 18, -12, 12))
