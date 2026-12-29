"""what a loud refusal costs: least distance between outlines from the closeness the marks already use, and an inside test"""
from att import *
from core import Shape
import time
def near(sc, i, P):
    try: return sc.near_(i, P).min()
    except ZeroDivisionError: return 0.
def guard(sc, least):
    m = 1e9; ins = 0; n = 0
    for i, b in enumerate(sc.b):
        P = np.array([a+(c-a)*t for a, c in zip(b.P, np.roll(b.P, -1, 0)) for t in np.linspace(0, 1, 9)[:-1]]); n += len(P); m = min(m, near(sc, i, P))
        for j, c in enumerate(sc.b):
            if j != i: a, d = c.P, np.roll(c.P, -1, 0); s = (a[None, :, 1] > P[:, None, 1]) != (d[None, :, 1] > P[:, None, 1]); x = a[:, 0]+(P[:, None, 1]-a[:, 1])*(d-a)[:, 0]/np.where(d[:, 1] == a[:, 1], 1, d[:, 1]-a[:, 1]); ins += int(((s & (P[:, None, 0] < x-1e-13)).sum(1) % 2).sum())
        ins += int(((P < -1e-13) | (P > np.array(sc.room)+1e-13)).any(1).sum())
    return m, ins, n
for g in (1e-3, 1e-6, 0., -1e-6, -1e-2):
    for k in ('box', 'round'):
        if k == 'box': b = [Foot(boxshape(1.6, 1.2), Rigid((4.1, 2.3), 0), 100.), Foot(boxshape(1.2, 1.), Rigid((4.3, 2.9+g+.5), 0), 100.)]
        else: th = np.arange(400)*2*np.pi/400-np.pi/2; P = lambda R: np.c_[R*np.cos(th), R*np.sin(th)]; b = [Foot(Shape(-P(.8)), Rigid((4.1, 2.2), 0), 100.), Foot(Shape(P(.5)), Rigid((4.1, 3.5+g), 0), 100.)]
        sc = FScene(b, room=ROOM, pose=(), marks=()); t = time.time(); m, i, n = guard(sc, 0); print(k, 'gap %g' % g, 'least closeness %.2e' % m, 'points inside', i, 'of', n, '%.3f s' % (time.time()-t), flush=True)
