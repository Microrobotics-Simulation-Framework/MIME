"""geometries and job lists"""
import numpy as np, cases25 as C, geo as G


class Loop:
    """a closed curve given piece by piece: ('l', a, b) or ('a', centre, radius, angle, angle, sign)"""
    def __init__(s, p): s.p, s.th, s.side = p, 0., None
    def world(s, x): return np.asarray(x, float)


def wavy_box(x0, x1, y1, amp, wave, span, phase=0.):
    """box whose lower wall is y = amp cos(2 pi x / wave + phase) (1 - (x / span)^2)^3 for |x| < span, 0 outside"""
    k = 2 * np.pi / wave; n = max(8, int(np.ceil(2 * span / wave * 16))); x = np.linspace(span, -span, n + 1); q = 1 - (x / span) ** 2
    y = amp * np.cos(k * x + phase) * q ** 3; dy = -k * amp * np.sin(k * x + phase) * q ** 3 - 6 * x / span ** 2 * amp * np.cos(k * x + phase) * q ** 2
    P, T = np.stack([x, y], 1), -np.stack([1 + 0 * x, dy], 1); T /= np.hypot(*T.T)[:, None]; L = [(x0, 0), (x0, y1), (x1, y1), (x1, 0), (span, 0)]
    seg = [('l', a, b) for a, b in zip(L[:-1], L[1:])]
    for z in G.biarcs(P, T): seg.append(('l', tuple(z[2:4]), tuple(z[4:6])) if z[0] == 0 else ('a', tuple(z[2:4]), z[4], z[5], z[6], z[7]))
    seg.append(('l', (-span, 0), (x0, 0))); return dict(kind='wall', curves=[Loop(seg)], sides={}, velocity=(0., 0.))


def build(j):
    k, g = j['kind'], j['gap']; box = C.box(-18, 18, 0, 24)
    if k == 'cyl': b = [C.disc((0, 6 + g), 6.)]
    elif k == 'flat': b = [C.stadium(4., 1., (0, 1. + g))]
    elif k == 'ring':                                                    # cylinder of radius 6 in a cylinder, throat below
        Ro = j.get('Ro', 9.); b = [C.disc((0, 6 + g), 6.)]; box = dict(kind='wall', curves=[Loop([('a', (0, Ro), Ro, q * np.pi / 2, (q + 1) * np.pi / 2, -1.) for q in range(4)][::-1])], sides={}, velocity=(0., 0.))
    elif k == 'two':                                                     # radii 4 and 3 near a wall and near each other
        d = np.array([7 + g, 0.]); y1, y2 = 4 + g, 3 + g; b = [C.disc((-3., y1), 4.), C.disc((-3 + np.sqrt((7 + g) ** 2 - (y1 - y2) ** 2), y2), 3.)]
    elif k == 'corner': b = [C.disc((-12. + g, 6 + j.get('gap2', g)), 6.)]       # near two walls
    elif k == 'wavy': b = [C.disc((0, 6 + g), 6.)]; box = wavy_box(-18, 18, 24, j['amp'] * g, j['wave'] * g, j['span'], j.get('phase', 0.))
    return dict(motions={}, box=box, bodies=[C.rigid(q) for q in b])


J = lambda tag, kind, g, p, **k: dict(tag=tag, kind=kind, gap=float(g), pose=[float(z) for z in p], kw=k.pop('kw', {}), **k)
GEN = [(.21, .37, 0.), (.702832, .617203, .846583), (.058086, .341849, 1.074967)]
FINE = dict(K_max=14, rho=6.4, quint=0, off=0)                             # the placement rule's film levels
def at(p, h): return (p[0] / h, p[1] / h, p[2])
def small(): return [J('t', 'cyl', g, GEN[0], kw=dict(check=1)) for g in (.1, .01, 1e-3)]
SETS = dict(small=small)
HS = (1., .5, .25)
def shapes(names, gaps, poses=GEN[:2], tag='s'):
    o = []
    for k in names:
        for g in gaps:
            o += [J(tag, k, g, at(p, h), pi=i, kw=dict(h=h)) for h in HS for i, p in enumerate(poses)]
            o += [J('ref', k, g, GEN[1], pi=1, kw=dict(FINE, **z)) for z in (dict(), dict(gamma=4., kappa=16.))]
    return o
GAPS = (1., .3, .1, .03, .01, .003, 1e-3, 1e-4)
def first(): return [J('t', 'two', .01, GEN[1]), J('t', 'ring', .1, GEN[1]), J('t', 'flat', .001, GEN[1]), J('t', 'corner', .01, GEN[1]), J('ref', 'cyl', .01, GEN[1], kw=dict(FINE)), J('t', 'cyl', .1, at(GEN[1], .25), kw=dict(h=.25)), J('w', 'wavy', .1, GEN[1], amp=.3, wave=1., span=1.)]
def cyl(): return shapes(('cyl',), GAPS + (1e-5,), GEN)
def other(): return shapes(('ring', 'flat', 'two', 'corner'), GAPS)
SETS.update(first=first, cyl=cyl, other=other)
