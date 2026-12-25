"""geometries and job lists"""
import numpy as np, cases25 as C, geo as G


class Loop:
    """a closed curve given piece by piece: ('l', a, b) or ('a', centre, radius, angle, angle, sign)"""
    def __init__(s, p): s.p, s.th, s.side = p, 0., None
    def world(s, x): return np.asarray(x, float)


def wavy_box(x0, x1, y1, amp, wave, span, phase=0.):
    """box whose lower wall is y = amp cos(2 pi x / wave + phase) (1 - (x / span)^2)^3 for |x| < span, 0 outside"""
    k = 2 * np.pi / wave; n = max(8, int(np.ceil(2 * span / wave * 10))); x = np.linspace(span, -span, n + 1); q = 1 - (x / span) ** 2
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
        e = j.get('gap2', g); y1, y2 = 4 + g, 3 + j.get('gap3', g); b = [C.disc((-3., y1), 4.), C.disc((-3 + np.sqrt((7 + e) ** 2 - (y1 - y2) ** 2), y2), 3.)]
    elif k == 'two2': b = [C.disc((-3., 5 + g), 5.), C.disc((-3 + np.sqrt((7 + g) ** 2 - 9.), 2 + g), 2.)]
    elif k == 'three':                                                   # three equal discs, each near the other two, far from the walls
        l = 5 + g; b = [C.disc((x, y), 2.5) for x, y in ((-l / 2, 10.), (l / 2, 10.), (0., 10 + l * np.sqrt(.75)))]
    elif k == 'pair': l = 5 + g / 2; b = [C.disc((-l, 12.), 5.), C.disc((l, 12.), 5.)]      # two discs face to face, far from the walls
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

WR = (dict(K_max=9, rho=1.6), dict(K_max=9, rho=3.2, gamma=4.))
def wavy():
    o = []
    for g, span in ((.1, 1.), (.01, .3)):
        for w in (8., 4., 2., 1., .5):
            for amp in (.3, .1) if w in (4., 1.) else (.3,):
                o += [J('w', 'wavy', g, at(GEN[1], h), pi=1, amp=amp, wave=w, span=span, kw=dict(h=h, quint=0, off=0)) for h in (1., .5, .25)]
                if w == 1.: o += [J('w', 'wavy', g, at(GEN[1], .125), pi=1, amp=amp, wave=w, span=span, kw=dict(h=.125, quint=0, off=0))]
                o += [J('ref', 'wavy', g, GEN[1], pi=1, amp=amp, wave=w, span=span, kw=dict(quint=0, off=0, **z)) for z in WR]
    return o
Q0 = dict(quint=0, off=0)
def sweep(): return [J('sweep', 'cyl', g, GEN[0], n=i, kw=Q0) for i, g in enumerate(np.geomspace(10., 1e-4, 321))]
EV = [s_ * e for e in (0., 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 2e-3, 3e-3) for s_ in ((1, -1) if e else (1,))]
def event(): return [J('event', 'cyl', g + e, (.21, y, 0.), g0=g, off=e, h=h, kw=dict(h=h, **Q0)) for h in (1., .5, .25) for g, y in ((.37, .37 / h), (.05, .05 / h)) for e in EV]
def path():
    t = np.linspace(-3, 3, 81); return [J('turn', 'corner', .01 * np.exp(z), GEN[0], gap2=float(.01 * np.exp(-z)), t=float(z), kw=Q0) for z in t] + [J('pass', 'two', .01 * np.exp(z), GEN[0], gap2=float(.01 * np.exp(-z)), gap3=.05, t=float(z), kw=Q0) for z in t]
SETS.update(wavy=wavy, sweep=sweep, event=event, path=path)

rs = np.random.default_rng(5150417)
FRESH = {k: [tuple(z) for z in rs.random((3, 3)) * [1, 1, np.pi / 2]] for k in ('cyl', 'ring', 'flat', 'two', 'corner', 'two2', 'three')}
def cyl2(): return shapes(('cyl',), (3.,) + GAPS + (1e-5,), FRESH['cyl'])
def other2(): return sum((shapes((k,), GAPS, FRESH[k][:2]) for k in ('ring', 'flat', 'two', 'corner', 'two2', 'three')), [])
def brk(): return [J('brk', 'wavy', g, GEN[1], amp=a, wave=w, span=sp, lat=l) for l in ('coarse', 'half', 'rule') for g, sp in ((.1, 1.), (.01, .3)) for w, a in ((8., .3), (4., .3), (2., .3), (1., .3), (.5, .3), (4., .1), (1., .1))]
SETS.update(cyl2=cyl2, other2=other2, brk=brk)
def deep(): return [dict(j, kw=dict(j['kw'], inner=1, **Q0)) for k in ('cyl', 'ring', 'flat', 'two', 'corner', 'two2', 'three') for j in shapes((k,), (1e-3, 1e-4), FRESH[k][:2])]
def brk2(): return [J('brk', k, g, GEN[1], lat=l) for l in ('coarse', 'rule') for k in ('two', 'two2', 'three') for g in (1., .1, .01, 1e-3)] + [J('brk', k, 1e-4, GEN[1], lat='rule') for k in ('flat', 'two')]
SETS.update(deep=deep, brk2=brk2)
def zoom(): return [J('pass', 'two', .01 * np.exp(z), GEN[0], gap2=float(.01 * np.exp(-z)), gap3=.05, t=float(z), kw=Q0) for z in np.linspace(1.6, 1.85, 126)]
SETS.update(zoom=zoom)
def cut(): return zoom()[::2] + path()[81:] + sum((shapes((k,), (1., .1, .01, 1e-3), FRESH[k][:1], tag='s') for k in ('two', 'two2', 'three')), [])
SETS.update(cut=cut)
POS = [(.05, .41, 0.), (.37, .41, 0.), (.5, .0, 0.), (.93, .41, .4), (0., .41, 0.)]                  # the narrowest place in the cell
def pair():
    o = []
    for g in (.3, .1, .03, .01, 1e-3, 1e-4, 1e-6):
        o += [J('s', 'pair', g, p, pi=i, kw=dict(h=h, inner=1, **Q0)) for h in HS for i, p in enumerate(POS)] + [J('ref', 'pair', g, POS[1], pi=1, kw=dict(FINE, inner=1))]
    return o
SETS.update(pair=pair)


GAPF = (1., .1, .01, 1e-3, 1e-4); ALLK = ('cyl', 'ring', 'flat', 'two', 'corner', 'two2', 'three')
def f0(): return [J('s', k, .01, FRESH[k][0], pi=0, kw=dict(h=1.)) for k in ('two2', 'three', 'cyl', 'flat')]
def f1():
    o = [J('s', k, g, at(p, h), pi=i, kw=dict(h=h)) for h in HS for k in ALLK for g in GAPF for i, p in enumerate(FRESH[k][:2])]
    return o + [J('s', 'pair', g, p, pi=i, kw=dict(h=h)) for h in HS for g in (.3, .01, 1e-3, 1e-4, 1e-6) for i, p in enumerate(POS[:4:2])]
def f2(): return [j for j in wavy() if j['tag'] == 'w' and j['amp'] == .3 and j['kw']['h'] >= .25 and j['wave'] < 8]
for j_ in ('f0', 'f1', 'f2'): SETS[j_] = globals()[j_]
FN = dict(K_max=14, rho=6.4)
def f3(): return [J('ref', k, g, GEN[1], pi=1, kw=dict(FN, **z)) for k in ('two2', 'three', 'flat', 'two') for g in GAPF for z in (dict(), dict(gamma=4., kappa=16.))]
SETS['f3'] = f3


def rect(a, b, c, th):
    """sharp rectangle; its twin with corners of radius 1e-4 serves the ring integral only (a corner's fan of normals)"""
    P = [(-a, -b), (a, -b), (a, b), (-a, b)]; r = C.rigid(C.rectangle(a, b, c, th)); r['ring'] = C.rounded(P, [1e-4] * 4, c, th); return r
def lowest(a, b, th): return a * abs(np.sin(th)) + b * abs(np.cos(th))
def oblique(a, t, y, th, x=0.): return C.rigid(C.stadium(a, t, (x, y + a * abs(np.sin(th)) + t), th))
_build = build
def build(j):
    k, g = j['kind'], j['gap']; box = C.box(-18, 18, 0, 24)
    if k == 'rect': th = j['tilt']; b = [rect(4., 2., (j.get('x', 0.), g + lowest(4., 2., th)), th)]
    elif k == 'rectdisc': b = [rect(4., 2., (0., 2 + g), 0.), C.disc((0., 4 + 2 * g + 2.5), 2.5)]                      # a disc over the flat top of a box
    elif k == 'edges': b = [rect(3., 2., (-3. - g / 2, 10.), 0.), rect(3., 2., (3. + g / 2, 13.), 0.)]                  # two boxes side by side, the film between their edges is one half as long
    elif k == 'ord':
        q = j['q']; b = {'disc': lambda: [C.disc((q[0], g + q[1]), q[1])], 'stad': lambda: [oblique(q[1], 1., g, q[2], q[0])], 'rect': lambda: [rect(q[1], 1.5, (q[0], g + lowest(q[1], 1.5, q[2])), q[2])],
            'duo': lambda: [C.disc((-q[1] - g / 2 + q[0], g + q[1]), q[1]), C.disc((2.5 + g / 2 + q[0], g + 2.5 + q[2]), 2.5)]}[j['sub']]()
        return dict(motions={}, box=box, bodies=[z if isinstance(z, dict) else C.rigid(z) for z in b])
    else: return _build(j)
    return dict(motions={}, box=box, bodies=[z if isinstance(z, dict) else C.rigid(z) for z in b])
rb = np.random.default_rng(220615)
BP = [tuple(z) for z in rb.random((4, 3)) * [1, 1, np.pi / 2]]; FN1 = dict(FN, gamma=4., kappa=16.)
def g1():
    o = []
    for g in (1., .1, .01, 1e-3):
        for k, q in (('rect', dict(tilt=0.)), ('rect', dict(tilt=.05)), ('rect', dict(tilt=np.pi / 4)), ('rectdisc', {}), ('edges', {})):
            o += [J('s', k, g, at(p, h), pi=i, kw=dict(h=h), **q) for h in HS for i, p in enumerate(BP[:2])] + [J('ref', k, g, GEN[1], pi=9, kw=FN1, **q)]
    return o
def g2():
    o = []
    for i in range(40):
        sub = ('disc', 'stad', 'rect', 'duo')[i % 4]; r = rb0[i]; g = float(1 + 3 * r[0]); q = [float(z) for z in (-4 + 8 * r[1], {'disc': 2 + 4 * r[2], 'stad': 2 + 2 * r[2], 'rect': 2 + 2 * r[2], 'duo': 2 + 3 * r[2]}[sub], r[3] * (1.5 if sub != 'duo' else 3.))]; p = tuple(rb0[i][4:] * [1, 1, np.pi / 2])
        o += [J('s', 'ord', g, p, sub=sub, q=q, n=i, kw=dict(h=h)) for h in (1., .5)] + [J('ref', 'ord', g, GEN[1], sub=sub, q=q, n=i, kw=FN1)]
    return o
rb0 = np.random.default_rng(99115).random((40, 7))
SETS.update(g1=g1, g2=g2)
def k1():
    o = [j for j in event() if j['h'] > .3] + path()[81:] + [dict(j, tag='zoom') for j in zoom()[::4]]
    return o + [J('clos', 'pair', g, POS[1], n=i, kw={}) for i, g in enumerate(np.geomspace(.3, 1e-6, 121))]
def k2():                                                                # a body's lowest point crosses a lattice line: two bodies
    return [J('event2', 'two2', .01 + e, (.21, .01 , 0.), off=e, kw={}) for e in EV]
SETS.update(k1=k1, k2=k2)
def f4():                                                                # the plain mean row kept: the cases that broke, and a few that did not
    o = [J('s', k, g, at(FRESH[k][i], h), pi=i, kw=dict(h=h)) for h in (1., .5) for k in ('corner', 'two2', 'three', 'two', 'flat', 'cyl') for g in (.1, .01, 1e-3) for i in (0, 1)]
    return o + [J('s', k, 1., FRESH[k][0], pi=0, kw=dict(h=1.)) for k in ALLK]
SETS['f4'] = f4
def z1(): return [j for j in f1() if j['gap'] > 1e-5]
def z2(): return [j for j in g1() + g2() if j['tag'] != 'ref']
def z3(): return [dict(j, kw={k: v for k, v in j['kw'].items() if k == 'h'}) for j in f2()]
def z4():
    q = [j for j in event() if j['h'] == 1. and j['g0'] < .1] + k2() + path()[81::2] + [J('clos', 'pair', g, POS[1], n=i, kw={}) for i, g in enumerate(np.geomspace(.3, 1e-5, 81))]
    return [dict(j, kw=dict(sets='pmH')) for j in q]
SETS.update(z1=z1, z2=z2, z3=z3, z4=z4)
def k3():
    o = path()[81:] + [dict(j, tag='zoom') for j in zoom()[::4]] + [J('clos', 'pair', g, POS[1], n=i, kw={}) for i, g in enumerate(np.geomspace(.3, 1e-5, 101))]
    return [dict(j, kw=dict({k: v for k, v in j['kw'].items() if k == 'h'}, sets='pm')) for j in o]
SETS.update(k3=k3)
def z8():                                                                # the cases that stopped on an error in the local solve
    import z8list; return [SETS[s]()[i] for s, i in z8list.LIST]
SETS.update(z8=z8)
def z5(): return [dict(j, kw=dict(h=j['kw']['h'], sets='pm')) for j in sorted(f2(), key=lambda j: -j['kw']['h'])]
SETS.update(z5=z5)
