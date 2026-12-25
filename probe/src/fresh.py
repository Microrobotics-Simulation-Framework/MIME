"""fresh cases, drawn from one seed.  A case: kind, par, pose, kw (options of the answer), pad.  shape(j) gives bodies (curves, centres) and the outer curve."""
import numpy as np, cases25 as C
from scipy.optimize import brentq
def gear(c, R, A, N, ph):
    a = np.pi / N; f = lambda r: (R + A - r)**2 + (R - A + r)**2 - 2 * (R + A - r) * (R - A + r) * np.cos(a) - 4 * r * r; r = brentq(f, 1e-9, .999 * R); Rb, Rh = R + A - r, R - A + r; S = []
    for k in range(N):
        t = ph + 2 * np.pi * k / N; B = np.array([np.cos(t), np.sin(t)]) * Rb; H = [np.array([np.cos(t + s * a), np.sin(t + s * a)]) * Rh for s in (-1, 1)]; w = [np.arctan2(*(h - B)[::-1]) for h in H]; w1 = w[0] + (w[1] - w[0]) % (2 * np.pi)
        S.append(('a', tuple(B), r, w[0], w1)); v = np.arctan2(*(B - H[1])[::-1]); t2 = t + 2 * a; B2 = np.array([np.cos(t2), np.sin(t2)]) * Rb; v2 = np.arctan2(*(B2 - H[1])[::-1]); S.append(('a', tuple(H[1]), r, v, v - (v - v2) % (2 * np.pi)))
    return C.Curve(S, c)
def wavy(x0, a, m, A):
    """left to right: m bumps from y = 0 to 2 A over |x - x0| < a"""
    p = 2 * a / m; r = ((p / 4)**2 + A * A) / (2 * A); f = np.arctan2(p / 4, r - A); h = np.pi / 2; S = [('a', (x0 - a, r), r, -h, -h + f)]
    for k in range(m): x = x0 - a + k * p; S += [('a', (x + p / 2, 2 * A - r), r, h + f, h - f), ('a', (x + p, r), r, -h - f, -h + f if k < m - 1 else -h)]
    return S
back = lambda S: [('l', s[2], s[1]) if s[0] == 'l' else ('a', s[1], s[2], s[4], s[3]) for s in S[::-1]]
def outer(low, x0=-18., x1=18., y1=24.):
    """box whose floor is the list `low`, left to right from (x0, .) to (x1, .)"""
    e = lambda s, i: np.array(s[1 + i]) if s[0] == 'l' else np.array(s[1]) + s[2] * np.array([np.cos(s[3 + i]), np.sin(s[3 + i])]); a, b = tuple(e(low[0], 0)), tuple(e(low[-1], 1))
    return C.Curve([('l', a, (a[0], y1)), ('l', (a[0], y1), (b[0], y1)), ('l', (b[0], y1), b)] + back(low))
def wavybox(p): w = wavy(p['wx'], p['wa'], p['m'], p['A']); return outer([('l', (-18., 0.), (p['wx'] - p['wa'], 0.))] + w + [('l', (p['wx'] + p['wa'], 0.), (18., 0.))])
def rect(a, b, th, x, gap): low = min(np.sin(th) * u + np.cos(th) * v for u in (-a, a) for v in (-b, b)); return C.rectangle(a, b, (x, gap - low), th)
def shape(j, move=0.):
    """bodies, outer curve; move: the first body is raised by this (a planted fault)"""
    k, p = j['kind'], j['par']; W = C.box(-18, 18, 0, 24)['curves'][0]; W = C.Curve(W.segs)
    if k == 'gear': B = [gear((0, p['gap'] + p['R'] + p['A'] + move), p['R'], p['A'], p['N'], p['ph'])]
    elif k == 'wwall':
        W = wavybox(p); B = [C.disc((p['x'], 2 * p['A'] + p['gap'] + p['R'] + move), p['R'])] if 'R' in p else [C.rectangle(p['a'], p['b'], (p['x'], 2 * p['A'] + p['gap'] + p['b'] + move))]
    elif k == 'cavity': n = 48; W = C.Curve([('a', (0, 0), p['Ro'], -2 * np.pi * i / n, -2 * np.pi * (i + 1) / n) for i in range(n)]); B = [C.disc((0, -(p['c'] - p['gap']) + move), p['Ro'] - p['c'])]
    elif k == 'multi': B = [C.disc((x, y + (move if i == 0 else 0)), r) for i, (x, y, r) in enumerate(p['d'])]
    elif k == 'rect': B = [rect(p['a'], p['b'], p['th'], 0., p['gap'] + move)]
    elif k == 'wedge': h, t = p['h'], np.tan(p['half']); B = [C.polygon([(0, -2 * h / 3), (h * t, h / 3), (-h * t, h / 3)], (0, p['gap'] + 2 * h / 3 + move), 0.)]
    elif k == 'step': W = outer([('l', (-18., 0.), (0., 0.)), ('l', (0., 0.), (0., p['h'])), ('l', (0., p['h']), (18., p['h']))]); s = p['side']; B = [C.disc((-(p['R'] + p['gap2']), p['R'] + p['gap'] + move), p['R'])] if s == 0 else [C.disc(((p['R'] + p['gap']) * np.cos(p['th']), p['h'] + (p['R'] + p['gap']) * np.sin(p['th']) + move), p['R'])]
    elif k == 'faces': B = [C.rectangle(p['a'], p['b'], (0, 6.)), C.rectangle(p['a2'], p['b2'], (p['x'], 6. + p['b'] + p['b2'] + p['gap'] + move))]; B = B[::-1]
    elif k == 'piston':
        if 'R' in p: w = p['R'] + .5 * (p['gap'] + p['gap2']); B = [C.disc((-w + p['gap'] + p['R'], 9. + move), p['R'])]
        else: w = p['a'] + .5 * (p['gap'] + p['gap2']); B = [C.rectangle(p['a'], p['b'], (-w + p['gap'] + p['a'], 9. + move))]
        W = C.Curve(C.box(-w, w, 0, 18)['curves'][0].segs)
    elif k == 'thread': B = [C.disc((0, p['R'] + p['gap']), p['R']), C.disc((p['R'] * np.cos(p['th']) + (p['gap2'] + p['r']) * np.cos(p['th']), p['gap'] + p['R'] + (p['R'] + p['gap2'] + p['r']) * np.sin(p['th'])), p['r'])]
    elif k == 'cyl': B = [C.disc((0, p['R'] + p['gap'] + move), p['R'])]
    else: raise ValueError(k)
    return B, W
def case(j, move=0.):
    B, W = shape(j, move); B = [C.rigid(b) for b in B]; mo = {}
    for b in range(len(B)): mo.update({f'x{b}': {b: ((1, 0), 0)}, f'y{b}': {b: ((0, 1), 0)}, f'w{b}': {b: ((0, 0), 1)}})
    return dict(letter='N', eq='stokes', motions=mo, axes=((1, 0), (0, 1)), report='F, T', box=dict(kind='wall', curves=[W], velocity=(0., 0.)), bodies=B)
def draw(seed):
    r = np.random.default_rng(seed); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(10**r.uniform(np.log10(a), np.log10(b))); P = lambda: [r.random(), r.random(), r.random() * 2 * np.pi]; o = []
    J = lambda tag, kind, par, pose=None, **k: o.append(dict(tag=tag, kind=kind, par=par, pose=[float(v) for v in (pose or P())], **k))
    def gearp(): R, g = u(1.5, 5.), lg(1e-3, 3e-2); return dict(R=R, gap=g, A=g * lg(.1, 1.5), N=int(r.integers(16, 72)), ph=-np.pi / 2 + u(0, .2))
    def wwp(flat):
        g = lg(4e-3, 3e-2) if flat else lg(5e-4, 1e-2); q = dict(gap=g, A=.5 * g * lg(.1, 1.5), m=int(r.integers(6, 40)), wx=u(-.3, .3), x=0.)
        if flat: a = u(.5, 1.5); q.update(a=a, b=u(.5, 1.5), wa=a * u(1.1, 1.6))
        else: R = u(1.5, 6.); q.update(R=R, wa=float(np.sqrt(2 * R * g) * u(3., 8.)))
        return q
    for i in range(13): J('gear', 'gear', gearp())
    for i in range(14): J('wavy wall', 'wwall', wwp(i % 3 == 0))
    for i in range(12): c = lg(.02, 1.5); J('cavity', 'cavity', dict(Ro=u(5., 10.), c=c, gap=c * max(lg(.03, 1.), 5e-4 / c)), pad=1)
    for i in range(13):
        n = 3 + i % 2
        while True:
            R = u(.8, 2.5); d = [(u(-4, 4), R + lg(1e-3, .5), R)]
            while len(d) < n:
                x, y, q = d[int(r.integers(len(d)))]; R = u(.6, 2.); g = lg(1e-3, .3); t = u(0, np.pi) if r.random() < .7 else u(.45, .55) * np.pi; d.append((float(x + (q + R + g) * np.cos(t)), float(y + (q + R + g) * np.sin(t)), R))
            if all(np.hypot(a[0] - b[0], a[1] - b[1]) - a[2] - b[2] > 9e-4 for k, a in enumerate(d) for b in d[:k]) and all(b[1] - b[2] > 9e-4 for b in d): break
        J('several', 'multi', dict(d=d))
    for i in range(16):
        k = i % 4
        if k == 0: J('corner', 'rect', dict(a=u(.8, 3.), b=u(.5, 2.), th=0. if i % 8 == 0 else lg(1e-3, .05), gap=lg(5e-3, .1)), kw=dict(K_max=8))
        if k == 1: J('corner', 'wedge', dict(h=u(1.5, 5.), half=u(.3, 1.2), gap=lg(3e-3, .1)), kw=dict(K_max=8))
        if k == 2: J('corner', 'step', dict(h=u(1., 5.), R=u(1., 3.), gap=lg(2e-3, .1), gap2=lg(2e-3, .1), side=(i // 4) % 2, th=u(.75, 1.) * np.pi / 2 if r.random() < .5 else u(.5, .9) * np.pi), kw=dict(K_max=8))
        if k == 3: J('corner', 'faces', dict(a=u(1., 2.5), b=u(.5, 1.5), a2=u(.6, 2.), b2=u(.5, 1.5), x=u(-2., 2.), gap=lg(5e-3, .1)), kw=dict(K_max=8))
    for i in range(12): J('throat', 'piston', dict(gap=lg(8e-3, .5), gap2=lg(8e-3, .5), **(dict(R=u(1., 5.)) if i % 2 else dict(a=u(1., 4.), b=u(.4, 1.5)))), kw={} if i % 2 else dict(K_max=8))
    for i in range(12):
        if i % 3 < 2: J('thin body', 'rect', dict(a=u(.8, 3.), b=lg(.01, .15), th=u(0, np.pi), gap=lg(.02, 3.)), kw=dict(K_max=8 if i % 3 == 0 else int(r.integers(1, 5))))
        else: J('thin body', 'thread', dict(R=u(2., 5.), gap=lg(1e-2, 2.), r=lg(.01, .12), gap2=lg(.01, .2), th=u(-.3, .9) * np.pi / 2), kw={} if i % 2 else dict(K_max=int(r.integers(2, 6))))
    for i in range(10): g = lg(5e-4, 1e-2); J('level change', 'cyl', dict(R=u(2., 6.), gap=g), [r.random(), -lg(1e-6, .3) * 2.**-6 if i % 2 else r.random(), 0. if i % 2 else lg(1e-3, .1)], kw=dict(K_max=int(r.integers(3, 7))))
    for i in range(10):
        k = i % 3; q = dict(rho=u(1.4, 3.)); J('coarse', *(('gear', gearp()) if k == 0 else ('wwall', wwp(False)) if k == 1 else ('cyl', dict(R=u(2., 6.), gap=lg(5e-4, .1)))), kw=q)
    for i in range(8):
        g = lg(1e-3, 3e-2); d = lg(1e-6, .3) * 2.**np.floor(np.log2(np.sqrt(4 * g) / 6.4)); J('line under', *(('gear', dict(gearp(), gap=g, A=.2 * g)) if i % 3 == 0 else ('wedge', dict(h=u(2., 5.), half=u(.6, 1.2), gap=g)) if i % 3 == 1 else ('cyl', dict(R=u(2., 6.), gap=g))), [r.random(), -d, 0.], kw=dict(K_max=8) if i % 3 == 1 else {}, off=float(d))
    for j in o:                                                                  # mended after the first run: at a step's edge an angle under a right angle puts the disc into the upper floor; mirrored
        if j['kind'] == 'step' and j['par']['side'] == 1 and j['par']['th'] < np.pi / 2: j['par']['th'] = np.pi - j['par']['th']; j['mended'] = 1
    for i, j in enumerate(o): j['case'] = i; j.setdefault('kw', {}); j.setdefault('pad', 0)
    return o
