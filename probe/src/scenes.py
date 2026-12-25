"""twelve geometries for two flow solvers; every scene gives the outline (for the cut-cell solver) and the smooth weights (for the stream-function solver)"""
import numpy as np, cases25 as C, geo as G
from cases import Loop
BOX = (-18., 18., 0., 24.)
SPAN, POWER = 12., 6


def wave(x, d, amp, k):
    """amp cos(k x) (1 - (x / SPAN)^2)^POWER and its derivatives up to order d (0 to 4), by polynomials"""
    x = np.asarray(x, float); on = abs(x) < SPAN; u = np.where(on, x, 0.)
    e = np.polynomial.Polynomial([1., 0., -1 / SPAN ** 2]) ** POWER; out = 0.
    from math import comb
    for i in range(d + 1): out = out + comb(d, i) * (e.deriv(i)(u) if i else e(u)) * k ** (d - i) * np.cos(k * u + (d - i) * np.pi / 2)
    return np.where(on, amp * out, 0.)


def wavy_box(amp, length, per=24):
    k = 2 * np.pi / length; x0, x1, y0, y1 = BOX; x = np.linspace(SPAN, -SPAN, int(round(2 * SPAN / length * per)) + 1)
    y, dy = wave(x, 0, amp, k), wave(x, 1, amp, k); P, T = np.stack([x, y], 1), -np.stack([1 + 0 * x, dy], 1); T /= np.hypot(*T.T)[:, None]
    L = [(x0, 0), (x0, y1), (x1, y1), (x1, 0), (SPAN, 0)]; seg = [('l', a, b) for a, b in zip(L[:-1], L[1:])]
    for z in G.biarcs(P, T): seg.append(('l', tuple(z[2:4]), tuple(z[4:6])) if z[0] == 0 else ('a', tuple(z[2:4]), z[4], z[5], z[6], z[7]))
    seg.append(('l', (-SPAN, 0), (x0, 0))); return dict(kind='wall', curves=[Loop(seg)], sides={}, velocity=(0., 0.))


def ellipse(c, A, B, t, n=64):
    """ellipse by n pairs of arcs with the true tangents"""
    a = np.linspace(0, 2 * np.pi, n + 1); co, si = np.cos(t), np.sin(t); r = lambda x, y: np.stack([co * x - si * y, si * x + co * y], 1); T = r(-A * np.sin(a), B * np.cos(a)); T /= np.hypot(*T.T)[:, None]; P = np.array(c) + r(A * np.cos(a), B * np.sin(a)); P[-1], T[-1] = P[0], T[0]
    return Loop([('l', tuple(z[2:4]), tuple(z[4:6])) if z[0] == 0 else ('a', tuple(z[2:4]), z[4], z[5], z[6], z[7]) for z in G.biarcs(P, T)])


def scene(name, plant=1.):
    """dict: case (outline), bodies [(type, data)] with type disc (c, r), rect (c, a, b, angle), ellipse (c, A, B, angle); walls; swell (pair of bodies whose surfaces move out and in)"""
    lines = [(-18., 0., 1., 0.), (18., 0., -1., 0.), (0., 0., 0., 1.), (0., 24., 0., -1.)]; box = C.box(*BOX); swell = None; wave_ = None; ring = None
    if name.startswith('disc'): g = float(name[4:]); B = [('disc', (0., 6 + g), 6.)]
    elif name.startswith('ring'):
        g = float(name[4:]); B = [('disc', (0., 6 + g), 6.)]; ring = 9.
        box = dict(kind='wall', curves=[Loop([('a', (0, 9.), 9., q * np.pi / 2, (q + 1) * np.pi / 2, -1.) for q in range(4)][::-1])], sides={}, velocity=(0., 0.))
    elif name == 'box': a, t = 4., .3; B = [('rect', (0., 1. + a * (np.sin(t) + np.cos(t))), a, a, t)]
    elif name == 'ellipse': A, b, t = 7., 3.5, .4; B = [('ellipse', (0., 1. + np.hypot(A * np.sin(t), b * np.cos(t))), A, b, t)]
    elif name == 'two': g = .1; y1, y2 = 4 + g, 3 + g; B = [('disc', (-3., y1), 4.), ('disc', (-3 + np.sqrt((7 + g) ** 2 - (y1 - y2) ** 2), y2), 3.)]
    elif name == 'three': l = 5.1; B = [('disc', (x, y), 2.5) for x, y in ((-l / 2, 10.), (l / 2, 10.), (0., 10 + l * np.sqrt(.75)))]
    elif name.startswith('fin'): t = float(name[3:]); B = [('rect', (0., 12.), 6., t / 2, .3)]
    elif name == 'wavy': B = [('disc', (0., 7.), 6.)]; wave_ = (.3, 4.); box = wavy_box(*wave_); lines = lines[:2] + lines[3:]
    elif name == 'swell': B = [('disc', (-6., 12.), 4.), ('disc', (4., 12.), 3.)]; swell = (0, 1)
    else: raise ValueError(name)
    if plant != 1.: q = B[0]; B[0] = (q[0], q[1], *([q[2] * plant] if q[0] == 'disc' else [q[2] * plant, q[3] * plant, q[4]]))
    mk = dict(disc=lambda c, r: C.disc(c, r), rect=lambda c, a, b, t: C.rectangle(a, b, c, t), ellipse=ellipse)
    return dict(name=name, case=dict(motions={}, box=box, bodies=[C.rigid(mk[q[0]](*q[1:]), q[1]) for q in B]), bodies=B, lines=lines, wave=wave_, ring=ring, swell=swell, sharp=name == 'box' or name.startswith('fin'))


def corners(sc, f):
    """corners of the bodies in lattice axes, the outward bisector's angle there"""
    P, an = [], []
    for q in sc['bodies']:
        if q[0] != 'rect': continue
        (c, a, b, t) = q[1:]
        for p, r in ((a, b), (-a, b), (-a, -b), (a, -b)):
            P.append((c[0] + np.cos(t) * p - np.sin(t) * r, c[1] + np.sin(t) * p + np.cos(t) * r)); an.append(t + np.arctan2(np.sign(r), np.sign(p)) - f.a)
    return (f.X(np.array(P)), an) if P else (np.zeros((0, 2)), [])


def radii(r0, h, most):
    out = []
    for l in range(1, most + 1):
        r = r0 * 2. ** (-4 * l / 3)
        if r < h / 2 ** l: break
        out.append(r)
    return out


def strip(sc, f, opt):
    """an ellipse round the first body (half axes longer by r): (centre, cos, sin, half axis, half axis, levels), or nothing"""
    r, e = opt['strip'], opt['ends'] or opt['strip']
    if not r: return None
    q = sc['bodies'][0]; t = q[4] - f.a; return (f.X(np.array(q[1])), np.cos(t), np.sin(t), q[2] + e, q[3] + r, opt['levels'])


def tree_cells(s, h, P=None, rad=(), el=None):
    """uniform cells over the scene, one ring outside; cells within rad[l] of a corner, or in the ellipse el, are halved l + 1 times"""
    i0, i1 = np.floor(s.lo / h - 1e-9).astype(int) - 1, np.ceil(s.hi / h + 1e-9).astype(int) + 1
    C = [np.stack(np.meshgrid(np.arange(i0[0], i1[0]), np.arange(i0[1], i1[1]), indexing='ij'), -1).reshape(-1, 2)]
    for l in range(el[5] if el else len(rad)):
        H = h / 2 ** l; c = C[-1]
        if el: z = (c + .5) * H - el[0]; d = .7072 * H / min(el[3], el[4]); on = np.hypot((z[:, 0] * el[1] + z[:, 1] * el[2]) / el[3], (z[:, 1] * el[1] - z[:, 0] * el[2]) / el[4]) < 1 + d
        else: on = np.min([np.hypot(*np.maximum(np.maximum(c * H - p, p - c * H - H), 0).T) for p in P], 0) < rad[l]
        c = c[on]
        if not len(c): break
        C.append(np.concatenate([2 * c + np.array(q) for q in ((0, 0), (0, 1), (1, 0), (1, 1))]))
    return C
