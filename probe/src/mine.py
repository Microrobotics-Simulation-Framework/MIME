"""mine.py: scenes by name, all from one seed; wrap() puts them behind cases.radius and cases.make.
B:I ball in a shell, radius 1 to 6.3, gap 0.3 to 0.003, 3 to 7 levels; V:I a wall passes a lattice vertex, edge or plane by 1e-2 to 1e-11; F:I shell with a film thinner than a cell; G:I films of an earlier set
th:P:I two boxes (one a plate every second time), th:D:I the same with 3, 5, 6, 7 nested regions at the gap, th:S:I one box or plate, th:Q:I throats, th:C:I channels with leaves inside"""
import os
import numpy as np
SEED = 81925
RAD = (1., 2., 3., 4.5, 5.5, 6.3)
DEEP = (3, 5, 6, 7)
FILM = ((.1, 0, .5), (.1, 1, .9), (.03, 0, .02), (.01, 1, .5), (.01, 0, .9), (.003, 0, .5))       # mean gap in outer cells, levels, shift of the ball over the mean gap


def gen(k, i):
    return np.random.default_rng((SEED, 'BVFPDSQC'.index(k), i))


def early(i):
    g = np.random.default_rng((361014, 4, i)); o = g.random(3); d = g.standard_normal(3)
    if i < 9:
        gap = (.3, .1, .03)[i % 3]
        return o - .5, d / np.linalg.norm(d), gap * (.02, .5, .9)[i // 3], (0, 1, 1)[i % 3], 7 - gap
    return o - .5, d / np.linalg.norm(d), 4 - (.003, .001, .0003)[(i - 9) % 3], (5, 6)[(i - 9) // 3], 3.


def radius(name):
    k, i = name.split(':')[0], int(name.split(':')[1])
    return float(gen('B', i).choice(RAD)) if k == 'B' else 7 - FILM[i][0] if k == 'F' else early(i)[4] if k == 'G' else 3.


def ball(name):
    import cases
    from geom import Rig
    k, i = name.split(':')[0], int(name.split(':')[1])
    if k == 'G':
        o, d, e, L, _ = early(i)
        return Rig(o, d, e, 1.0, L, 3.0)
    r = gen(k, i)
    if k == 'B':
        a = float(r.choice(RAD)); gap = 10.**(-.52 - 2 * r.random()); L = DEEP[i % 4] if i < 12 else (3, 4)[i % 2]
    d = r.standard_normal(3); d /= np.linalg.norm(d); off = .98 * (r.random(3) - .5)
    if k == 'B':
        return Rig(off, d, 7 - a - gap, 1.0, L, 3.0)
    if k == 'F':
        return Rig(off, d, FILM[i][0] * FILM[i][2], 1.0, FILM[i][1], 3.0)
    for t in range(300):
        off = r.random(3) - .5
        q = cases.born(off, d, ('vo', 'vi', 'ed', 'po')[i % 4], 10.**-(2 + 9 * r.random()), gap=(.3, .03, .01)[i % 3])
        if cases.inside(q) > 1e-3:
            return q
    raise ValueError(name)


def nest(mid, L, m=3.0):
    """the nested cubes of geom.Rig about mid, as boxrig takes them"""
    from geom import Rig
    q = Rig.__new__(Rig); org, n, o, out = np.array([-8.] * 3), [16], [np.zeros(3, int)], []
    for k in range(1, L + 1):
        hw, hp = m / 2**k, 1 / 2**(k - 1); lo = np.floor((mid - hw - org) / hp).astype(int); hi = np.ceil((mid + hw - org) / hp).astype(int); M = min(int((hi - lo).max()), n[-1]); lo = np.clip(lo, o[-1], o[-1] + n[-1] - M)
        out.append((tuple(lo), M)); o.append(2 * lo); n.append(2 * M)
    return out


def box(name):
    from boxrig import BoxRig, region
    k, i = name.split(':')[1], int(name.split(':')[2]); g = gen(k, i); w1, w2 = (.35 + .4 * g.random(3) for _ in 'ab')
    if k == 'S':
        c = -.3 + .6 * g.random(3)
        if i % 2: w1[int(g.integers(3))] = .06
        L, R = region('rt'[i % 2]); return BoxRig([(c - w1, c + w1)], L, R)
    if k in 'PD':
        gp = 10.**(-.5 - 2 * g.random()); ax = int(g.integers(3)); m = -.25 + .5 * g.random(3); c1, c2 = m.copy(), m + .3 * (g.random(3) - .5)
        if i % 2: w2[(ax + 1) % 3] = .05
        c1[ax], c2[ax] = m[ax] - gp / 2 - w1[ax], m[ax] + gp / 2 + w2[ax]; L, R = region('urht'[i % 4]) if k == 'P' else (DEEP[i], nest(m, DEEP[i])); return BoxRig([(c1 - w1, c1 + w1), (c2 - w2, c2 + w2)], L, R)
    w = 10.**(-.55 - 7.45 * (i + g.random()) / 10); asp = 1. if i % 2 else min(10.**g.random(), .9 / w); wy, wz = (w, w * asp) if g.random() < .5 else (w * asp, w); y, z = -1.6 + 2.2 * g.random(2)      # widths from 0.28 to 1e-8, one a tenth of the range
    if k == 'Q': t0, t1 = .25 + .65 * g.random(2); L, R = region('uh'[i // 2 % 2])
    else: j = i % 3; t0, t1 = (1.1 + .6 * g.random(2)) if j == 0 else (.55 + .4 * g.random(2)) if j == 1 else (.3 + .6 * g.random(2)); L, R = region('urt'[j])
    return BoxRig([((-t0, -9, -9), (t1, y, 9)), ((-t0, y + wy, -9), (t1, 9, 9)), ((-t0, y, -9), (t1, y + wy, z)), ((-t0, y, z + wz), (t1, y + wy, 9))], L, R)


def make(name):
    if name.startswith('th:W'): return wallplate(name)
    return box(name) if name.startswith('th:') else ball(name)


def wrap():
    import cases
    cases.radius, cases.make = lambda n: 3.0 if n.startswith('th:') else radius(n), make


def wallplate(name):
    """th:W:GAP:L a plate 2 x 2 x 0.5 over the floor of a room of 8, with L nested cubes round it"""
    from geom import Rig
    import boxrig
    q = name.split(':'); g, L = float(q[2]), int(q[3]); lo = np.array([-4.13, -3.91, -4.3]); hi = lo + 8; c = np.array([lo[0] + 4, lo[1] + 4, lo[2] + g + .25])
    org, n, o, out = np.array([-8.] * 3), [16], [np.zeros(3, int)], []
    for k in range(1, L + 1):
        hw, hp = 1 + (1.5 if k == 1 else (.75 if L < 4 else .85) / k), 1 / 2**(k - 1); a = np.floor((c - hw - org) / hp).astype(int); b = np.ceil((c + hw - org) / hp).astype(int); M = int((b - a).max()); a = np.clip(a, o[-1], o[-1] + n[-1] - M)
        out.append((tuple(int(x) for x in a), M)); o.append(2 * a); n.append(2 * M)
    return boxrig.BoxRig([(c - (1, 1, .25), c + (1, 1, .25))], L, out, lo=lo, hi=hi)
