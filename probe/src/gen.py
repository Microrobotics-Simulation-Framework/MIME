"""fresh plane scenes in a closed square room, sides at -4 and 4. scene(seed, i) -> bodies (each a list of closed curves of lines ('l', p, q) and arcs ('a', centre, radius, a0, a1), solid on the left), pose of the lattice, notes.
A body is pushed up to its neighbour until the least distance is the wanted gap. Overlap and least distances are checked on the exact pieces."""
import numpy as np
from shape import Seg, within
KIND = ('tipwall', 'three', 'hidden', 'stack', 'fins', 'holes', 'lens', 'shallow', 'sizes', 'notch', 'gears', 'sickle', 'shards', 'hooks', 'halves'); TAU = 2 * np.pi
class Skip(Exception): pass
def rot(t): return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
def lu(r, a, b): return float(np.exp(r.uniform(np.log(a), np.log(b))))
def pg(V):
    V = np.asarray(V, float); W = np.roll(V, -1, 0); V = V if (V[:, 0] * W[:, 1] - W[:, 0] * V[:, 1]).sum() > 0 else V[::-1]; return [('l', V[k], V[(k + 1) % len(V)]) for k in range(len(V))]
def ds(c, R): return [('a', np.array(c, float), R, k * TAU / 4, (k + 1) * TAU / 4) for k in range(4)]
def back(C): return [('l', s[2], s[1]) if s[0] == 'l' else ('a', s[1], s[2], s[4], s[3]) for s in C[::-1]]
def mv(C, t=0., c=(0, 0)):
    M = rot(t); f = lambda p: M @ np.asarray(p, float) + c; return [('l', f(s[1]), f(s[2])) if s[0] == 'l' else ('a', f(s[1]), s[2], s[3] + t, s[4] + t) for s in C]
def mb(B, t=0., c=(0, 0)): return [mv(C, t, c) for C in B]
def segs(B, own=0): return [Seg(s[1], s[2], own=own) if s[0] == 'l' else Seg(c=s[1], R=s[2], a0=s[3], a1=s[4], own=own) for C in B for s in C]
def pts(B, d=.01): return np.concatenate([s.at(np.linspace(0, 1, max(3, int(s.L / d) + 2))) for s in segs(B)])
def dist(A, B, d=.01):
    return min(min(s.dist(pts(B, d)).min() for s in segs(A)), min(s.dist(pts(A, d)).min() for s in segs(B)))
def push(A, B, u, g):
    """move B from afar along -u until its least distance to A is g"""
    u = np.asarray(u, float); x = 9.
    for _ in range(400):
        d = dist(A, mb(B, 0, x * u), .02 if x > 1 else .004)
        if d - g < 1e-7: break
        x -= .98 * (d - g)
        if x < -9: raise Skip
    return mb(B, 0, x * u)
def slab(a, b, c=(0, 0), t=0.): return [mv(pg([(-a, -b), (a, -b), (a, b), (-a, b)]), t, c)]
def two(R1, R2, w, up):
    """two arcs over the chord from -w to w: upper bulges up; lower bulges down (up = 0) or up with the larger radius"""
    a = np.arcsin(w / R1); b = np.arcsin(w / R2); top = ('a', np.array([0., -R1 * np.cos(a)]), R1, np.pi / 2 - a, np.pi / 2 + a)
    low = ('a', np.array([0., -R2 * np.cos(b)]), R2, np.pi / 2 + b, np.pi / 2 - b) if up else ('a', np.array([0., R2 * np.cos(b)]), R2, 1.5 * np.pi - b, 1.5 * np.pi + b); return [[top, low]]
def make(k, r, j):
    n = KIND[k] if k < 15 else 'cusp' if k < 16 else 'plant'; g = lu(r, .002, .15); I = dict(kind=n, gap=g); T = r.uniform(0, TAU); c = r.uniform(-.6, .6, 2); B = []; put = lambda L: [mb(b, T, c) for b in L]; e = np.array([1., 0])
    if n == 'tipwall':                                   # a kite, one point at a wall of the room or at a slanted block, the wide end behind
        L, L2, w = r.uniform(.5, 1.6), r.uniform(.05, .8), lu(r, .04, .6); q = [pg([(0, 0), (L, w / 2), (L + L2, 0), (L, -w / 2)])]; I.update(w=w, L=(L, L2)); a = r.uniform(-1.1, 1.1)
        if j % 2: q = mb(q, a); m = pts(q).min(0)[0]; B = [mb(q, 0, (-4 + g - m, r.uniform(-1, 1)))]; B = [mb(b, s, (0, 0)) for s in [int(r.integers(4)) * TAU / 4] for b in B]
        else: A = slab(r.uniform(.05, .4), r.uniform(.4, 1.1), t=r.uniform(-.5, .5)); q = push(A, mb(q, a), e, g); B = put([A, mb(q, 0, (0, 0))])
    elif n == 'three':                                   # three corner blocks (one may have a round point) whose sides nearly meet in one spot
        while 1:
            s = np.sort(r.uniform(0, TAU, 3)); w = np.diff(np.r_[s, s[0] + TAU])
            if w.min() > .5 and w.max() < 3.: break
        G = [lu(r, .004, .12) for _ in range(3)]; I['gap'] = min(G); I['angles'] = w
        for a, b, h in zip(s, w, G):
            L, M = r.uniform(.4, 1.2, 2); m = a + b / 2; o = h / 2 / np.sin(b / 2) * np.array([np.cos(m), np.sin(m)]); B.append([pg([o, o + L * np.array([np.cos(a), np.sin(a)]), o + M * np.array([np.cos(a + b), np.sin(a + b)])])])
        B = put(B)
    elif n == 'hidden':                                  # a round face behind a flat one
        R = r.uniform(.2, 1.); th = lu(r, .01, .12); g2 = lu(r, .003, .1)
        if j % 2: a = r.uniform(.3, 1.2); P = slab(a, th / 2); D = [ds((r.uniform(-.8, .8) * a, -th / 2 - g2 - R), R)]; F = push(P, [ds((0, 0), r.uniform(.05, .4))] if j % 4 == 1 else slab(r.uniform(.2, .8), .15, t=r.uniform(-.3, .3)), (r.uniform(-.2, .2), 1), g); B = [P, D, F]; I.update(thick=th, gap2=g2)
        else:                                            # two plates with a window; the disc looks through it at a floor that is nearer to the disc than to the plates
            w = r.uniform(.5, 1.7) * R; y = R - np.sqrt(R * R - w * w / 4); h = r.uniform(.2, .9) * y; a = r.uniform(.3, .8, 2); x = w / 2 + g2; D = [ds((0, R), R)]; F = slab(r.uniform(.5, 1.3), .15, (0, -g - .15)); t2 = min(th, .5 * y)
            yb = max(0., h - t2 / 2); q = R - np.sqrt(max(R * R - x * x, 0)) - g2
            if q - t2 < -g + .3 * g: return None
            yb = r.uniform(-g + .3 * g, q - t2); B = [D, F, [pg([(x, yb), (x + a[0], yb), (x + a[0], yb + t2), (x, yb + t2)])], [pg([(-x, yb), (-x - a[1], yb), (-x - a[1], yb + t2), (-x, yb + t2)])]]; I.update(window=w, low=yb + g)
        B = put(B)
    elif n == 'stack':
        m = int(r.integers(3, 7)); y = 0.; G = []
        for q in range(m): b = lu(r, .01, .3); B.append([pg([(-(a := r.uniform(.3, 1.1)) + (s := r.uniform(-.4, .4)), y), (a + s, y), (a + s, y + b), (-a + s, y + b)])]); h = lu(r, .003, .2); G.append(h); y += b + h
        B = put([mb(b, 0, (0, -y / 2)) for b in B]); I.update(gap=min(G[:-1]), n=m)
    elif n == 'fins':                                    # two combs, one's fins in the other's slots
        m = int(r.integers(1, 4)); w = lu(r, .03, .3); s1, s2 = lu(r, .004, .12), lu(r, .004, .12); p = 2 * w * r.uniform(1, 1.6); wall = p - w - s1 - s2
        if wall < .02: return None
        d, z = r.uniform(.3, 1.2), lu(r, .01, .3); b1, b2 = r.uniform(.08, .3, 2); A = [(-wall, -b1), (m * p, -b1)]; x = m * p - 0.
        P = [(-wall, -b1), (m * p, -b1)]
        for q in range(m, 0, -1): P += [(q * p, d), (q * p - wall, d), (q * p - wall, 0), ((q - 1) * p, 0)]
        P += [(0, d), (-wall, d)]; F = [(0, d + z + b2), (0, d + z)]
        for q in range(m): F += [(q * p + s1, d + z), (q * p + s1, z), (q * p + s1 + w, z), (q * p + s1 + w, d + z)]
        F += [(m * p, d + z), (m * p, d + z + b2)]; F = [tuple(v) for v in F]; B = put([[mv(pg(P), 0, (-m * p / 2, -d / 2))], [mv(pg(F), 0, (-m * p / 2, -d / 2))]]); I.update(gap=min(s1, s2, z), fins=m, slot=(s1, s2, z), depth=d)
    elif n == 'holes':                                   # a hole that a narrow slit joins to the outside (this form cannot be told of a closed one), a thin ligament, something loose in the hole
        a, b = r.uniform(.8, 1.5), r.uniform(.6, 1.); rd = j % 2; b = a if rd else b; lig = lu(r, .02, .2); rh = r.uniform(.2, .4) * b / .8; s = lu(r, .02, .2); y = (b - lig - rh) * (1 if j % 4 < 2 else -1); h = s / 2; sq = j % 3 == 1
        O = [('a', np.zeros(2), a, np.pi / 2 + np.arcsin(h / a) + q * (TAU - 2 * np.arcsin(h / a)) / 4, np.pi / 2 + np.arcsin(h / a) + (q + 1) * (TAU - 2 * np.arcsin(h / a)) / 4) for q in range(4)] if rd else [('l', np.array(p), np.array(q)) for p, q in zip([(-h, b), (-a, b), (-a, -b), (a, -b), (a, b)], [(-a, b), (-a, -b), (a, -b), (a, b), (h, b)])]
        yo = np.sqrt(a * a - h * h) if rd else b; f = np.arcsin(h / rh); yi = y + (.7 * rh if sq else rh * np.cos(f))
        if yo - yi < .015: return None
        w = [('l', np.array(p), np.array(q)) for p, q in zip([(h, yi), (rh, yi), (rh, y - .7 * rh), (-rh, y - .7 * rh), (-rh, yi)], [(rh, yi), (rh, y - .7 * rh), (-rh, y - .7 * rh), (-rh, yi), (-h, yi)])] if sq else [('a', np.array([0, y]), rh, np.pi / 2 - f - q * (TAU - 2 * f) / 4, np.pi / 2 - f - (q + 1) * (TAU - 2 * f) / 4) for q in range(4)]
        A = [O + [('l', np.array([h, yo]), np.array([h, yi]))] + w + [('l', np.array([-h, yi]), np.array([-h, yo]))]]
        q = [ds((0, 0), r.uniform(.3, .6) * rh)] if j % 5 < 2 else [mv(pg([(.35 * rh * np.cos(f), .35 * rh * np.sin(f)) for f in np.arange(3 + j % 3) * TAU / (3 + j % 3)]), r.uniform(0, TAU))]; u = rot(r.uniform(0, TAU)) @ e; x = 0.; o = np.array([0, y])
        for _ in range(300):
            z = dist(A, mb(q, 0, o + x * u), .004)
            if z - g < 1e-7: break
            x += .98 * (z - g)
            if x > rh: return None
        B = put([A, mb(q, 0, o + x * u)]); I.update(ligament=lig, slit=s)
    elif n == 'lens':                                    # a lens or bent sliver with its point in a corner of the room or of an L
        w = r.uniform(.4, 1.); a1 = np.radians(r.uniform(2, 20)); a2 = np.radians(r.uniform(2, 20)); up = j % 3 == 2
        if up: a1 = a2 + np.radians(r.uniform(2, 15))
        q = two(w / np.sin(a1), w / np.sin(a2), w, up); I['tip'] = np.degrees(a1 - a2 if up else a1 + a2); t = np.pi / 4 + r.uniform(-.6, .6); q = mb(q, t)
        if j % 2: V = np.array([r.uniform(.2, .5)] * 2); A = [pg([(-V[0], -V[0]), (1.4, -V[0]), (1.4, 0), (0, 0), (0, 1.2), (-V[0], 1.2)])]
        else: A = [pg([(-4.2, -4.2), (4.2, -4.2), (4.2, -4), (-4, -4), (-4, 4.2), (-4.2, 4.2)])]
        z = np.array([0., 0]) if j % 2 else np.array([-4., -4]); u = np.array([1., r.uniform(.5, 2)]); u /= np.hypot(*u); x = 3.
        for _ in range(400):
            d = dist(A, mb(q, 0, z + x * u), .01)
            if d - g < 1e-7: break
            x -= .9 * (d - g)
        q = mb(q, 0, z + x * u); B = put([mb(A, 0, (-.5, -.5)), mb(q, 0, (-.5, -.5))]) if j % 2 else [q]
    elif n == 'shallow':                                 # two slabs, or a slab and the floor, a long thin wedge of fluid between
        a, a2 = r.uniform(.8, 2.), r.uniform(.8, 2.); t = lu(r, .002, .1); b, b2 = lu(r, .02, .4), lu(r, .02, .4); I['tilt'] = t
        if j % 3 == 0: P = slab(a, b, t=t); B = [mb(P, 0, (r.uniform(-1, 1), -4 + g - pts(P).min(0)[1]))]
        else:
            P = slab(a, b, t=t); s = r.uniform(-.6, .6); P = push(slab(a2, b2), mb(P, 0, (s, 0)), (0, 1), g); B = [slab(a2, b2), P]
            if j % 3 == 2: B.append(push(P, slab(r.uniform(.3, 1.), lu(r, .02, .2), t=t + lu(r, .002, .1)), (r.uniform(-.1, .1), 1), lu(r, .003, .1)))
            B = put(B)
    elif n == 'sizes':                                   # one large, one to three tiny
        R = r.uniform(.7, 1.6); A = [ds((0, 0), R)] if j % 2 else slab(R, r.uniform(.3, .9)); B = [A]; I['small'] = []
        for q in range(1 + j % 3):
            s = lu(r, .004, .05); h = s * lu(r, .05, 3); u = rot(r.uniform(0, TAU)) @ e; z = [ds((0, 0), s)] if r.random() < .5 else slab(s, s * r.uniform(.2, 1.), t=r.uniform(0, 3)); B.append(push([C for b in (B if q == 0 or r.random() < .5 else B[1:]) for C in b], z, u, h)); I['small'].append(s); I['gap'] = min(I['gap'] if q else 9, h)
        B = put(B)
    elif n == 'notch':                                   # a sharp point in a V notch, off its middle
        h, w = r.uniform(.4, 1.1), r.uniform(.08, .7); W = w + r.uniform(.1, .4); A = [pg([(-W, -h - .3), (W, -h - .3), (W, 0), (w, 0), (0, -h), (-w, 0), (-W, 0)])]; f = r.uniform(.2, .95) * np.arctan(w / h); L = h * r.uniform(.9, 1.6); q = [pg([(0, 0), (L * np.tan(f), L), (-L * np.tan(f), L)])]; q = mb(q, r.uniform(-1, 1) * (np.arctan(w / h) - f)); B = [A, push(A, mb(q, 0, (0, -h)), (r.uniform(-.3, .3) * w / h, 1), g)]; I.update(half=np.degrees(f), open=np.degrees(np.arctan(w / h))); B = put(B)
    elif n == 'gears':
        def gear():
            m = int(r.integers(5, 10)); R = r.uniform(.4, .8); d = r.uniform(.15, .45) * R; f = r.uniform(.0, .45); V = []; p = TAU / m
            for q in range(m): V += [(R - d, q * p), (R, q * p + p * (.5 - f / 2) * .8)] + ([(R, q * p + p * (.5 + f / 2) * .8)] if f > .1 else []) + [(R - d, q * p + p * .8)]
            return [pg([(R_ * np.cos(a), R_ * np.sin(a)) for R_, a in V])], R
        (A, R1), (q, R2) = gear(), gear(); q = push(A, mb(q, r.uniform(0, TAU)), e, g); B = [A, q]
        if j % 3 == 2: z, _ = gear(); B.append(push(q, mb(z, r.uniform(0, TAU)), rot(r.uniform(-1, 1)) @ e, lu(r, .003, .1)))
        B = put(B)
    elif n == 'sickle':                                  # a thin crescent, something in its bay
        w = r.uniform(.5, .95); a2 = r.uniform(.4, 1.3); a1 = a2 + np.radians(r.uniform(3, 25)); q = two(w / np.sin(a1), w / np.sin(a2), w, 1); R = w / np.sin(a2); s = r.uniform(.25, .9) * min(R, 1.) * .7; I['tip'] = np.degrees(a1 - a2); D = [ds((0, 0), s)] if j % 2 else slab(s, .3 * s, t=r.uniform(-.6, .6)); D = push(q, mb(D, 0, (r.uniform(-.2, .2), 0)), (0, -1), g); B = put([q, D])
    elif n == 'shards':
        def shard():
            m = int(r.integers(3, 6)); f = np.sort(r.uniform(0, TAU, m)); w = np.diff(np.r_[f, f[0] + TAU])
            return None if w.max() > 2.95 or w.min() < .12 else [pg(r.uniform(.3, .8) * np.c_[np.cos(f), np.sin(f)] * [1, r.uniform(.25, 1)])]
        L = []
        while len(L) < 3 + j % 3:
            s = shard()
            if s is None: continue
            s = mb(s, r.uniform(0, TAU))
            if L: h = lu(r, .002, .15); s = push([C for b in L for C in b], s, rot(r.uniform(0, TAU)) @ e, h); I['gap'] = min(I['gap'], h)
            L.append(s)
        B = put(L); I['n'] = len(L)
    elif n == 'hooks':                                   # two hooks, one's bill in the other's throat
        f = lambda t, H, b, q: [pg([(0, 0), (b, 0), (b, q), (b - t, q), (b - t, t), (t, t), (t, H), (0, H)])]; t1, t2 = lu(r, .03, .2), lu(r, .03, .2); b1, b2 = r.uniform(.5, .9, 2); q1, q2 = r.uniform(.25, .6, 2); H1, H2 = r.uniform(.7, 1.1, 2); A = f(t1, H1, b1, q1); D = mb(f(t2, H2, b2, q2), np.pi + r.uniform(-.06, .06))
        x = t1 + g - pts(D).min(0)[0] if j % 2 else b1 + b2 - t1 - t2 - g; y0 = lu(r, .005, .2); M = pts(D); D = mb(D, 0, (x, t1 + y0 + q2 - 0.)) if 0 else mb(D, 0, (x, 0)); M = pts(D); m = M[(M[:, 0] > t1) & (M[:, 0] < b1 - t1)]
        if not len(m): return None
        D = mb(D, 0, (0, t1 + y0 - m.min(0)[1])); B = put([mb(A, 0, (-.4, -.4)), mb(D, 0, (-.4, -.4))]); I.update(thick=(t1, t2), base=y0)
    elif n == 'halves':                                  # half discs and flat-sided rounds, flat to flat, edge to edge, or edge to the wall
        def cut():
            R = r.uniform(.3, 1.1); a = r.uniform(.15, 1.) * np.pi / 2; return two1(R, a)
        def two1(R, a): w = R * np.sin(a); return [[('a', np.array([0., -R * np.cos(a)]), R, np.pi / 2 - a, np.pi / 2 + a), ('l', np.array([-w, 0.]), np.array([w, 0.]))]]
        A, D = cut(), cut(); s = [np.pi + lu(r, .001, .2) * r.choice([-1, 1]), r.uniform(.2, 1.4), r.uniform(0, TAU)][j % 3]; D = push(A, mb(D, s, (r.uniform(-.3, .3), 0)), (0, -1), g); B = put([A, D])
        if j % 4 == 3: q = mb(cut(), r.uniform(0, TAU)); B = [mb(q, 0, (r.uniform(-1, 1), -4 + g - pts(q).min(0)[1]))]
    elif n == 'plant':                                   # the last body is the one the rule will not be told of
        g = I['gap'] = lu(r, .003, .05); A = [ds((0, 0), r.uniform(.4, 1.2))] if j % 2 else slab(r.uniform(.5, 1.2), r.uniform(.1, .5)); D = [ds((0, 0), r.uniform(.1, .6))] if j % 4 < 2 else slab(r.uniform(.2, .8), r.uniform(.05, .3), t=r.uniform(-.3, .3)); B = put([A, push(A, D, (r.uniform(-.3, .3), 1), g)])
    else:                                                # true cusps: a disc cut out of a disc it touches from inside, opened by a slit of the tip only (kept apart)
        R = r.uniform(.5, 1.); s = r.uniform(.3, .8) * R; a = r.uniform(1., 2.8); p = np.array([R, 0.]); f = a; P1 = R * np.array([np.cos(f), np.sin(f)]); q = R - s; P2 = np.array([q, 0]) + s * np.array([np.cos(f), np.sin(f)]); B = [[[('a', np.zeros(2), R, 0., f), ('l', P1, P2), ('a', np.array([q, 0.]), s, f, 0.)]]]
        if j % 2: B.append(push(B[0], [ds((0, 0), r.uniform(.1, .4))], rot(r.uniform(-.4, .4)) @ e, g))
        B = put(B)
    return None if any(b is None for b in B) else (B, I)
def least(B):
    """least distance between bodies and to the room; negative if one lies in another"""
    m = np.inf
    for i, b in enumerate(B):
        p = pts(b); m = min(m, 4 - abs(p).max())
        for q in B[:i]:
            if (within(segs(q), p[::7]) > .5).any() or (within(segs(b), pts(q)[::7]) > .5).any(): return -1.
            m = min(m, dist(q, b, .002 if dist(q, b, .02) < .05 else .02))
    return m
def scene(seed, i):
    """i under 1000: kind i mod 15; from 1000: cusps; from 2000: the planted ones"""
    r = np.random.default_rng([seed, i, 41]); k, j = (16, i - 2000) if i >= 2000 else (15, i - 1000) if i >= 1000 else (i % 15, i // 15)
    for t in range(400):
        try: o = make(k, r, j)
        except Skip: continue
        if o is None: continue
        d = least(o[0])
        if d > .0002: o[1].update(least=float(d), tries=t + 1); return o[0], (float(r.random()), float(r.random()), float(r.uniform(0, np.pi / 2))), {a: (np.asarray(b).tolist() if not isinstance(b, str) else b) for a, b in o[1].items()}
    raise RuntimeError('no scene')
