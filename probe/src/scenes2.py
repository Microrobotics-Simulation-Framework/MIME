"""random scenes in a closed square room, the plane. scene(seed, i) -> case, pose, info"""
import os, numpy as np, cases25 as C
LOW = float(os.environ.get('LOW', '-3'))
FAM = ('dw', 'dd', 'lv', 'sl', 'ti', 'ps', 'hb', 'us', 'st', 'mx')
rot = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
G_ = lambda r, a=LOW, b=-.5: float(10**r.uniform(a, b))


def rect(c, a, b, th=0.): return C.rectangle(a, b, tuple(c), th)


def scene(seed, i, fam=None):
    r = np.random.default_rng([seed, i]); fam = fam or FAM[i % len(FAM)]; g = G_(r); B = []; info = dict(fam=fam, gap=g); pose = (*r.random(2), r.random() * np.pi / 2)
    if fam == 'dw': a = r.uniform(.3, 1.4); B = [[C.disc((r.uniform(-2, 2), -4 + g + a), a)]]
    elif fam == 'dd':
        a, b = r.uniform(.3, 1.2, 2); t = r.uniform(0, 2 * np.pi); c = r.uniform(-.5, .5, 2); B = [[C.disc(tuple(c), a)], [C.disc(tuple(c + (a + b + g) * np.array([np.cos(t), np.sin(t)])), b)]]
    elif fam == 'lv': a, b = r.uniform(.4, 1.3), r.uniform(.1, .5); B = [[rect((r.uniform(-2, 2), -4 + g + b), a, b)]]
    elif fam == 'sl':
        a, b, c, d = r.uniform(.4, 1.2), r.uniform(.1, .4), r.uniform(.4, 1.2), r.uniform(.1, .4); t = r.uniform(0, np.pi); s = r.uniform(-.6, .6) * (a + c) * .5; R = rot(t); o = r.uniform(-.4, .4, 2); B = [[rect(o, a, b, t)], [rect(o + R @ [s, b + d + g], c, d, t)]]; info['shift'] = s
    elif fam == 'ti':
        a, b = r.uniform(.4, 1.2), r.uniform(.15, .5); t = float(10**r.uniform(-2, -.1)); V = np.array([(-a, -b), (a, -b), (a, b), (-a, b)]) @ rot(t).T; B = [[rect((r.uniform(-1.5, 1.5), -4 + g - V[:, 1].min()), a, b, t)]]; info['tilt'] = t
    elif fam == 'ps':                                   # a piston between two blocks that stand on the walls: what it pushes must pass the two slots
        w, h = r.uniform(.6, 1.4), r.uniform(.3, .8); e2 = G_(r); y = r.uniform(-1, 1); H = r.uniform(.5, 1.); x0 = r.uniform(-1, 1); L, R_ = x0 - w - g, x0 + w + e2; m = 1e-9
        B = [[rect((x0, y + r.uniform(-.1, .1)), w, h)]]; info.update(gap2=e2); info['room'] = [L, R_, y - H, y + H]
    elif fam == 'hb':                                   # one body: a plate with a slot through it, moved as one; nearly spans the room
        t = r.uniform(.1, .5); e = g; s = r.uniform(-1, 1); y = r.uniform(-1.5, 1.5); q = r.uniform(.2, .8, 2); l, m = -4 + q[0], 4 - q[1]; B = [[rect(((l + s - e / 2) / 2, y), (s - e / 2 - l) / 2, t), rect(((m + s + e / 2) / 2, y), (m - s - e / 2) / 2, t)]]
    elif fam == 'us':                                   # a body with a dead-end slot, and a small disc before its mouth
        a, b, d = r.uniform(.5, 1.2), r.uniform(.4, .9), r.uniform(.3, .7); e = min(g, .3); s = r.uniform(-.5, .5) * a; P = [(-a, -b), (a, -b), (a, b), (s + e / 2, b), (s + e / 2, b - d), (s - e / 2, b - d), (s - e / 2, b), (-a, b)]; th = r.uniform(0, 2 * np.pi); o = r.uniform(-.5, .5, 2); g2 = G_(r)
        ra = r.uniform(.1, .4); B = [[C.polygon(P, tuple(o), th)], [C.disc(tuple(o + rot(th) @ [s, b + g2 + ra]), ra)]]; info.update(gap2=g2)
    elif fam == 'st':                                   # thin strands; the first on a lattice line, the second close by
        n = int(r.integers(1, 5)); pose = (0., 0., 0.); a = [float(10**r.uniform(-2, -1)) for _ in range(n)]; c = [np.array([float(r.integers(-2, 3)), r.uniform(-2, 2)])]
        for k in range(1, n):
            while True:
                q = c[0] + (a[0] + a[k] + G_(r, -2.5)) * (rot(r.uniform(0, 6.3)) @ [1, 0]) if k == 1 else r.uniform(-3, 3, 2)
                if all(np.hypot(*(q - z)) > a[k] + b + 1e-3 for z, b in zip(c, a)): break
            c.append(q)
        B = [[C.disc(tuple(q), b)] for q, b in zip(c, a)]; info.update(radii=a)
    elif fam == 'mx':                                   # a crowd, each new one close to one already there
        S = []; sup = lambda V, d: (V @ d).max()
        def poly(k): 
            t = r.uniform(0, 2 * np.pi)
            if k == 0: a = r.uniform(.1, .7); f = np.linspace(0, 2 * np.pi, 721)[:-1]; return ('d', a), a * np.c_[np.cos(f), np.sin(f)]
            a, b = r.uniform(.3, .9), r.uniform(.05, .4); return ('r', a, b, t), np.array([(-a, -b), (a, -b), (a, b), (-a, b)]) @ rot(t).T
        def far(U, W):                                  # least gap of two convex outlines, by their support widths over directions
            f = np.linspace(0, 2 * np.pi, 1441)[:-1]; D = np.c_[np.cos(f), np.sin(f)]; return ((W @ D.T).min(0) - (U @ D.T).max(0)).max()
        n = int(r.integers(3, 6)); tries = 0
        while len(S) < n and tries < 400:
            tries += 1; k, V = poly(int(r.integers(2)))
            if not S: S.append((k, r.uniform(-1, 1, 2), V)); continue
            q = S[int(r.integers(len(S)))]; d = rot(r.uniform(0, 6.3)) @ [1, 0]; want = G_(r); lo, hi = 0., 6.
            for _ in range(40):
                m = .5 * (lo + hi)
                if far(q[1] + q[2], q[1] + m * d + V) < want: lo = m
                else: hi = m
            c = q[1] + hi * d; W = c + V
            if abs(W).max() < 3.99 and all(far(z[1] + z[2], W) > .9 * min(want, .3) for z in S if z is not q): S.append((k, c, V))
        B = [[C.disc(tuple(c), k[1]) if k[0] == 'd' else rect(c, k[1], k[2], k[3])] for k, c, V in S]
    x0, x1, y0, y1 = -4., 4., -4., 4.
    if 'room' in info:                                  # a room of two chambers joined past the piston: the blocks are part of the wall
        L, R_, lo, hi = info['room']; Q = [(-4, -4), (-4, 4), (4, 4), (4, -4)]
        P = [(L, lo), (L, hi), (-4, hi), (-4, 4), (4, 4), (4, hi), (R_, hi), (R_, lo), (4, lo), (4, -4), (-4, -4), (-4, lo)]; box = dict(kind='wall', curves=[C.Curve([('l', P[k], P[(k + 1) % 12]) for k in range(12)], side=['wall'] * 12)], sides={}, velocity=(0., 0.)); info['room'] = [float(z) for z in info['room']]
    else: box = C.box(x0, x1, y0, y1)
    bodies = [C.rigid(q if len(q) > 1 else q[0]) for q in B]; mot = {}
    for k in range(len(bodies)):
        for n, v in (('x', ((1, 0), 0)), ('y', ((0, 1), 0)), ('r', ((0, 0), 1))): mot[n + str(k)] = {k: v}
    return dict(letter='S', eq='stokes', motions=mot, axes=((1, 0), (0, 1)), report='F, T', box=box, bodies=bodies), tuple(map(float, pose)), info
