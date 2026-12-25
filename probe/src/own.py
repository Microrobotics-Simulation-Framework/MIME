"""more scenes against a placement rule: tips of every kind, faces whose endless lines run through gaps. scene(seed, i) as in hard"""
import numpy as np, cases25 as C, hard
from hard import rot, lg, poly, moved, clear, case
FAM = ('td', 'nn', 'cr', 'st', 'sw', 'cu', 'ln', 'hd')
def make(fam, r, k):
    g = lg(r, .002, .15); info = dict(fam=fam, gap=g); pose = [*r.random(2), r.random() * np.pi / 2]; t = r.uniform(0, 2 * np.pi); c = r.uniform(-.6, .6, 2); B = []
    down = lambda P, x: moved(P, 0, (x, -4 + g - np.asarray(P)[:, 1].min()))
    if fam == 'td':                                    # a drop: an arc and its two tangents, which meet in a tip; over the floor or free
        R, a = r.uniform(.15, .6), np.radians(r.uniform(3, 25)); L = R / np.sin(a); q = [('a', (0., 0.), R, a, 2 * np.pi - a), ('l', (R * np.cos(a), -R * np.sin(a)), (L, 0.)), ('l', (L, 0.), (R * np.cos(a), R * np.sin(a)))]
        if L > 3.5: return None
        th = r.uniform(-1.4, -.2) if k % 2 else t; y = L * np.sin(-th) if k % 2 else 0
        if k % 2 and y < R: y = R
        x0 = (r.uniform(-1.5, .5), -4 + g + y) if k % 2 else tuple(c - .4 * L * np.array([np.cos(t), np.sin(t)])); B = [[C.Curve(q, x0, th)]]; info.update(half=a, R=R)
    elif fam == 'nn':                                  # two needles, tip to tip or side by side
        L, w = r.uniform(.6, 1.4, 2), [lg(r, .02, .2) for _ in range(2)]; T = lambda j: [(0, 0), (L[j], -w[j] / 2), (L[j], w[j] / 2)]; b = np.pi + r.uniform(-.8, .8) if k % 2 else r.uniform(-.1, .1); o = (-g, 0) if k % 2 else (r.uniform(-.3, .3), .5 * w[0] + .5 * w[1] + g)
        B = [[poly(moved(T(0), t, c))], [poly(moved(moved(T(1), b, o), t, c))]]; info['base'] = w
    elif fam == 'cr':                                  # a narrow notch in a block, a small disc before its mouth
        a, b, d, w = r.uniform(.5, 1.2), r.uniform(.5, .9), r.uniform(.4, 1.), lg(r, .03, .4); s = r.uniform(-.4, .4) * a; ra = r.uniform(.08, .35); d = min(d, 1.8 * b); P = [(-a, -b), (a, -b), (a, b), (s + w / 2, b), (s, b - d), (s - w / 2, b), (-a, b)]; B = [[poly(moved(P, t, c))], [C.disc(tuple(moved([(s + r.uniform(-.2, .2), b + g + ra)], t, c)[0]), ra)]]; info.update(notch=(w, d))
    elif fam == 'st':                                  # a star, one point at the floor
        n = int(r.integers(3, 7)); R, q = r.uniform(.5, 1.1), r.uniform(.12, .5); f = np.arange(2 * n) * np.pi / n + r.uniform(0, 6); q = q * R * np.cos(np.pi / n); P = np.where(np.arange(2 * n)[:, None] % 2, q, R) * np.c_[np.cos(f), np.sin(f)]; B = [[poly(down(P, r.uniform(-1.5, 1.5)))]]; info.update(points=n, inner=q / R)
    elif fam == 'sw':                                  # a saw over a plate
        n = int(r.integers(2, 5)); w, h = r.uniform(.2, .6), r.uniform(.3, 1.); P = [(0, 0), (n * w, 0)]; lean = r.uniform(0, 1)
        P += [q for j in range(n)[::-1] for q in (((j + lean) * w, h), (j * w, .0 + .15))]; P[1] = (n * w, 0); P.insert(2, (n * w, .15)); a = r.uniform(.5, 1.); B = [[poly(moved(P, t, c))], [poly(moved([(-.2, h + g), (2 * a, h + g), (2 * a, h + g + .3), (-.2, h + g + .3)], t, c))]]; info.update(tooth=(w, h), n=n)
    elif fam == 'cu':                                  # a bent fin: two arcs that meet in a tip of 1.7 to 14 degrees (true cusps: marked always, tried in the development set only)
        R1 = r.uniform(.6, 1.5); R2 = R1 * r.uniform(1.15, 2.5); a = r.uniform(.4, 1.1); z = lg(r, .03, .25); x = R1 * np.sin(a); h1 = R1 * (1 - np.cos(a)); b = np.arcsin(x / R2 - np.sin(z)); h2 = R2 * (np.cos(z) - np.cos(b))
        q = [('a', (R2 * np.sin(z), R2 * np.cos(z)), R2, 1.5 * np.pi - z, 1.5 * np.pi + b), ('l', (x, h2), (x, h1)), ('a', (0., R1), R1, 1.5 * np.pi + a, 1.5 * np.pi)]; B = [[C.Curve(q, tuple(c - moved([(.5 * x, .5 * h1)], t, (0, 0))[0]), t)]]; info.update(R=(R1, R2), tip=z)
        if k % 2: ra = r.uniform(.1, .3); p = moved([(-(ra + g) * np.cos(.3), (ra + g) * np.sin(.3))], t, B[0][0].c)[0]; B.append([C.disc(tuple(p), ra)])
    elif fam == 'ln':                                  # a needle lying almost flat over a face
        L, w = r.uniform(.8, 1.8), lg(r, .02, .2); a = r.uniform(-.02, .25); P = np.array(moved([(0, 0), (L, -w / 2), (L, w / 2)], a, (0, 0))); P[:, 1] += g - P[:, 1].min(); s = r.uniform(-.8, .2); B = [[poly(moved(P + [s, 0], t, c))], [poly(moved([(-1., -.4), (1., -.4), (1., 0), (-1., 0)], t, c))]]; info.update(base=w, lean=a)
    elif fam == 'hd':                                  # several blocks and a disc on one floor at like heights, so that face lines run through each other's gaps
        g = info['gap'] = lg(r, .001, .04); y = g * r.uniform(.1, .95, 3); t = 0.; R = r.uniform(.3, .8); a1, a2, a3 = r.uniform(.25, .7, 3); x = -3.6 + a1; bl = lambda x, a, y, h: poly([(x - a, -4 + y), (x + a, -4 + y), (x + a, -4 + y + h), (x - a, -4 + y + h)])
        B = [[bl(x, a1, y[0], r.uniform(.2, .7))]]; x += a1 + r.uniform(.1, .4) + R; B.append([C.disc((x, -4 + g + R), R)]); x += R + r.uniform(.1, .4) + a2; b = r.uniform(.1, .4); q = lg(r, .003, .3) * r.choice([-1, 1])
        B.append([poly(down([(-a2, -b), (a2, -b), (a2, b), (-a2, b)] @ rot(q).T, x))]); x += a2 + .1 + r.uniform(.05, .3) + a3; B.append([bl(x, a3, y[2], .4)])
        if x + a3 > 3.95: return None
    return B, pose, info
def scene(seed, i):
    r = np.random.default_rng([seed, i, 7])
    for _ in range(500):
        o = make(FAM[i % len(FAM)], r, i // len(FAM))
        if o is None: continue
        d = clear(o[0])
        if d > 4e-5: o[2]['least'] = float(d); return case(*o)
    raise RuntimeError('no scene')
