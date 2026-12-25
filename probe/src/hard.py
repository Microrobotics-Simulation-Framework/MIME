"""scenes made to break a placement rule, in a closed square room, the plane. scene(seed, i) -> case, pose, info"""
import os, numpy as np, cases25 as C
CUT = int(os.environ.get('CUT', '0'))      # 1: the same scenes with the tips cut to a small flat, and the other body's face moved off the film
FAM = ('wg', 'cf', 'fb', 'ss', 'tw', 'lp', 'lc', 'nt', 'sh', 'ph', 'le'); rot = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); lg = lambda r, a, b: float(10**r.uniform(np.log10(a), np.log10(b)))
poly = lambda P: C.polygon([tuple(map(float, p)) for p in P])
def rect(c, a, b, t=0.): return poly(np.array([(-a, -b), (a, -b), (a, b), (-a, b)]) @ rot(t).T + np.asarray(c))
def moved(P, t, c): return np.asarray(P, float) @ rot(t).T + np.asarray(c)
def seg(R, h):
    """circular segment: chord on the first axis, bulge up, height h"""
    a = np.arccos(1 - h / R); y = -(R - h)
    if CUT: b = .93 * a; x, z = R * np.sin(b), y + R * np.cos(b); return [('a', (0., y), R, np.pi / 2 - b, np.pi / 2 + b), ('l', (-x, z), (-x, 0.)), ('l', (-x, 0.), (x, 0.)), ('l', (x, 0.), (x, z))]
    return [('a', (0., y), R, np.pi / 2 - a, np.pi / 2 + a), ('l', (-R * np.sin(a), 0.), (R * np.sin(a), 0.))]
def lens(R, h, R2=None):
    """two arcs through the same two ends: a lens, or a crescent if the lower one bulges up (R2 > R)"""
    a = np.arccos(1 - h / R); w = R * np.sin(a); y = -(R - h)
    if CUT and R2 is None: b = .93 * a; x, z = R * np.sin(b), y + R * np.cos(b); return [('a', (0., y), R, np.pi / 2 - b, np.pi / 2 + b), ('l', (-x, z), (-x, -z)), ('a', (0., -y), R, 1.5 * np.pi - b, 1.5 * np.pi + b), ('l', (x, -z), (x, z))]
    if R2 is None: return [('a', (0., y), R, np.pi / 2 - a, np.pi / 2 + a), ('a', (0., -y), R, 1.5 * np.pi - a, 1.5 * np.pi + a)]
    b = np.arcsin(w / R2); return [('a', (0., y), R, np.pi / 2 - a, np.pi / 2 + a), ('a', (0., -np.sqrt(R2**2 - w * w)), R2, np.pi / 2 + b, np.pi / 2 - b)]
def make(fam, r, k):
    g = lg(r, .004, .15); info = dict(fam=fam, gap=g); pose = [*r.random(2), r.random() * np.pi / 2]; t = r.uniform(0, 2 * np.pi); c = r.uniform(-.7, .7, 2); B = []; put = lambda P: poly(moved(P, t, c))
    if fam == 'wg':
        d = np.radians(r.uniform(2, 25)); info['tilt'] = d
        if k % 2: a, b, L = r.uniform(.8, 1.6), r.uniform(.1, .4), r.uniform(.6, 1.2); x = r.uniform(-.8, .2) * a; B = [[put([(-a, -b), (a, -b), (a, 0), (-a, 0)])], [put(moved([(0, 0), (L, 0), (L, .4), (0, .4)], d, (x, g)))]]
        else:                                        # a wedge in a notch
            h, w = r.uniform(.6, 1.2), r.uniform(.15, .6); W = w + .4; q = .6 * h; B = [[put([(-W, -h - .3), (W, -h - .3), (W, 0), (w, 0), (0, -h), (-w, 0), (-W, 0)])], [put(([(-.02 * w, -h + .02 * h + g * np.hypot(1, h / w)), (.02 * w, -h + .02 * h + g * np.hypot(1, h / w))] if CUT else [(0, -h + g * np.hypot(1, h / w))]) + [(w, g * np.hypot(1, h / w)), (w, .4 + g * 4), (-w, .4 + g * 4), (-w, g * np.hypot(1, h / w))])]]
    elif fam == 'fl':                                # long flat films: a wedge filling a notch, or two long slabs
        g = info['gap'] = lg(r, .003, .03); c = r.uniform(-.3, .3, 2)
        if k % 2: a, a2 = r.uniform(1., 2.2, 2); B = [[put([(-a, -.5), (a, -.5), (a, 0), (-a, 0)])], [put([(-a2, g), (a2, g), (a2, g + .5), (-a2, g + .5)])]]; info['slabs'] = (a, a2)
        else: h, w = r.uniform(.6, 1.6), r.uniform(.3, 1.); q = g * np.hypot(1, h / w); W = w + .4; B = [[put([(-W, -h - .3), (W, -h - .3), (W, 0), (w, 0), (0, -h), (-w, 0), (-W, 0)])], [put([(0, -h + q), (w, q), (w, .4 + q), (-w, .4 + q), (-w, q)])]]; info['notch'] = (w, h)
    elif fam == 'cf':
        a, b, R = r.uniform(.6, 1.4), lg(r, .02, .3), r.uniform(.2, 1.1); x = a + r.uniform(-.2, .2) * R; y = R + g if x < a else np.sqrt((R + g)**2 - (x - a)**2); p = moved([(x, y)], t, c)[0]; B = [[put([(-a, -2 * b), (a, -2 * b), (a, 0), (-a, 0)])], [C.disc(tuple(p), R)]]; info.update(thick=2 * b, R=R)
    elif fam == 'fb':
        b, a, R, g2 = lg(r, .01, .05), r.uniform(.5, 1.1), lg(r, .03, .2), lg(r, .01, .2); H = 2 * R + g + g2; x = r.uniform(-1, 1.1) * a; s = r.uniform(-.4, .4); p = moved([(x, R + g)], t, c)[0]; B = [[put([(-a, -2 * b), (a, -2 * b), (a, 0), (-a, 0)])], [put([(-a + s, H), (a + s, H), (a + s, H + 2 * b), (-a + s, H + 2 * b)])], [C.disc(tuple(p), R)]]; info.update(fin=2 * b, R=R, H=H)
    elif fam == 'ss':
        t = 0.; c = np.zeros(2); y = r.uniform(-1, 1); d = lg(r, .04, .5); e1, e2 = lg(r, .01, .2), lg(r, .01, .2); b1, b2 = lg(r, .02, .15), lg(r, .02, .15); x1, x2 = r.uniform(-1, 1), r.uniform(-1, 1); m = [lg(r, .02, .3) for _ in range(4)]
        two = lambda x, e, y0, b, ml, mr: [poly([(-4 + ml, y0), (x - e / 2, y0), (x - e / 2, y0 + 2 * b), (-4 + ml, y0 + 2 * b)]), poly([(x + e / 2, y0), (4 - mr, y0), (4 - mr, y0 + 2 * b), (x + e / 2, y0 + 2 * b)])]
        R = r.uniform(.1, .5); B = [two(x1, e1, y, b1, *m[:2]), two(x2, e2, y + 2 * b1 + d, b2, *m[2:]), [C.disc((x1 + r.uniform(-.3, .3), y - R - lg(r, .02, .4)), R)]]; info.update(slots=(e1, e2), between=d, thick=(2 * b1, 2 * b2))
    elif fam == 'tw':
        b, a, R = lg(r, .008, .04), r.uniform(.8, 1.8), lg(r, .04, .3); th = r.uniform(0, 1.5); Q = moved([(-R, -.4 * R), (R, -.4 * R), (R, .4 * R), (-R, .4 * R)], th, (0, 0)); x = r.uniform(-.9, .9) * a; Q = Q + [x, g - Q[:, 1].min()]; B = [[put([(-a, -2 * b), (a, -2 * b), (a, 0), (-a, 0)])], [put(Q)]]; info.update(thick=2 * b, R=R)
    elif fam == 'lp':
        pose[2] = lg(r, 1e-6, 1e-2); info['angle'] = pose[2]; t = 0.; a, b, a2, b2 = r.uniform(.4, 1.1), lg(r, .03, .4), r.uniform(.4, 1.1), lg(r, .03, .4); s = r.uniform(-.8, .8) * a; g = info['gap'] = max(g, .01); g2 = lg(r, .02, .2); B = [[put([(-a, 0), (a, 0), (a, 2 * b), (-a, 2 * b)])], [put([(s - a2, -g - 2 * b2), (s + a2, -g - 2 * b2), (s + a2, -g), (s - a2, -g)])], [put([(a + g2, .1), (a + g2 + .5, .1), (a + g2 + .5, 1.), (a + g2, 1.)])]]
        if k % 2: pose[1] = float(1 - (c[1] % 1)) if False else pose[1]
    elif fam == 'lc':
        L, H, b = r.uniform(.9, 1.5), r.uniform(.4, .8), lg(r, .03, .2); B = [[put([(0, 0), (L, 0), (L, b), (b, b), (b, b + H), (L, b + H), (L, 2 * b + H), (0, 2 * b + H)])]]; q = lg(r, .03, .5 * H); x = b + lg(r, .02, .4); y = b + g; q = min(q, H - g - .02)
        B.append([put([(x, y), (L + .8, y), (L + .8, y + H + .5), (L + .8 - q, y + H + .5), (L + .8 - q, y + q), (x, y + q)])] if L + .8 - q > L + .05 else [put([(x, y), (L + .5, y), (L + .5, y + q), (x, y + q)])]); info.update(thick=(b, q))
    elif fam == 'nt':
        L, w = r.uniform(.8, 2.), lg(r, .015, .15); a = r.uniform(-1., 1.); t = 0; x = r.uniform(-2, 2); B = [[poly(moved([(-.03 * w, 0), (.03 * w, 0), (w / 2, L), (-w / 2, L)] if CUT else [(0, 0), (w / 2, L), (-w / 2, L)], a, (x, -4 + g)))]]; info.update(base=w, length=L)
        if B[0][0].point(np.arange(4. if CUT else 3.))[:, 1].min() < -4 + .5 * g: return None
        if k % 2: B.append([C.disc((x + r.uniform(1.3, 1.8) * (1 if a > 0 else -1), -4 + L * .5 + .3), .3)])
    elif fam == 'sh':
        H, a = r.uniform(.3, 1.), r.uniform(1., 1.8); R, R2 = lg(r, .02, .12), lg(r, .03, .12); y = r.uniform(.2, .8) * H; y2 = r.uniform(.25, .75) * H; x = r.uniform(-.6, 0) * a; x2 = r.uniform(.15, .6) * a; B = [[put([(-a, -.3), (a, -.3), (a, 0), (-a, 0)])], [put([(-a, H), (a, H), (a, H + .3), (-a, H + .3)])], [C.disc(tuple(moved([(x, y)], t, c)[0]), R)], [put(moved([(-R2, -.3 * R2), (R2, -.3 * R2), (R2, .3 * R2), (-R2, .3 * R2)], r.uniform(0, 3), (x2, y2)))]]; info.update(H=H, small=(R, R2))
    elif fam == 'ph':                                # another body's face lies on a line that runs through a curved film
        g = info['gap'] = lg(r, .001, .05); R, q = r.uniform(.5, 1.3), r.uniform(.2, .8) * g; x = r.uniform(-1, 1); a = r.uniform(.3, .9); y = R + g
        if CUT: q = 1.5 * g
        D = C.disc(tuple(moved([(x, y)], t, c)[0]), R) if k % 2 else C.disc((x, -4 + y), R); s = r.choice([-1, 1]); x2 = x + s * (R + r.uniform(.2, .5) + a); Q = [(x2 - a, q), (x2 + a, q), (x2 + a, q + .5), (x2 - a, q + .5)]
        if k % 2: w = 2.6; B = [[put([(x - w, -.3), (x + w, -.3), (x + w, 0), (x - w, 0)])], [D], [put(Q)]]; 
        else: B = [[D], [poly(np.array(Q) + [0, -4])]]
        info.update(R=R, other=q)
    elif fam == 'le':
        R = r.uniform(.7, 2.); h = lg(r, .015, .15); j = k % 3; S = seg(R, h) if j == 0 else lens(R, h) if j == 1 else lens(R, 3 * h + .1, R * r.uniform(1.03, 1.15)); B = [[C.Curve(S, tuple(c), t)]]; info.update(R=R, height=h, kind=('segment', 'lens', 'crescent')[j])
        if k > 2: n = moved([(0., h if j < 2 else 3 * h + .1)], t, c)[0]; e = rot(t) @ [0, 1.]; q = r.uniform(.1, .4); B.append([C.disc(tuple(n + (q + g) * e), q)])
    if fam == 'sh' or fam in ('fb', 'cf', 'ss', 'tw', 'wg', 'lp', 'lc', 'nt', 'ph', 'le', 'fl'): return B, pose, info
def clear(B):
    """least distance between bodies and to the room, by dense points; inf overlap -> negative"""
    P = [[q.polygon(.01) for q in b] for b in B]; m = np.inf
    for i, b in enumerate(P):
        for p in b: m = min(m, 4 - abs(p).max())
        for j in range(i):
            for p in b:
                for q, cq in zip(P[j], B[j]):
                    if cq.enclosed(p).any() or B[i][0].enclosed(q).any(): return -1.
                    m = min(m, cq.distance(p).min())
    return m
def case(B, pose, info):
    bodies = [C.rigid(q if len(q) > 1 else q[0]) for q in B]
    for b, q in zip(bodies, B): P = np.concatenate([z.polygon(.02) for z in q]); b['c'] = .5 * (P.min(0) + P.max(0))
    mot = {n + str(k): {k: v} for k in range(len(B)) for n, v in (('x', ((1, 0), 0)), ('y', ((0, 1), 0)), ('r', ((0, 0), 1)))}
    return dict(letter='S', eq='stokes', motions=mot, axes=((1, 0), (0, 1)), report='F, T', box=C.box(-4., 4., -4., 4.), bodies=bodies), tuple(map(float, pose)), info
def scene(seed, i):
    r = np.random.default_rng([seed, i])
    for _ in range(500):
        o = make('fl', r, i) if i >= 1000 else make(FAM[i % len(FAM)], r, i // len(FAM))
        if o is None: continue
        d = clear(o[0])
        if d > 9e-4 * (.2 if o[2]['fam'] == 'ph' else 1): o[2]['least'] = float(d); return case(*o)
    raise RuntimeError('no scene')
