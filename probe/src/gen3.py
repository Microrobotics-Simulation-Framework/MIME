"""fresh scenes in space, in a round room. scene(seed, i, most) -> name of the kind, bodies (each one shape), room centre, radius, notes. Shapes as run4's: ('prism', c, hz, R, V), ('box', c, hs, R), ('capsule', p, q, r), ('ball', c, r)"""
import numpy as np, rule3
KIND = ('tipwall', 'lying', 'boxes', 'rodwall', 'rodblade', 'wedges', 'between'); RC = 3.7
def lu(r, a, b): return float(np.exp(r.uniform(np.log(a), np.log(b))))
def rot(r): q = np.linalg.qr(r.standard_normal((3, 3)))[0]; q[:, 0] *= np.sign(np.linalg.det(q)); return q
def turn(ax, t): q = np.eye(3); i, j = [(1, 2), (2, 0), (0, 1)][ax]; q[i, i] = q[j, j] = np.cos(t); q[i, j] = -np.sin(t); q[j, i] = np.sin(t); return q
def shape(s): return rule3.Prism(np.array(s[1], float), s[4], s[2], s[3]) if s[0] == 'prism' else rule3.Box(np.array(s[1], float), s[2], s[3]) if s[0] == 'box' else rule3.Capsule(np.array(s[1], float), np.array(s[2], float), s[3]) if s[0] == 'capsule' else rule3.Ball(np.array(s[1], float), s[2])
def mv(s, x): return (s[0], np.asarray(s[1], float) + x, *([np.asarray(s[2], float) + x, *s[3:]] if s[0] == 'capsule' else s[2:]))
def pts(s, d=.03):
    o = []
    for f, la, lb in shape(s).patches(): a = np.stack(np.meshgrid(*[np.linspace(0, 1, max(3, int(l / d) + 2)) for l in (la, lb)], indexing='ij'), -1).reshape(-1, 2); o.append(f(a)[0])
    return np.concatenate(o)
def dist(a, b, d=.05): return min(shape(a).d(pts(b, d)).min(), shape(b).d(pts(a, d)).min())
def push(a, b, u, g):
    u = np.asarray(u, float); u = u / np.linalg.norm(u); x = 5.
    for _ in range(60):
        z = dist(a, mv(b, x * u), .05)
        if z - g < 1e-4: return mv(b, x * u)
        x -= .98 * (z - g)
        if x < -5: return None
def wedge(L, t): return [(0., 0.), (L, -L * np.tan(t / 2)), (L, L * np.tan(t / 2))]
def make(k, r, j):
    n = KIND[k]; g = lu(r, .05, .3); I = dict(kind=n, gap=g); Q = rot(r); o = np.array([.5, .5, .5]) + r.uniform(-.5, .5, 3); E = np.eye(3); t = np.radians(lu(r, 9, 45)); wall = None
    if n == 'tipwall':                                   # a wedge or blade, its edge at the wall of the room
        L = r.uniform(.6, 1.3); B = [('prism', np.zeros(3), r.uniform(.25, .7), Q @ turn(2, r.uniform(-.7, .7)) @ turn(1, r.uniform(-.4, .4)), wedge(L, t))]; wall = -Q[:, 0]; I['angle'] = np.degrees(t)
    elif n == 'lying':                                   # a blade over the face of a box: lying, slanted, or upright
        L = r.uniform(.6, 1.2); A = ('box', np.zeros(3), np.array([r.uniform(.4, .8), r.uniform(.15, .4), r.uniform(.4, .7)]), Q); a = [t / 2 + r.uniform(0, .15), r.uniform(.3, 1.2), np.pi / 2][j % 3]; B = [A, push(A, ('prism', np.zeros(3), r.uniform(.25, .5), Q @ turn(2, a) @ turn(0, r.uniform(-.1, .1)), wedge(L, t)), Q @ np.array([r.uniform(-.5, .1), 1, r.uniform(-.1, .1)]), g)]; I['angle'] = np.degrees(t)
    elif n == 'boxes':                                   # boxes: edge to face, corner to face, slabs; half of them also near the wall
        A = ('box', np.zeros(3), r.uniform(.2, .8, 3), Q); D = ('box', np.zeros(3), np.array([lu(r, .06, .5), r.uniform(.3, .7), r.uniform(.3, .7)]), [Q, Q @ turn(0, r.uniform(0, 1.5)) @ turn(1, r.uniform(-.3, .3)), rot(r)][j % 3]); u = Q @ (np.array([1, .2, .1]) if j % 3 < 2 else r.standard_normal(3)); B = [A, push(A, D, u, g)]; wall = u if j % 2 else None
    elif n == 'rodwall':                                 # a thin rod by the wall, along it or slanted, some with a box behind
        a = lu(r, .04, .25); L = r.uniform(.6, 1.5); u = Q[:, 0] * np.sin(z := r.uniform(0, .6)) + Q[:, 1] * np.cos(z); B = [('capsule', -.5 * L * u, .5 * L * u, a)]; wall = -Q[:, 0]; I['r'] = a
        if j % 2: B.append(push(B[0], ('box', np.zeros(3), r.uniform(.2, .6, 3), Q @ turn(1, r.uniform(-.4, .4))), Q[:, 0], lu(r, .05, .3)))
    elif n == 'rodblade':                                # a rod across or along the edge of a blade
        L = r.uniform(.6, 1.2); A = ('prism', np.zeros(3), r.uniform(.3, .6), Q, wedge(L, t)); a = lu(r, .05, .25); u = Q @ turn(0, r.uniform(0, np.pi)) @ E[:, 2]; l = r.uniform(.5, 1.2); B = [A, push(A, ('capsule', -.5 * l * u, .5 * l * u, a), -Q[:, 0] + Q[:, 1] * r.uniform(-.8, .8), g)]; I.update(angle=np.degrees(t), r=a)
    elif n == 'between':                                 # a small wedge between two boxes that lie along its flanks: the kind in which the older rule failed
        t = np.radians(lu(r, 15, 45)); L = r.uniform(.45, .8); A = ('prism', np.zeros(3), r.uniform(.2, .35), Q, wedge(L, t)); B = [A]; I['gap'] = 9; I['angle'] = np.degrees(t)
        for s in (1, -1): h = lu(r, .06, .16); I['gap'] = min(I['gap'], h); B.append(push(A, ('box', np.zeros(3), np.array([r.uniform(.3, .5), r.uniform(.1, .3), r.uniform(.2, .4)]), Q @ turn(2, s * t / 2)), Q @ np.array([-.2, s, 0.]), h))
    else:                                                # two wedges: edge to edge crossed, edge into the flank, or a wedge between two boxes
        t2 = np.radians(lu(r, 12, 45)); A = ('prism', np.zeros(3), r.uniform(.3, .6), Q, wedge(r.uniform(.6, 1.1), t)); D = ('prism', np.zeros(3), r.uniform(.3, .5), Q @ np.diag([-1., -1., 1.]) @ turn(0, r.uniform(0, 1.5)) @ turn(2, r.uniform(-.8, .8)), wedge(r.uniform(.5, 1.), t2)); B = [A, push(A, D, Q @ np.array([-1., r.uniform(-1, 1) * (j % 2), 0]), g)]; I['angle'] = np.degrees([t, t2]).tolist()
        if j % 3 == 2: B = [A]; [B.append(push(A, ('box', np.zeros(3), r.uniform(.2, .5, 3), Q @ turn(2, s * t / 2)), Q @ np.array([-.2, s, 0.]), lu(r, .08, .3))) for s in (1, -1)]
    if any(b is None for b in B): return None
    P = np.concatenate([pts(b) for b in B]); c = np.zeros(3)
    if wall is None: x = o - P.mean(0) + r.uniform(-1, 1, 3); B = [mv(b, x) for b in B]
    else:                                                # slide all along `wall` until the least distance to the room's wall is gw
        gw = g if n in ('tipwall', 'rodwall') else lu(r, .06, .3); w = np.array(wall) / np.linalg.norm(wall); P = P - P.mean(0); s0, s1 = 0., 4.
        for _ in range(60):
            m = .5 * (s0 + s1)
            if RC - np.linalg.norm(P + m * w, axis=1).max() > gw: s0 = m
            else: s1 = m
        q = np.concatenate([pts(b) for b in B]).mean(0); B = [mv(b, o - q + s0 * w) for b in B]; I['wall'] = gw
    return B, o, I
def scene(seed, i):
    r = np.random.default_rng([seed, i, 43]); k, j = (6, i - 1000) if i >= 1000 else (i % 6, i // 6)
    for t in range(200):
        z = make(k, r, j)
        if z is None: continue
        B, o, I = z; P = [pts(b) for b in B]; w = RC - max(np.linalg.norm(p - o, axis=1).max() for p in P); d = min([dist(B[a], B[b], .03) for a in range(len(B)) for b in range(a)] + [w])
        if d < .045 or max(np.linalg.norm(p - p.mean(0), axis=1).max() for p in P) > 1.6: continue
        I.update(least=float(d), tries=t + 1); return B, o, I
    raise RuntimeError('no scene')
