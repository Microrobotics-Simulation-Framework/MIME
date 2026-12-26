"""gen.py SEED(hex) [OUT]: fresh scenes in a ball room of radius 4: poses.json (geometry, six loads, points) and scenes.json (for the boundary integral)"""
import sys, json, math, numpy as np
from geom import Body, Ellipsoid, Box, rotation, push_to_gap
RC = 4.; I = np.eye(3)
def rot(ax, t): k = np.array(ax, float); k /= np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return I + math.sin(t) * K + (1 - math.cos(t)) * K @ K
def rec(p): return dict(kind='box', c=p.c.tolist(), half=p.hs.tolist(), R=p.R.tolist()) if type(p).__name__ == 'Box' else dict(kind='ellipsoid', c=p.c.tolist(), axes=(np.asarray(p.r) * np.ones(3)).tolist(), R=np.asarray(p.R).tolist())
def level(g):
    L = 3
    while 2.**-L > 1.31 * g: L += 1
    return L
def dbody(p, X): return p.dist(X)[0]
def nearest(p, x):
    """nearest surface point of p to x (outside)"""
    s, g = p.dist(x[None]); return x - s[0] * g[0]
def gapof(a, b, x, it=4000):
    """least distance of two convex parts by going back and forth"""
    if type(a).__name__ == type(b).__name__ == 'Box': s, g = a.dist(b.vert); k = int(np.argmin(s)); return s[k], b.vert[k] - s[k] * g[k], b.vert[k]    # the upper slab lies inside the lower one's outline
    for _ in range(it):
        y = nearest(a, x); s = b.dist(y[None])[0][0]
        if s <= 0: return s, y, x
        z = nearest(b, y); q = np.linalg.norm(z - x); x = z
        if q < 1e-15: break
    return np.linalg.norm(x - y), y, x
def bring(a, b, d, gap):
    """move part b along -d (towards a) until the least distance is gap"""
    lo, hi = 0., 6.
    for _ in range(50):
        t = .5 * (lo + hi); q = b.moved(t * d); s = dbody(a, q.vert if type(q).__name__ == 'Box' else q.c[None]).min(); bad = s <= 0 or (gapof(a, q, q.c, 400)[0] < gap)
        if bad: lo = t
        else: hi = t
    q = b.moved(hi * d); g, y, x = gapof(a, q, q.c, 20000); return q, y, x, g
KINDS = ('ball_wall', 'box_wall', 'plate_tilt', 'plate_face', 'slabs', 'ball_box', 'corner_ball', 'two_balls')
def scene(kind, gap, r):
    cav = Ellipsoid(np.zeros(3), RC); d = np.array([0, 0, -1.]); U = r.uniform
    if kind in KINDS[:4]:
        if kind == 'ball_wall': p = Ellipsoid(np.zeros(3), U(.7, 1.3)); l = float(p.r[0])
        elif kind == 'box_wall': p = Box(np.zeros(3), U(.5, 1.1, 3), rotation(r)); l = 1.
        else: t = U(8, 25) if kind == 'plate_tilt' else U(0, 2.); a = U(0, 2 * np.pi); p = Box(np.zeros(3), [U(.9, 1.3), U(.8, 1.1), U(.12, .25)], rot([math.cos(a), math.sin(a), 0], np.radians(t))); l = 1.
        b, mid = push_to_gap(Body([p.moved(np.array([U(-.5, .5), U(-.5, .5), 0]) if kind != 'plate_face' else np.zeros(3))], length=l), cav, d, gap); p = b.parts[0]; n = mid / np.linalg.norm(mid); return [p], [l], mid, n, 0
    if kind == 'slabs': t = np.radians({.1: 6., .03: 3., .01: 1.5}[gap]) * U(.2, 1); a = U(0, 2 * np.pi); A = Box([0, 0, -.7], [1.5, 1.4, .4]); B = Box([U(-.3, .3), U(-.3, .3), 1.], [U(.7, .9), U(.6, .75), U(.25, .4)], rot([math.cos(a), math.sin(a), 0], t) @ rot([0, 0, 1], U(0, 3)))
    elif kind == 'ball_box': A = Box([0, 0, -.9], [1.1, 1., .5]); s = U(.5, .9); B = Ellipsoid([U(-1, 1), U(-.9, .9), 1.5], s)
    elif kind == 'corner_ball': A = Ellipsoid([0, 0, -1.], 1.1); B = Box([U(-.3, .3), U(-.3, .3), 1.5], U(.5, .8, 3), rotation(r))
    else: A = Ellipsoid([0, 0, -1.], U(.8, 1.3)); B = Ellipsoid([U(-.4, .4), U(-.4, .4), 1.5], U(.45, .9))
    B = B.moved(np.array([0, 0, -2.])) if kind != 'slabs' else B.moved(np.array([0, 0, -1.4])); B, y, x, g = bring(A, B, np.array([0, 0, 1.]), gap); assert abs(g / gap - 1) < 5e-3, (kind, gap, g); n = (y - x) / np.linalg.norm(y - x); return [A, B], [1., 1.], .5 * (x + y), n, 1
def points(ps, m, mid, n, r):
    """16 in the film, 16 at its rim, 16 in the room; m: the moving part"""
    P = ps[m]; o = [q for i, q in enumerate(ps) if i != m]; d1 = lambda X: P.dist(X)[0]; cav = lambda X: RC - np.linalg.norm(X, axis=1); d2 = (lambda X: o[0].dist(X)[0]) if o else cav
    t1 = np.cross(n, I[np.argmin(abs(n))]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1); out = [[], [], []]; box = type(P).__name__ == 'Box'
    for _ in range(200000):
        if len(out[0]) >= 16 and len(out[1]) >= 16: break
        rr = .8 * np.sqrt(r.random()) * (r.random() < .7) or .25 * r.random(); a = r.uniform(0, 2 * np.pi); x = mid + rr * (math.cos(a) * t1 + math.sin(a) * t2); s = np.linspace(-.6, .6, 241); X = x + s[:, None] * n; u, v = d1(X), d2(X); ok = (u > 1e-4) & (v > 1e-4) & (cav(X) > 1e-3)
        if not ok.any(): continue
        X, u, v = X[ok], u[ok], v[ok]; k = np.argmin(abs(u - v)); lo, hi = X[k] - .005 * n, X[k] + .005 * n; f = r.uniform(.2, .8); T = np.linspace(0, 1, 201)[:, None]; Y = lo + (hi - lo) * T; u, v = d1(Y), d2(Y); k = np.argmin(abs(u - f * (u + v)) + 9. * ((u < 1e-5) | (v < 1e-5))); x, h, u1 = Y[k], u[k] + v[k], u[k]
        if u1 < 1e-5 or v[k] < 1e-5: continue
        j = 0 if h < .2 else 1 if h < .7 else None
        if j is not None and len(out[j]) < 16: out[j].append(x.tolist())
    while len(out[1]) < 16 or len(out[0]) < 16: out[0 if len(out[0]) < 16 else 1].append(None)
    while len(out[2]) < 16:
        x = r.uniform(-RC, RC, (1, 3))
        if cav(x)[0] > .3 and d1(x)[0] > .3 and d2(x)[0] > .3: out[2].append(x[0].tolist())
    return out
def main():
    seed = int(sys.argv[1], 16); P, S = {}, {}; k = 0; o = sys.argv[2] if len(sys.argv) > 2 else ''
    for ik, kind in enumerate(KINDS):
        for ig, g in enumerate((.1, .03, .01)):
            for i in range(2):
                r = np.random.default_rng([seed, ik, ig, i]); ps, ls, mid, n, m = scene(kind, g, r); pt = points(ps, m, mid, n, r); c0 = np.zeros(3); put(P, S, 'c%02d' % k, kind, g, ps, ls, mid, n, m, pt, rotation(r), r.random(3) - .5); k += 1
    r = np.random.default_rng(1); put(P, S, 'e0', 'concentric', 2.8, [Ellipsoid(np.zeros(3), 1.2)], [1.2], np.array([0, 0, 2.6]), np.array([0, 0, 1.]), 0, points([Ellipsoid(np.zeros(3), 1.2)], 0, np.array([0, 0, 2.6]), np.array([0, 0, 1.]), r) if 0 else [[None] * 16, [None] * 16, (lambda Q: (Q / np.linalg.norm(Q, axis=1)[:, None] * r.uniform(1.4, 3.8, (16, 1))).tolist())(r.standard_normal((16, 3)))], rotation(r), r.random(3) - .5)
    json.dump(P, open(o + 'poses.json', 'w')); json.dump(S, open(o + 'scenes.json', 'w')); print(len(P), {k: [sum(x is not None for x in q) for q in v['points']] for k, v in P.items()})
def put(P, S, nm, kind, gap, ps, ls, mid, n, m, pt, Q, t):
    def tr(p): return Box(Q @ p.c + t, p.hs, Q @ p.R) if type(p).__name__ == 'Box' else Ellipsoid(Q @ p.c + t, p.r, Q @ p.R)
    q = [tr(p) for p in ps]; n = Q @ n; t1 = np.cross(n, I[np.argmin(abs(n))]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1); ld = {}
    for k, (a, w) in dict(approach=(n, 0), slide1=(t1, 0), slide2=(t2, 0), spin=(0, n), tilt1=(0, t1), tilt2=(0, t2)).items(): v = np.zeros(6 * len(q)); v[6 * m:6 * m + 3] = a; v[6 * m + 3:6 * m + 6] = w; ld[k] = v.tolist()
    P[nm] = dict(kind=kind, gap=gap, L=level(gap), cavity=dict(c=t.tolist(), r=RC), mid=(Q @ mid + t).tolist(), bodies=[dict(centre=p.c.tolist(), length=l, parts=[rec(p)]) for p, l in zip(q, ls)], loads=ld, moving=m, points=[[None if x is None else (Q @ np.array(x) + t).tolist() for x in y] for y in pt]); S[nm] = dict(cavity=P[nm]['cavity'], bodies=[dict(rec(p), centre=p.c.tolist(), length=l) for p, l in zip(q, ls)])
if __name__ == '__main__': main()
