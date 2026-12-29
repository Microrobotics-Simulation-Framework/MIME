"""python draw.py SEED > scenes.json: every scene as plain numbers, read by both programs. arcs = [(curvature, length)] along the sheet; beta = angle of the bend's axis to the sheet's edge; axis, ang = turn of the whole body."""
import sys, json, math, numpy as np
import geo


def fin(name, ratio, al, half, arcs, beta=0., axis=(0, 1, 0), ang=0., c=(3.87, 3, None), kind='sheet', floor=None, plain=None):
    a = np.array(axis, float) / np.linalg.norm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); Q = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K; b = dict(half=list(half), c=[0, 0, 0], arcs=[list(map(float, p)) for p in arcs], beta=beta, Q=Q.tolist())
    sh = geo.Shape(b); q = np.stack(np.meshgrid(*[np.linspace(-h, h, m) for h, m in zip(half, (81, 41, 3))], indexing='ij'), -1).reshape(-1, 3); q = q[(np.abs(q) > np.array(half) - 1e-9).any(1)]; x, m = sh.place(q); assert m.min() > .3; lo, hi = x.min(0), x.max(0); c = list(c); mid = (lo + hi) / 2
    c[0] -= mid[0]; c[1] -= mid[1] if ang or beta else 0
    c[2] = floor - lo[2] if floor else (3. if c[2] is None else c[2]) - mid[2]; x = x + c; room = np.array([8., 6, 6]); wall = min(x.min(), (room - x).min()); self_ = 9.
    if beta == 0 and sum(abs(k) * l for k, l in arcs) > 3:                                    # gap to itself in the plane of the bend, taken between places far apart along the sheet
        p = q[np.abs(q[:, 1] - half[1]) < 1e-9]; X = x[np.abs(q[:, 1] - half[1]) < 1e-9]; d = np.linalg.norm(X[:, None] - X[None], axis=-1); far = np.abs(p[:, None, 0] - p[None, :, 0]) > 1.2; self_ = float(d[far].min())
    assert wall > .05, (name, wall); return dict(name=name, kind=kind, ratio=ratio, al=al, half=[round(float(v), 5) for v in half], c=[round(float(v), 5) for v in c], arcs=b['arcs'], beta=beta, axis=list(map(float, axis)), ang=ang, mirror=not (ang or beta), gaps=dict(wall=round(float(wall), 4), self=round(self_, 4)), plain=plain)


def draw(seed):
    r = np.random.default_rng([seed, 77]); u = lambda a, b: round(float(r.uniform(a, b)), 3); lu = lambda a, b: float('%.3g' % 10**r.uniform(math.log10(a), math.log10(b))); o = []; rat = lambda: lu(1, 1e5)
    def plain(name, al=0, **k): R, t = lu(.6, 3), lu(.08, .3); l = min(u(1.6, 2.1), round(2.75 * R, 3)); h = (l, u(.6, 1.2), t / 2); return fin(name, rat(), al, h, [(1 / R, 2 * l)], c=(u(3.7, 4.3), 3, u(2.8, 3.2)), plain=R, **k)
    def ess(name, al=0): R1, R2, t = lu(.6, 1.5), lu(.6, 3), lu(.08, .3); l = u(1.7, 2.1); f = u(.4, .6) * 2 * l; f = min(f, round(2.2 * R1, 3)); return fin(name, rat(), al, (l, u(.6, 1.2), t / 2), [(1 / R1, f), (-1 / R2, 2 * l - f)], c=(u(3.7, 4.3), 3, u(2.8, 3.2)))
    for i in range(3): o.append(plain(f'P{i + 1}'))
    for i in range(2): o.append(ess(f'S{i + 1}'))
    for i in range(2): R, t = lu(.8, 3), lu(.08, .3); l, w = u(1.6, 2.), u(.7, 1.2); o.append(fin(f'T{i + 1}', rat(), 0, (l, w, t / 2), [(1 / R, 2 * (l + w))], beta=u(.35, 1.), c=(u(3.7, 4.3), u(2.9, 3.1), u(2.8, 3.2))))
    R, t = lu(.6, 1.5), lu(.08, .3); l = min(u(1.6, 2.), round(2.6 * R, 3)); a = r.normal(size=3); o.append(fin('U1', rat(), 0, (l, u(.7, 1.2), t / 2), [(1 / R, 2 * l)], axis=[round(float(v), 3) for v in a], ang=u(.4, 1.2), c=(u(3.7, 4.3), u(2.85, 3.15), u(2.8, 3.2))))
    o.append(plain('D1', 1000)); o.append(ess('D2', 10000)); return o


FIX = lambda: [fin('F1', 100., 0, (1.8, 1., .05), [(1 / .9, 3.6)], floor=.1, plain=.9, c=(3.87, 3, 0)), fin('F2', 100., 0, (1.9, 1., .05), [(1 / .9, 2.), (-1 / 1.5, 1.8)], floor=.1, c=(3.87, 3, 0)),
               fin('R1', 100., 0, (2., 1., .05), [(1 / .6628, 4.)], plain=.6628), fin('H1', 100., 0, (2., 1., .05), [(0, 4 - 1.5 * math.pi * .5 - .3), (2., 1.5 * math.pi * .5), (0, .3)]),
               fin('C1', 100., 0, (2., 1., .05), [(1., 4.)], plain=1.), fin('C7', 100., 0, (2., 1., .05), [(1 / .7, 4.)], plain=.7)]
if __name__ == '__main__': S = FIX() + (draw(int(sys.argv[1])) if len(sys.argv) > 1 else []); print('[' + ',\n'.join(json.dumps(s) for s in S) + ']')
