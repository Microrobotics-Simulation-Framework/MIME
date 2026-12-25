"""python count3.py OUT.jsonl NAMES|all|d1  : cells the rule asks for, counted from the geometry alone. Lengths in outer cells unless said"""
import sys, json, time, resource, numpy as np
from rule3 import *
N = lambda r, g, k, e, b=1: dict(rho=r, gamma=g, kappa=k, eps=e, beta=b)
SETS = dict(F5=N(1.2, 1, 5, .25), G5=N(1.2, 1, 5, .5), P5c=N(1.2, 1, 5, 1.5), P5=N(1.2, 1, 5, 2, .7), P2=N(2, 2, 8, 3, .7), P1=N(3.2, 2, 12, 4, .5), old5=N(1.2, 1, 5, 2, .7))
off = np.array([.37, .21, .13]); org = np.array([-8.] * 3); R = np.linalg.qr(np.random.default_rng(1).standard_normal((3, 3)))[0]; R[:, 0] *= np.sign(np.linalg.det(R)); cav = Ball(off, 7, -1); ex, ey, ez = R.T


class Cloud:
    """ready points with their asks, one curved surface or line at a time"""
    def __init__(s, items, num, inside):
        X, S = [], []
        for fn, ask, la, lb in items(num):                   # la, lb: lengths of the patch; fn(u, v) on the unit square
            d = max(.35 * ask, 1e-6); a = [(np.arange(max(1, int(np.ceil(l / d)))) + .5) / max(1, int(np.ceil(l / d))) for l in (la, lb)]
            if len(a[0]) * len(a[1]) > 2e7: raise MemoryError('points')
            u, v = [q.ravel() for q in np.meshgrid(*a, indexing='ij')]; X.append(fn(u, v)); S.append(np.full(len(u), ask))
        s.X, s.S, s.num, s.smin, s.smax, s.inside = np.concatenate(X), np.concatenate(S), num, 0., 1., inside; Rule.classes(s)
    want = Rule.want
    def wet(s, lo, H): return ~s.inside(lo + .5 * H, np.sqrt(3) / 2 * H)


def helix(t, g, turns=1., rod=.35, pitch=1., half=1.5):
    """rod with one spiral fin of thickness t (along the axis), rim gap g, in a round tube of radius 1"""
    ri = 1 - g; at = lambda r, f, z: np.stack(np.broadcast_arrays(r * np.cos(f), r * np.sin(f), z), 1); F = 2 * np.pi * turns; z0 = -.5 * pitch * turns
    def items(n):
        e = min(t, g) / n['eps']
        for sg in (-1, 1):
            yield lambda u, v, sg=sg: at(rod + v * (ri - rod), u * F, z0 + pitch * turns * u + sg * t / 2), t / n['rho'], F * ri, ri - rod
            yield lambda u, v, sg=sg: at(ri + 0 * u, u * F, z0 + pitch * turns * u + sg * t / 2), e, np.hypot(F * ri, pitch * turns), 0.
            for w in (0., 1.): yield lambda u, v, sg=sg, w=w: at(rod + u * (ri - rod), w * F + 0 * u, z0 + pitch * turns * w + sg * t / 2), t / n['eps'], ri - rod, 0.
        yield lambda u, v: at(rod + 0 * u, u * 2 * np.pi, (2 * v - 1) * 1.), rod / n['rho'], 2 * np.pi * rod, 2.
        yield lambda u, v: at(1. + 0 * u, u * 2 * np.pi, (2 * v - 1) * half), 1. / n['rho'], 2 * np.pi, 2 * half
    def inside(X, r):
        q = np.hypot(X[:, 0], X[:, 1]); f = np.arctan2(X[:, 1], X[:, 0]) % (2 * np.pi); z = z0 + pitch * f / (2 * np.pi); return (q > 1 + r) | (abs(X[:, 2]) > half + r) | (q < rod - r) & (abs(X[:, 2]) < 1 - r) | (abs(X[:, 2] - z) < t / 2 - r * np.hypot(1, pitch / (2 * np.pi * rod))) & (q < ri - r)
    return items, inside, dict(org=np.array([-1.0371, -1.0213, -1.5177]), h=.25, n0=(9, 9, 13))


def hole(t, a, L=2.):
    """square plate, half side L, thickness t, one round hole of radius a, in a cavity of 7"""
    def items(n):
        e = min(t, 2 * a) / n['eps']; P = lambda x, y, z: off + np.stack(np.broadcast_arrays(x, y, z), 1) @ R.T
        for sg in (-1, 1):
            yield lambda u, v, sg=sg: P((2 * u - 1) * L, (2 * v - 1) * L, 0 * u + sg * t / 2), t / n['rho'], 2 * L, 2 * L
            yield lambda u, v, sg=sg: P(a * np.cos(2 * np.pi * u), a * np.sin(2 * np.pi * u), 0 * u + sg * t / 2), e, 2 * np.pi * a, 0.
            for k in range(4):
                c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]; yield lambda u, v, sg=sg, c=c, s=s: P(c * L - s * (2 * u - 1) * L, s * L + c * (2 * u - 1) * L, 0 * u + sg * t / 2), t / n['eps'], 2 * L, 0.
        yield lambda u, v: P(a * np.cos(2 * np.pi * u), a * np.sin(2 * np.pi * u), (v - .5) * t), a / n['rho'], 2 * np.pi * a, t
    def inside(X, r): y = (X - off) @ R; q = np.hypot(y[:, 0], y[:, 1]); return (nr(X - off) > 7 + r) | (abs(y[:, 2]) < t / 2 - r) & (abs(y[:, :2]).max(1) < L - r) & (q > a + r)
    return items, inside, dict(org=org, h=1., n0=16)


def fins(t, d, n=6, half=2.):
    """tube of radius 1 with n straight inner fins of height d, thickness t"""
    def items(q):
        for k in range(n):
            f = 2 * np.pi * k / n + .1; c, s = np.cos(f), np.sin(f); at = lambda x, y, z, c=c, s=s: np.stack([c * x - s * y, s * x + c * y, z], 1)
            for sg in (-1, 1): yield lambda u, v, sg=sg, at=at: at(1 - d * v, 0 * u + sg * t / 2, (2 * u - 1) * half), t / q['rho'], 2 * half, d; yield lambda u, v, sg=sg, at=at: at(1 - d + 0 * u, 0 * u + sg * t / 2, (2 * u - 1) * half), t / q['eps'], 2 * half, 0.
        yield lambda u, v: np.stack([np.cos(2 * np.pi * u), np.sin(2 * np.pi * u), (2 * v - 1) * half], 1), 1 / q['rho'], 2 * np.pi, 2 * half
    def inside(X, r):
        w = np.hypot(X[:, 0], X[:, 1]); out = (w > 1 + r) | (abs(X[:, 2]) > half + r)
        for k in range(n): f = 2 * np.pi * k / n + .1; x, y = np.cos(f) * X[:, 0] + np.sin(f) * X[:, 1], -np.sin(f) * X[:, 0] + np.cos(f) * X[:, 1]; out |= (x > 1 - d + r) & (abs(y) < t / 2 - r)
        return out
    return items, inside, dict(org=np.array([-1.0371, -1.0213, -2.0177]), h=.25, n0=(9, 9, 17))


def d1(name):
    z = json.load(open('poses.json'))[name]; sh, body, join = [], [], []
    for b, q in enumerate(z['bodies']):
        for w in q['parts']:
            sh.append(Box(w['c'], w['half'], w['R']) if w['kind'] == 'box' else Capsule(w['p'], w['q'], w['r']) if w['kind'] == 'capsule' else Ball(w['c'], w['axes'][0])); body.append(b)
    j = [(a, c) for a in range(len(sh)) for c in range(a) if body[a] == body[c]]; sh.append(Ball(z['cavity']['c'], z['cavity']['r'], -1)); return sh, dict(body=body + [9], join=j)


def slabs(g, s=0.): return [Box(off, [1.6, 1.3, .5], R), Box(off + R @ [s, 0, 1 + g], [1.6, 1.3, .5], R), cav]
def level(g, hs=(1.6, 1.3, .5), T=np.eye(3)):
    V = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * hs @ np.transpose(T); return [Box([.37, .21, -3.87 + g - V[:, 2].min()], hs, T), Plane([0, 0, -3.87], [0, 0, 1], 8.)]
def tilt(a): return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
def cube(): return [Plane([0, 0, -3.87], [0, 0, 1], 8.)]


CASES = {}
for g in (.1, .01, .001, 1e-4): CASES['ball at a wall, gap %g' % g] = lambda g=g: ([Ball([.37, .21, -3.87 + g + 1.6], 1.6), Plane([0, 0, -3.87], [0, 0, 1], 8.)], {})
for g in (.1, .03, .01, .003, .001): CASES['box 3.2 x 2.6 x 1 level over a wall, gap %g' % g] = lambda g=g: (level(g), {})
for g in (.1, .03, .01): CASES['same box tilted by 0.1, gap %g' % g] = lambda g=g: (level(g, T=tilt(.1)), {})
for g in (.1, .03, .01): CASES['two slabs face to face, gap %g' % g] = lambda g=g: (slabs(g), {})
for r in (.16, .05, .016): CASES['rod of length 3.2, radius %g, free' % r] = lambda r=r: ([Capsule(off - 1.6 * ex, off + 1.6 * ex, r), cav], {})
for r in (.16, .05): CASES['six rods of radius %g, length 3.2' % r] = lambda r=r: ([Capsule(off + 1.2 * (np.cos(k) * ex + np.sin(k) * ey) - 1.6 * ez, off + 1.2 * (np.cos(k) * ex + np.sin(k) * ey) + 1.6 * (ez + .2 * ex), r) for k in np.arange(6) * np.pi / 3] + [cav], {})
for g in (.1, .01, .001): CASES['rod of radius 0.3, length 3, lying along a wall, gap %g' % g] = lambda g=g: ([Capsule([-1.13, .21, -3.57 + g], [1.87, .21, -3.57 + g], .3), Plane([0, 0, -3.87], [0, 0, 1], 8.)], {})
for t in (.3, .1, .03, .01): CASES['plate 3.2 x 2.6, thickness %g, free' % t] = lambda t=t: ([Box(off, [1.6, 1.3, t / 2], R), cav], {})
for t, a in ((.3, .15), (.1, .05), (.1, .2), (.03, .01)): CASES['plate 4 x 4 x %g with a round hole of radius %g' % (t, a)] = lambda t=t, a=a: hole(t, a)
for t, d in ((.1, .5), (.03, .5), (.01, .5)): CASES['tube of radius 1 with six fins %g thick, 0.5 high (outer cell 0.25)' % t] = lambda t=t, d=d: fins(t, d)
for t, g in ((.1, .1), (.1, .03), (.03, .1), (.03, .03), (.1, .01), (.01, .1)): CASES['helix: one turn of fin %g thick, rim gap %g, tube radius 1 (outer cell 0.25)' % (t, g)] = lambda t=t, g=g: helix(t, g)


def count(name, st, most=3e6):
    t0 = time.time(); q = d1(name) if name[0] == 'p' and name[1:].isdigit() else CASES[name](); o = dict(org=org, h=1., n0=16); r = dict(case=name, set=st)
    try:
        if callable(q[0]): rule = Cloud(q[0], SETS[st], q[1]); o = q[2]
        else:
            rule = Rule(q[0], SETS[st], **q[1], own=st != 'old5', edge=st != 'old5')
            if isinstance(q[0][-1], Plane): b0 = rule.wet; rule.wet = lambda lo, H: b0(lo, H) & (abs(lo[:, 0] + H / 2) < 6) & (abs(lo[:, 1] + H / 2) < 6) & (lo[:, 2] < 4)
        S, n = tree(rule, o['org'], o['h'], o['n0'], most=most); r.update(points=rule.points, levels=len(S), leaves=n)
    except MemoryError as e: r['stopped'] = str(e)
    r.update(t=round(time.time() - t0, 1), peak=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); return r


if __name__ == '__main__':
    out, what = sys.argv[1:3]; sets = sys.argv[3].split(',') if len(sys.argv) > 3 else ['P5', 'P2', 'P1', 'old5']
    L = [k for i, k in enumerate(k for k, v in json.load(open('poses.json')).items() if v['gap'] in (.3, .1, .03, .01, .003) and all(p['kind'] != 'ellipsoid' or np.ptp(p['axes']) == 0 for b in v['bodies'] for p in b['parts'])) if i % int(what[3:]) == 0] if what[:3] == 'd1/' else list(CASES) if what == 'all' else [list(CASES)[int(i)] for i in what[1:].split(',')] if what[0] == '#' else what.split(',')
    for n in L:
        for s in sets: r = count(n, s); open(out, 'a').write(json.dumps(r) + '\n'); print(r, flush=True)
