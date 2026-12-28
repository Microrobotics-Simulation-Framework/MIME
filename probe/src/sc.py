"""own scenes from a seed. Each is a plain dict of iface.py (room, blocks, solids with convex parts), turned as a whole; the lattice stays"""
import math, numpy as np, iface, mscene as ms
from iface import wall, rect, ledges, poly, cup, scene
KIND = ('poly3', 'poly4', 'poly5', 'poly6', 'poly7', 'thin', 'disc', 'two', 'cup', 'pit')
def rng(seed, *k): return np.random.default_rng([seed, *k])
def hull(r, n, a, b):
    """convex, n sides: random corners on an ellipse, no two too close"""
    while True:
        t = np.sort(r.uniform(0, 2*np.pi, n)); d = np.diff(np.r_[t, t[0]+2*np.pi])
        if d.min() > 1.4/n and d.max() < 2.7: return np.stack([a*np.cos(t), b*np.sin(t)], 1)
def turn(P, t): c, s = math.cos(t), math.sin(t); return np.asarray(P, float)@np.array([[c, s], [-s, c]])
def at(P, x, g, k=0): P = np.asarray(P, float); return poly(P, k, (x, g-P[:, 1].min()), 0., (0, 0))
def ring(c, r, n): t = 2*np.pi*(np.arange(n)+.5)/n; r = r/math.sqrt(math.sin(2*math.pi/n)/(2*math.pi/n)); return np.stack([c[0]+r*np.cos(t), c[1]+r*np.sin(t)], 1)
def fix(sc):
    """reference point = middle of the body"""
    for s in sc['solids']: s['ref'] = s['disc'][:2] if s['disc'] else ms.cen(np.array(s['rim'][0])).tolist()
    return sc
W0 = lambda: wall(rect(0, 0, 7.4, 5.4))
def body(r, kind, g, x):
    a, b = r.uniform(.65, 1.2), r.uniform(.4, .8)
    if kind == 'thin': t = float(np.exp(r.uniform(np.log(.02), np.log(.1)))); return at(turn(rect(-a, -.5*t, a, .5*t), r.normal(0, .25)), x, g)
    if kind == 'disc': return iface.disc((x, a*.8+g), a*.8)
    if kind == 'poly4' and r.random() < .5: return at(turn(rect(-a, -b, a, b), r.normal(0, .03)), x, g)
    return at(turn(hull(r, int(kind[4:]), a, b), r.uniform(0, 6.28)), x, g)
def make(seed, i, move=False):
    """scene number i (at rest); move: room to travel is left"""
    r = rng(seed, i, int(move)); kind = KIND[i % 10]; g = float(np.exp(r.uniform(np.log(.001 if not move else .03), np.log(2. if not move else 1.)))); x = r.uniform(2.2, 5.0); W = W0(); info = dict(kind=kind, gap=g)
    if kind == 'two':
        A = body(r, 'poly%d' % r.integers(3, 7), g, 2.4); g2 = float(np.exp(r.uniform(np.log(.001 if not move else .03), np.log(.5)))); y = r.uniform(.05, .8); B = body(r, 'poly%d' % r.integers(4, 7), y, 0.); B['body'] = 1; lo, hi = 2.4, 5.6; sh = lambda x: dict(B, ref=[B['ref'][0]+x, B['ref'][1]], rim=[(np.array(p)+[x, 0]).tolist() for p in B['rim']], conv=[(np.array(p)+[x, 0]).tolist() for p in B['conv']])
        for _ in range(60): m = .5*(lo+hi); d = iface.gap(A, sh(m)); lo, hi = (lo, m) if d is not None and d > g2 else (m, hi)
        S = [A, sh(hi)]; info['gap2'] = g2
    elif kind == 'cup': t = r.uniform(.1, .3); w = float(np.exp(r.uniform(np.log(.02), np.log(.5)))); h = r.uniform(.8, 1.3); S = [cup((x, g+h/2), w+2*t, h, t, 0. if r.random() < .5 else math.pi)]; info['slot'] = w
    elif kind == 'pit': W = ledges(7.4, 5.4, [(1., 2.7, 1.6, 'low'), (4.6, 6.2, 1.6, 'low')]); g = min(g, .4); info['gap'] = g; S = [poly(rect(-.95+g, -.8, .95-g*r.uniform(.6, 1.4), .8), 0, (3.65, .8+r.uniform(.3, .9)), 0., (0, 0))]
    else: S = [body(r, kind, g, x)]
    th = r.uniform(-math.pi, math.pi); off = r.uniform(0, 1, (3, 2)); sc = fix(iface.turned(scene(kind, 't', W, S), th)); info['turn'] = th; info['faults'] = iface.check(sc)[0]; return sc, off, info
def polys(sc, S=None, n=96): S = S or sc['solids']; return np.array(sc['wall']['rooms'][0], float), [ring(s['disc'][:2], s['disc'][2], n) if s['disc'] else np.array(s['rim'][0], float) for s in S], np.array([s['ref'] for s in S], float)
def pts(r, room, B, n=250, m=80):
    """points in the fluid: anywhere, and near the bodies (within .3 or inside the film)"""
    lo, hi = room.min(0), room.max(0); X = r.uniform(lo, hi, (6*n, 2)); ok = lambda X: ms.inpoly(X, room) & ~np.any([ms.inpoly(X, b) for b in B], 0); X = X[ok(X)][:n]; Y = []
    seg = np.concatenate([np.stack([p, np.roll(p, -1, 0)], 1) for p in [room]+B])
    for b in B:
        q = np.roll(b, -1, 0); L = np.hypot(*(q-b).T); k = r.choice(len(b), m, p=L/L.sum()); u = b[k]+(q-b)[k]*r.random((m, 1)); nr = np.stack([(q-b)[k, 1], -(q-b)[k, 0]], 1)/L[k, None]; h = np.full(m, .3)
        for i in range(m):
            for s in seg:
                e = s[1]-s[0]; d = nr[i, 0]*e[1]-nr[i, 1]*e[0]
                if abs(d) < 1e-9: continue
                y = s[0]-u[i]; t = (y[0]*e[1]-y[1]*e[0])/d; v = (y[0]*nr[i, 1]-y[1]*nr[i, 0])/d
                if t > 1e-9 and -1e-9 < v < 1+1e-9: h[i] = min(h[i], t)
        Y.append(u+nr*h[:, None]*r.uniform(.1, .9, (m, 1)))
    Y = np.concatenate(Y); return X, Y[ok(Y)]
if __name__ == '__main__':
    import sys
    for i in range(20): s, o, f = make(int(sys.argv[1]), i); print(i, f)
    for i in range(10): s, o, f = make(int(sys.argv[1]), i, True); print(i, f)
