"""plane scenes with many bodies. get(kind, n) -> scene in the shared form. kinds: row (room grows with n, gaps .01 to 2), clus (tight heap in one large room), slot (row on its way through a slot), far (loose, room grows), path kinds pa2, pa5"""
import sys, numpy as np, iface, fresh
from iface import scene, wall, rect, poly, disc
GAP = (.3, .01, 1., .1, 2., .03, .5, .01, .2)                                    # to the body before
FLO = (.1, .6, .01, 1., .3, .05, 1.4, .02, .8, .2)                                # to the floor
def shape(i, s=1.):
    k = i % 5; T = (0., 0., .3, -.35, .2, .15, 0., -.5, .5, -.25)[i % 10]
    P = [rect(-.8, -.45, .8, .45), None, [[-.8, -.5], [.8, -.5], [.1, .6]], rect(-.9, -.04, .9, .04), fresh.rounded(1.5, .8, .2)][k]; return None if P is None else (np.array(P)*s).tolist(), T
def put(i, x, y, b, s=1., turn=None):
    P, t = shape(i, s); t = t if turn is None else turn; return disc((x, y), .5*s, b) if P is None else poly(P, b, (x, y), t, (0, 0))
def low(i, s=1., turn=None): P, t = shape(i, s); t = t if turn is None else turn; return .5*s if P is None else fresh.low(P, t)
def ext(q): return (q['disc'][0]-q['disc'][2], q['disc'][0]+q['disc'][2]) if q['disc'] else (min(p[0] for p in q['rim'][0]), max(p[0] for p in q['rim'][0]))
def outl(q): return np.array(q['rim'][0]) if not q['disc'] else np.array(q['disc'][:2])+q['disc'][2]*np.stack([np.cos(z := 2*np.pi*np.arange(720)/720), np.sin(z)], 1)
def dist(a, b):
    A, B = outl(a), outl(b); f = lambda X, Y: min(float(np.hypot(*(X-p-np.clip(((X-p)@(q-p))/((q-p)@(q-p)), 0, 1)[:, None]*(q-p)).T).min()) for p, q in zip(Y, np.roll(Y, -1, 0))); return min(f(A, B), f(B, A))
def near(S, i, y, g, b, s=1., turn=None):
    """x at which body i has its smallest distance to all before it equal to g"""
    lo = max(ext(q)[1] for q in S)+2+g
    while lo > -20 and min(dist(put(i, lo, y, b, s, turn), q) for q in S) > g: lo -= min(.05, g)
    a, c = lo, lo+min(.05, g)*1.001
    for _ in range(45): m = (a+c)/2; a, c = (m, c) if min(dist(put(i, m, y, b, s, turn), q) for q in S) < g else (a, m)
    return put(i, c, y, b, s, turn)
def row(n, G=GAP, F=FLO, edge=.4, H=6.):
    S = [put(0, 0., low(0)+F[0], 0)]
    for i in range(1, n): S.append(near(S, i, low(i)+F[i], G[i-1], i))
    return S, H, edge
def shift(S, dx):
    for q in S:
        q['ref'][0] += dx
        if q['disc']: q['disc'][0] += dx
        for P in q['rim']+q['conv']:
            for p in P: p[0] += dx
    return S
def get(kind, n):
    if kind == 'row' or kind == 'far':
        S, H, e = row(n) if kind == 'row' else row(n, (1.5,)*9, (1.,)*10); a, b = min(ext(q)[0] for q in S), max(ext(q)[1] for q in S); S = shift(S, e+1.2-a); return scene('%s%d' % (kind, n), 'm', wall(rect(0, 0, b-a+2*e+2.4, H)), S)
    if kind == 'clus':                                                          # floors of three, gaps .01 to .1, one large room
        S = []; g = (.03, .01, .1, .02, .05, .01, .1, .03, .05, .02); y0 = 1.5; o = []
        for i in range(n):
            if i % 4 == 0: y0 = 1.5 if i == 0 else max(outl(q)[:, 1].max() for q in S)+.03; F = []
            q = put(i, 5.+.3*(i//4), y0+low(i), i) if not F else near(F, i, y0+low(i), g[i], i); F.append(q); S.append(q)
        return scene('clus%d' % n, 'm', wall(rect(0, 0, 14, 8)), S)
    if kind == 'slot':                                                          # upright posts from floor and roof leave a slot 1.05 high in the middle of the row
        S = [put(i, 0, 0, i) for i in range(1)]; S = [put(0, 0., 2.5, 0, .8, turn=0.)]
        for i in range(1, n): S.append(near(S, i, 2.5, (.2, .05, .5, .01, .3, .1, .2, .05, .4)[i-1], i, .8, turn=0.))
        a, b = min(ext(q)[0] for q in S), max(ext(q)[1] for q in S); S = shift(S, 1.4-a); L = b-a+2.8; m = float(np.mean(ext(S[n//2]))); u, v = m-.4, m+.4; lo, hi = 2., 3.05
        return scene('slot%d' % n, 'm', wall(rect(0, 0, L, 5), [rect(u, 0, v, lo), rect(u, hi, v, 5)], [[[0, 0], [u, 0], [u, lo], [v, lo], [v, 0], [L, 0], [L, 5], [v, 5], [v, hi], [u, hi], [u, 5], [0, 5]]]), S)
    if kind[:3] == 'rnd':                                                       # n bodies thrown at random, from a seed: any shape, thickness down to .02, turn, gaps down to .01
        r = np.random.default_rng([int(kind[3:]), n]); W, H = 4.+1.9*n, 6.; S = []
        while len(S) < n:
            b = len(S); k = int(r.integers(0, 5)); t = float(r.uniform(-1.6, 1.6)); g = float(np.exp(r.uniform(np.log(.01), 0))); th = float(np.exp(r.uniform(np.log(.02), np.log(.2)))); w = float(r.uniform(.9, 1.7)); P = [rect(-w/2, -.35, w/2, .35), None, [[-w/2, -.4], [w/2, -.4], [.1, .5]], rect(-w/2, -th/2, w/2, th/2), fresh.rounded(w, .7, .15)][k]; mk = lambda x, y: disc((x, y), .3*w, b) if P is None else poly(P, b, (x, y), t, (0, 0)); lo = .3*w if P is None else fresh.low(P, t)
            if not S: S.append(mk(1.6, lo+g)); continue
            y = lo+g if r.random() < .5 else float(r.uniform(1.2, H-1.2)); x = max(ext(q)[1] for q in S)+2.; d = lambda x: min(dist(mk(x, y), q) for q in S)
            while x > 1.2 and d(x) > g: x -= min(.05, g)
            if x <= 1.2: continue
            a, c = x, x+min(.05, g)*1.001
            for _ in range(40): m = (a+c)/2; a, c = (m, c) if d(m) < g else (a, m)
            q = mk(c, y); o = outl(q)
            if o[:, 0].max() < W-.05 and o[:, 0].min() > .05 and o[:, 1].max() < H-.05 and o[:, 1].min() > .005: S.append(q)
        return scene('%s_%d' % (kind, n), 'm', wall(rect(0, 0, W, H)), S)
    if kind == 'pa':                                                            # one unit of time in dense fluid: 2 bodies, 5 bodies
        v = lambda *a: dict(v=list(a), a=[0., 0., 0.], om=0., ph=0.)
        if n == 2: return scene('pa2', 't', wall(rect(0, 0, 10, 6)), [poly(rect(-.8, -.45, .8, .45), 0, (2.6, 2.4), .25, (0, 0)), poly(fresh.rounded(1.3, .9, .2), 1, (5.9, 3.1), -.3, (0, 0))], [v(.8, .1, .2), v(-.7, -.2, 0.)], 100.)
        P = [((2.2, 1.4), rect(-.8, -.45, .8, .45), .25, (.7, .15, 0.)), ((5.1, 2.0), fresh.rounded(1.3, .9, .2), -.3, (-.5, .1, .1)), ((3.4, 4.2), rect(-.9, -.05, .9, .05), .4, (.4, -.5, 0.)), ((7.4, 3.9), [[-.8, -.5], [.8, -.5], [.1, .6]], .5, (-.6, -.3, 0.)), ((8.6, 1.5), None, 0., (-.7, .4, 0.))]
        return scene('pa5', 't', wall(rect(0, 0, 11, 6)), [disc(c, .5, i) if p is None else poly(p, i, c, t, (0, 0)) for i, (c, p, t, _) in enumerate(P)], [v(*q) for *_, q in P], 100.)
def geo(sc, t=0.):
    """outlines and reference points for the own forms"""
    import leanw as L
    S = iface.placed(sc, iface.pose(sc, t)); return [np.array(sc['wall']['rooms'][0], float)]+[L.ring(q['disc'][:2], q['disc'][2]) if q['disc'] else np.array(q['rim'][0], float) for q in S], [q['ref'] for q in S]
if __name__ == '__main__':
    for k in ('row', 'far', 'clus', 'slot'):
        for n in (1, 2, 3, 5, 10):
            sc = get(k, n); S = sc['solids']; d = [min(dist(S[i], S[j]) for j in range(i)) for i in range(1, n)]; R = np.array(sc['wall']['rooms'][0]); print(k, n, 'room', R.max(0), iface.check(sc), 'gaps', np.round(d, 4))
    for n in (2, 5): sc = get('pa', n); print(n, iface.check(sc, np.linspace(0, 1, 21)))
