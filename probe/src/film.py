"""Film scenes, eight kinds, seeded: long flat, disc on floor, two rounded bodies, film with a pocket, channel nearly filled (open ends), two boxes face to face, corner (two films), film ending over a ledge.
Probe points of each scene: the middle and a quarter of the gap along every film under .15 wide."""
import numpy as np, gen
from iface import *
from iface import _outline, sides
from gen import lg, bring, shifted, room, clear, X, Y
KIND = ('long', 'disc', 'pair', 'pocket', 'open', 'face', 'corner', 'ledge')
def tilt(r): return 0. if r.random() < .5 else float(r.uniform(-.03, .03))
def make(r, k):
    g = lg(r, 1e-3, .1); w = room()
    if k == 0: return w, [bring(w, [], box((4.5, 3.), r.uniform(2.5, 6.), lg(r, .05, 1.2), tilt(r)), (0, -1), g)]
    if k == 1: a = r.uniform(.8, 2.2); return w, [bring(w, [], disc((r.uniform(2.6, 6.4), 3.), a), (0, -1), g)]
    if k == 2:
        a = disc((2.9, 3.+r.uniform(-.5, .5)), r.uniform(.6, 1.6)); b = disc((7.4, 3.), r.uniform(.5, 1.2), 1) if r.random() < .6 else gen.blunt(r, 1, (7.4, 3.), (.6, 1.1)); return w, [a, bring(w, [a], b, (-1, r.uniform(-.1, .1)), g)]
    if k == 3: return w, [bring(w, [], comb((4.5, 3.), int(r.integers(2, 4)), r.uniform(.3, 1.), r.uniform(.3, 1.3), lg(r, .05, .6), r.uniform(.2, .6), tilt(r)), (0, -1), g)]
    if k == 4:
        H = r.uniform(1.2, 3.); g2 = lg(r, 1e-3, .1); w = wall(rect(0, 0, X, H), ends=[LEFT(H), RIGHT(X, H)]); x = r.uniform(3.5, 5.5)
        return w, [disc((x, g+(H-g-g2)/2), (H-g-g2)/2) if r.random() < .3 else box((x, g+(H-g-g2)/2), r.uniform(.6, 3.), H-g-g2)]
    if k == 5: a = box((4.2, 1.8), r.uniform(1.5, 4.), r.uniform(.3, 1.2), float(r.uniform(-.2, .2))*(r.random() < .5)); t = 0. if a['rim'][0][0][1] == a['rim'][0][1][1] else np.arctan2(a['rim'][0][1][1]-a['rim'][0][0][1], a['rim'][0][1][0]-a['rim'][0][0][0]); return w, [a, bring(w, [a], box((4.2+r.uniform(-1.4, 1.4), 4.8), r.uniform(1.5, 4.), r.uniform(.3, 1.), float(t), 1), (0, -1), g)]
    if k == 6: a = bring(w, [], box((4.5, 3.), r.uniform(1., 3.5), r.uniform(.6, 3.)), (0, -1), g); q = shifted(a, (0, 1)); q = bring(w, [], q, (-1, 0), lg(r, 1e-3, .1)); return w, [shifted(q, (0, -1))]
    x = r.uniform(3., 5.); w = ledges(X, Y, [(x, x+r.uniform(.8, 3.), r.uniform(.8, 2.4), 'low')]); return w, [bring(w, [], box((x+r.uniform(-1., 1.5), 4.5), r.uniform(1.5, 4.), r.uniform(.2, 1.2), tilt(r)), (0, -1), g)]
def inner(sc, n=12):
    P = sc['solids']; o = []; L = [sides(sc['wall']['rooms'])]+[sides(_outline(s, 2880)) for s in P]
    for i, s in enumerate(P):
        a, b = L[i+1]; m = np.maximum(np.ceil(np.hypot(*(b-a).T)/.04).astype(int), 1); p = np.concatenate([u+(v-u)*(np.arange(k)[:, None]+.5)/k for u, v, k in zip(a, b, m)]); p = p[:: max(1, len(p)//1500)]
        A = np.concatenate([l[0] for j, l in enumerate(L) if j != i+1]); B = np.concatenate([l[1] for j, l in enumerate(L) if j != i+1]); e = B-A; t = np.clip(((p[:, None]-A)*e).sum(2)/np.maximum((e*e).sum(1), 1e-300), 0, 1); q = A+t[..., None]*e; d = np.hypot(*(np.moveaxis(q-p[:, None], 2, 0))); j = d.argmin(1); f = np.arange(len(p)); d = d[f, j]; q = q[f, j]; k = np.flatnonzero(d < .15)
        if len(k):
            k = k[np.unique(np.linspace(0, len(k)-1, n).round().astype(int))]; o += [(p[k]+q[k])/2, .75*p[k]+.25*q[k]]
    o = np.concatenate(o) if o else np.zeros((0, 2)); return o[influid(sc, P, o)].tolist()
def one(seed, name):
    k, n = int(name[2]), int(name[3:])
    for tr in range(200):
        r = np.random.default_rng([seed, 4242, k, n, tr])
        try: w, S = make(r, k); sc = scene(name, KIND[k], w, S)
        except (ValueError, IndexError): continue
        if r.random() < .5: sc = turned(sc, float(r.uniform(-.7, .7)))
        bad, G = check(sc, (0.,), 9e-4)
        if not bad: sc['probe'] = inner(sc); return dict(sc, least=float(min(G)), tries=tr, off=r.uniform(0, 1, 2).tolist(), off2=r.uniform(0, 1, 2).tolist())
    raise RuntimeError(name)
