"""ke.py OUT scene=plate|cube|ball gap= L= beta= top= j=0,1,.. step= dir=x,y at=x,y co=0|1 path=0,34 (cells halved for all places between) : resting flow at places along a line; resistance and integral of half the squared speed (6 x 6), with the matrix's points and twice as many."""
import os, sys
os.environ.setdefault('NQ', '6')
import json, time
import numpy as np
import rimrun, plrun, mine, lean, space, boxrig, ball
from geom import gauss01
from disc import bern
from facemap import FaceMap
a = dict(scene='plate', gap='0.5', L='1', beta='0.5', top='1', j='0', step='.04', dir='.8,.6', at='3.47,3.58', co='0', path='', shift=''); a.update(q.split('=', 1) for q in sys.argv[2:]); vec = lambda k: np.array([float(x) for x in a[k].split(',')]); NQ = int(os.environ['NQ'])


class Wide(rimrun.Rim):
    """cells halved near the edges of the box at every place of the path"""
    more = [np.zeros(3)]
    def edges(s, a, b, u, L, top):
        for m in s.more:
            for p, l in rimrun.Rim.edges(s, a + m, b + m, u, L, top): yield p, l


class LD(lean.LDisc):
    """also keeps, a leaf at a time, the square of the velocity's functions"""
    def space(s, K, cells, of_leaf):
        Sp = super().space(K, cells, of_leaf)
        if not hasattr(s, 'mass'):
            s.mass = []; loc = Sp.local
            def local(i):
                q, X = loc(i); r, lf = s.rig, s.leaves[i]; o = [q]
                for n in (NQ, 2 * NQ):
                    if n == NQ: P, W = lf.q
                    else: g = gauss01(n); keep = boxrig.G4, boxrig.W4; boxrig.G4, boxrig.W4 = g; ball.RULE[0] = n; P, W = r.vol_quad(lf.x0, lf.h)[:2]; boxrig.G4, boxrig.W4 = keep; ball.RULE[0] = NQ
                    w, _, qs, _ = r.fields(P); t = (P - lf.a) / lf.l; sq = np.sqrt(W); A = (sq * w)[:, None] * (space.tens([bern(t[:, d], 2)[0] for d in range(3)]) @ X); B = (sq * qs)[:, None, None] * r.V(P); o.append((A.T @ A, np.einsum('pq,pcm->qcm', A, B, optimize=True), np.einsum('pcm,pcn->mn', B, B, optimize=True), float(W.sum())))
                s.mass.append(o); return q, X
            Sp.local = local
        return Sp


def energy(mass, U):
    K = []
    for z in (1, 2):
        E = np.zeros((6, 6)); vol = 0.
        for o in mass:
            G, g, b, v = o[z]; vol += v; E += b
            for c in range(3): x = U[3 * o[0] + c]; y = g[:, c].T @ x; E += x.T @ G @ x + y + y.T
        K.append((E / 2).tolist())
    return K, vol


def one(j):
    t0 = time.time(); g = float(a['gap']); s = j * float(a['step']); d = np.append(vec('dir'), 0.); q = mine.wallplate('th:W:%s:0' % g)
    if a['shift']: z = np.random.default_rng(int(a['shift'])).random(3) - .5; q.lo, q.hi = q.lo + z, q.hi + z
    base = q.lo.copy()
    if a['co'] == '1': q.lo, q.hi = q.lo - s * d, q.hi - s * d                           # the lattice moves with the body
    half = dict(plate=np.array([1., 1., .25]), cube=np.array([.5] * 3), ball=np.array([1.] * 3))[a['scene']]; c = (base if a['co'] == '1' else q.lo + s * d) + np.append(vec('at'), g + half[2]); L, b = int(a['L']), float(a['beta'])
    if a['scene'] == 'ball': r = ball.Ball(q, c, 1., L, b)
    else:
        if a['path']: u, v = vec('path'); Wide.more = [(k - j) * float(a['step']) * d for k in np.arange(u, v + 1, 2)]
        q.boxes = [(c - half, c + half)]; r = Wide(q, L, b, int(a['top'])); r.mid = c
    Y = LD(r); Y.assemble(); mass = Y.mass; n = Y.n; nl = Y.nl; P = lean.face_map(Y, FaceMap); e = P.fo.route(Y.net)[0], Y.gm; store = Y.store; S = lean.LSlots(Y); U, H, hit = lean.loop(S, Y, P, Y.load, e, 60, D0=Y.D0); K, vol = energy(mass, U)
    return dict(j=j, s=s, leaves=nl, unknowns=n, volume=vol, R=np.asarray(H[-1]['E']).tolist(), K=K[0], K2=K[1], steps=hit, ran=len(H) - 1, left=float(np.max(H[-1]['energy'])), t=time.time() - t0)


out = dict(args=a, form='today', NQ=NQ, rows=[])
for j in a['j'].split(','):
    o = one(float(j)); out['rows'].append(o); json.dump(out, open(sys.argv[1], 'w')); print(j, 'leaves', o['leaves'], 'vol %.8f' % o['volume'], 'R', np.round(np.diag(o['R']), 4), 'K', np.round(np.diag(o['K']), 6), 'K2-K', np.diag(o['K2']) - np.diag(o['K']), 'ran', o['ran'], 'left %.0e' % o['left'], '%.0f s' % o['t'], flush=True)
