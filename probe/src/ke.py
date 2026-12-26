"""ke.py OUT scene=plate|cube|ball gap= j=0,1,.. step= dir=x,y at=x,y co=0|1 more=14 (points of a second look at the places dbl=..): resting flow at places along a line; resistance and integral of half the squared speed (6 x 6)."""
import sys, json, time
import numpy as np
import geo, mix
from mix import Cols, local, jit, one_d
a = dict(scene='plate', gap='0.5', j='0', step='.04', dir='.8,.6', at='3.47,3.58', org='.37,.21,-.3', co='0', n='7', more='14', dbl='', frozen='', reach='1.25', win='', h='1'); a.update(q.split('=', 1) for q in sys.argv[2:]); vec = lambda k: np.array([float(x) for x in a[k].split(',')])


@jit
def grads(X, F, V, cen, h, sf, se, vb, ve, a_s, a_v, off, C, G):
    """G[p, k, d, m] += derivative d of component k of the potential, motion m; C coefficients"""
    T = np.zeros((3, 4, 3)); M = np.empty(4); nm = C.shape[1]
    for p in range(len(X)):
        for a in range(len(cen)):
            for d in range(3): one_d(X[p, d], cen[a, d], h, T[d], False)
            ns = a_s[a + 1] - a_s[a]
            for i in range(ns + a_v[a + 1] - a_v[a]):
                if i < ns: e = se[a_s[a] + i]
                else: e = ve[a_v[a] + i - ns]
                x, y, z = T[0, e[0]], T[1, e[1]], T[2, e[2]]; M[0] = x[0] * y[0] * z[0]; M[1] = x[1] * y[0] * z[0]; M[2] = x[0] * y[1] * z[0]; M[3] = x[0] * y[0] * z[1]
                if M[0] == 0. and M[1] == 0. and M[2] == 0. and M[3] == 0.: continue
                for k in range(3):
                    if i < ns: f = F[:, sf[a_s[a] + i], p]; c = off[a] + k * ns + i
                    else: f = V[:, k, vb[a_v[a] + i - ns], p]; c = off[a] + 3 * ns + i - ns
                    for d in range(3):
                        g = f[0] * M[1 + d] + f[1 + d] * M[0]
                        for m in range(nm): G[p, k, d, m] += g * C[c, m]


def energy(s, x, n):
    """half the integral of the squared speed of the solved field, n points a direction"""
    A = s.lv0; Cf = x * A.t[:, None]; E = np.zeros((s.nm, s.nm)); vol = 0.
    for act, ids in s.G.items():
        act = [A.ix[c] for c in act if c in A.ix]; C = [Cols(A.keys[i]) for i in act]; o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); near = {b for i in act for b, c in enumerate(A.keys[i]) if c}; rich = any(c in (1, 2, 4, 5) for i in act for c in A.keys[i]) or bool(s.win and near); c = -np.concatenate([Cf[A.off[i]:A.off[i + 1]] for i in act]) if act else None; cat = lambda q: np.concatenate([getattr(z, q) for z in C]); cen = s.org + s.h * (np.array([A.cells[i] for i in act]).reshape(-1, 3) + .5)
        for X, W in s.chunks(ids, n, 0):
            L, F, V = local(s.sc, X, near, rich, s.win); G = np.ascontiguousarray(L[1:4].transpose(3, 1, 0, 2)).copy()
            if act: grads(X, F, V, cen, s.h, cat('sf'), cat('se'), cat('vb'), cat('ve'), np.cumsum([0] + [z.ns for z in C]), np.cumsum([0] + [z.nv for z in C]), o, c, G)
            u = np.stack([G[:, 2, 1] - G[:, 1, 2], G[:, 0, 2] - G[:, 2, 0], G[:, 1, 0] - G[:, 0, 1]], 1); q = (np.sqrt(W)[:, None, None] * u).reshape(-1, s.nm); E += q.T @ q; vol += W.sum()
    return (E / 2).tolist(), float(vol)


def one(j):
    t0 = time.time(); g = float(a['gap']); s = j * float(a['step']); at = vec('at') + s * vec('dir'); org = vec('org')
    make = lambda p: dict(plate=geo.plate, cube=geo.cube, ball=geo.ball)[a['scene']](g, at=tuple(p))
    if a['co'] == '1': org = org + s * np.append(vec('dir'), 0.)
    R = mix.Room(make(at), float(a['h']), org, 0, float(a['reach']), 2, int(a['n']), win=tuple(vec('win')) if a['win'] else None, rule_sc=make(vec('at') + float(a['frozen']) * float(a['step']) * vec('dir')) if a['frozen'] else None, log=lambda *x, **k: None); R.setup(32); F = R.solve(90, log=lambda *x, **k: None); t1 = time.time(); K, vol = energy(R, R.x, int(a['n'])); o = dict(j=j, s=s, cells=len(R.lv0.cells), rich=sum(any(k) for k in R.lv0.keys), unknowns=R.lv0.N, points=R.np, volume=vol, R=F.tolist(), K=K, ran=R.ran, left=R.last, t=time.time() - t0, t_energy=time.time() - t1)
    if a['dbl'] and j in [float(q) for q in a['dbl'].split(',')]: o['K2'] = energy(R, R.x, int(a['more']))[0]; o['t2'] = time.time() - t0
    return o


out = dict(args=a, form='second', rows=[])
for j in a['j'].split(','):
    o = one(float(j)); out['rows'].append(o); json.dump(out, open(sys.argv[1], 'w')); print(j, 'rich', o['rich'], 'vol %.8f' % o['volume'], 'R', np.round(np.diag(o['R']), 4), 'K', np.round(np.diag(o['K']), 6), 'K2-K', np.diag(o['K2']) - np.diag(o['K']) if 'K2' in o else '', 'ran', o['ran'], 'left %.0e' % o['left'], '%.0f s, energy %.0f' % (o['t'], o['t_energy']), flush=True)
