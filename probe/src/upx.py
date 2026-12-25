"""upx.py OUT ID[+ID..] [a=6,6,10] [b=8,8,12] [mc=N] [shrink=S] [tag=T] [hold=1]: upper side on the leaves of the answer, and the same integral again from random points that share nothing with the cut rules"""
import sys, os, json, time, resource, traceback, numpy as np
from geom import Ellipsoid
from d3geo import bodies
from upper3 import Points, Field
out = sys.argv[1]; kw = dict(a.split('=') for a in sys.argv[3:]); os.makedirs(out, exist_ok=True); P = json.load(open('poses.json')); od = lambda k, d: tuple(int(i) for i in kw.get(k, d).split(','))


def wet(c, X):
    o = ((X - c['cavity']['c'])**2).sum(1) < c['cavity']['r']**2
    for b in c['bodies']:
        for p in b['parts']:
            if p['kind'] == 'capsule': a = np.array(p['p']); t = np.array(p['q']) - a; z = np.clip((X - a) @ t / (t @ t), 0, 1); o &= ((X - a - z[:, None] * t)**2).sum(1) > p['r']**2
            elif p['kind'] == 'box': o &= (abs((X - p['c']) @ np.array(p['R'])) - p['half']).max(1) > 0
            else: o &= ((((X - p['c']) @ np.array(p['R'])) / p['axes'])**2).sum(1) > 1
    return o


def audit(c, F, lv, V, N, seed=1):
    """energy of the loads V (columns) by random points: a mixture over the leaves' boxes and, where given, the film; mean, standard error, share of the largest point"""
    r = np.random.default_rng(seed); E = np.zeros((len(lv), V.shape[1])); nf = F.nf; rig = F.rig; at = lambda lf, X, W: (lambda q: (q[2] + q[1] @ F.Z[(q[0][:, None] * nf + np.arange(nf)).ravel()]) @ V)(F.rows(lf, X, W))
    for i, lf in enumerate(lv):
        X, W = lf.q
        for a in range(0, len(W), 20000): E[i] += (at(lf, X[a:a + 20000], W[a:a + 20000])**2).sum(0)
    lo = np.array([l.x0 for l in lv]); hh = np.array([l.h for l in lv]); vol = hh**3; pi = (E / E.sum(0)).mean(1); pi = .8 * pi + .2 * vol / vol.sum(); f = c.get('film'); beta = .5 if f else 0.
    n1 = int(N * (1 - beta)); i = r.choice(len(lv), n1, p=pi); X = lo[i] + hh[i, None] * r.random((n1, 3)); dens = lambda X, i: (1 - beta) * pi[i] / vol[i]; key = {}
    ks = sorted({l.k for l in lv}, reverse=True)
    for j, l in enumerate(lv): key[(l.k,) + tuple(int(v) for v in l.I)] = j
    if f:
        R = np.array(f['R']); y = np.stack([r.uniform(-f['x'], f['x'], N - n1), r.uniform(-f['y'], f['y'], N - n1)], 1); H = f['h0'] + f['s'] * (y[:, 0] + f['x']); q = np.array(f['o']) + np.column_stack([y, H * r.random(N - n1)]) @ R.T; j = np.full(len(q), -1)
        for k in ks:
            I = np.floor((q - rig.org) / rig.hk(k)).astype(int); t = np.array([key.get((k,) + tuple(v), -1) for v in I.tolist()]); j = np.where(j < 0, t, j)
        lost = int((j < 0).sum()); X = np.concatenate([X, q[j >= 0]]); i = np.concatenate([i, j[j >= 0]])
    else: lost = 0
    w = wet(c, X); d = dens(X, i)
    if f: y = (X - f['o']) @ R; H = f['h0'] + f['s'] * (y[:, 0] + f['x']); inn = (abs(y[:, 0]) < f['x']) & (abs(y[:, 1]) < f['y']) & (y[:, 2] > 0) & (y[:, 2] < H); d = d + np.where(inn, beta / (4 * f['x'] * f['y'] * np.where(inn, H, 1)), 0)
    G = np.zeros((N, V.shape[1])); ix = np.flatnonzero(w); ix = ix[np.argsort(i[ix], kind='stable')]
    for g in np.split(ix, np.flatnonzero(np.diff(i[ix])) + 1):
        for a in range(0, len(g), 20000): s = g[a:a + 20000]; e = at(lv[i[s[0]]], X[s], 1 / d[s]); G[s] = (e.reshape(len(s), 6, -1)**2).sum(1)
    return dict(mean=G.mean(0).tolist(), se=(G.std(0) / N**.5).tolist(), top=(G.max(0) / G.sum(0)).tolist(), lost=lost, by_rule=E.sum(0).tolist())


for nm in sys.argv[2].split('+'):
    t = [time.time()]; tick = lambda: t.append(time.time()); c = P[nm]; o = dict(case=nm, kind=c['kind'], gap=c['gap'], opts=kw)
    try:
        g = (bodies(c), Ellipsoid(c['cavity']['c'], c['cavity']['r']), c['mid'], 1., int(kw.get('L', c['L'])), 3.); A = Points(*g, od('a', '6,6,10')); tick(); B = Points(*g, od('b', '8,8,12')); tick(); o['leaves'] = len(A.lv); o['points'] = [A.n, B.n]
        F = Field(A, B, float(kw.get('shrink', 0))).solve(A); tick(); o['UA'] = F.value(A).tolist(); o['U'] = F.value(B).tolist(); tick(); o['info'] = F.info
        if 'mc' in kw: V = np.array(list(c['loads'].values())).T; o['audit'] = audit(c, F, B.lv, V, int(kw['mc'])); tick(); print(nm, 'audit / rule - 1', np.round(np.array(o['audit']['mean']) / o['audit']['by_rule'] - 1, 5).tolist(), 'se', np.round(np.array(o['audit']['se']) / o['audit']['by_rule'], 5).tolist(), flush=True)
    except Exception as x: traceback.print_exc(); o['error'] = repr(x)
    o['t'] = np.diff(t).tolist(); o['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; json.dump(o, open('%s/%s%s.json' % (out, nm, kw.get('tag', '')), 'w'), default=lambda v: v.item()); print(nm, 't', np.round(o['t']).tolist(), 'peak %.1f' % (o['peak'] / 2**30), o.get('info'), o.get('error', ''), flush=True)
