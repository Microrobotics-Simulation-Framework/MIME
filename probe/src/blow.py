"""The place where the present form's flow runs away: the frozen path() itself, one step that ends there, and one that ends beside it."""
import json, numpy as np, near, scenes, t1, present, iface
F = near.FORMS['P'](); sc, P, off = scenes.MOVE['corner'](.7772407531738281); X = t1.points(); E, V = F.near(sc, P, off, .5, [[[1., 0, 0]], [[0, 1., 0]], [[0, 0, 1.]], [[1., .6, 0]]], [None]*4, 1e4, X)
z = np.abs(V[3]).max(1); i = np.argsort(-z)[:6]; print('fastest places', X[i].tolist(), z[i].tolist(), 'places over 3:', int((z > 3).sum()), 'corners', np.array(iface.placed(sc, P)[0]['conv'][0]).tolist())
s2 = dict(sc, rho=100., paths=[dict(v=[1., .6, 0.], a=[0., 0, 0], om=0., ph=0.)])
for s in (.7772407531738281, .7762, .7783):
    r = present.path(s2, .5, tuple(off), .01, 1, pts=X, t0=s-.01); u = np.abs(np.nan_to_num(r['u'][0])).max(1); print('path step ending at', s, 'force', r['F'][0, 0].tolist(), 'largest speed', u.max(), 'places over 3:', int((u > 3).sum()), 'warn', r['warn'].tolist(), {k: v for k, v in r['marks'].items()}, 'K', r['K'].tolist(), flush=True)
