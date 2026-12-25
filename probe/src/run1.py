"""run1.py CASE [options of join.py]: join.py unchanged but for: cases Z:WIDTH:PLACE:I of closed rooms joined by one narrow channel in a big box (the same drawings as the other code's), one load replaced by the force that would push flow through the channel and must do nothing (plus a body load of equal energy),
a second direct solve beside the reference, and the flow into the closed room of every arm's last field, read from the stored fluxes."""
import json, os, sys, time, numpy as np, scipy.sparse as sp
import scenes, own, fref, jmap


def _needs():
    import join


LD = np.longdouble
LO, HI = np.array([-5.6, -5.4, -5.7]), np.array([5.7, 5.6, 5.3])
old, ans, lp = scenes.case, fref.answer, jmap.loop
X = {}


def case(k):
    if k[0] != 'Z':
        return old(k)
    q = k.split(':')
    x, kd = (q[2] + ',u').split(',')[:2]
    r = np.random.default_rng([52903, 5, int(q[3])])
    u = r.uniform
    l, x, F = float(q[1]), float(x), 99.
    a, b = x - u(.25, .9), x + u(.25, .9)
    y, z = u(-1.7, 1.7, 2)
    S = [((a, -F, -F), (b, y, F)), ((a, y + l, -F), (b, F, F)), ((a, y, -F), (b, y + l, z)), ((a, y, z + l), (b, y + l, F))]
    B = [((0, 0, 0), (16, 16, 16))] + dict(u=[], h=[((16, 12, 12), (8, 8, 8))], t=[((12, 12, 12), (8, 8, 8)), ((28, 28, 28), (8, 8, 8))])[kd]
    X['end'] = b
    return dict(scene=dict(org=np.full(3, -8.), h=1., boxes=B, C=np.zeros(3), R=np.concatenate([[1., 0.], LO, HI, np.array(S, float).ravel()])), mass=0., kind='throat', gap=l, L=len(B) - 1, channel=True, width=l, name=k)


scenes.case = case


def press(sy, K, F, psi, gm, D0):
    if 'press' not in X:
        V, u, _, _ = own.solve(sy, K.tocsr(), F, psi, gm, D0)
        V = V.astype(float)
        s = np.sqrt((V**2).sum(0))
        X['press'] = K.T @ V[:, 1] * s[4] / s[1]
    F = F.copy()
    F[:, 5] = F[:, 4] + X['press']
    return F


def answer(sy, K, F, psi, gm, D0, *a, **q):
    try:
        V2, u2, E2, i2 = own.solve(sy, K, F, psi, gm, D0)
    except Exception as e:
        V2, i2 = None, dict(fail=str(e)[:200])
    U, V, E, i, C = ans(sy, K, F, psi, gm, D0, *a, **q)
    if V2 is not None:
        i2['field'] = float((np.sqrt(((V2 - V)**2).sum(0)) / np.sqrt((V.astype(LD)**2).sum(0))).max())
        if i2['last'] < (i['last'] if i['last'] is not None else 1):
            U, V = u2.astype(float), V2.astype(float)
            i['reading'] = 'second'
    i['own'] = i2
    X['V'] = V
    print('second solve', {k: v for k, v in i2.items() if k != 'hist'}, 'first last', i['last'], flush=True)
    return U, V, E, i, C


def loop(sy, jm, Dk, Dkt, cyc, F, psi, gm, D0, *a, **q):
    U, H = lp(sy, jm, Dk, Dkt, cyc, F, psi, gm, D0, *a, **q)
    if 'end' in X and 'S' in X:
        far = X['S'] > X['end'] + 1e-9
        c = far[sy.ends[:, 0]].astype(float) - far[sy.ends[:, 1]]
        row = sp.csr_matrix(c[None]) @ sy.F.tocsr()
        own_ = np.sqrt((row.multiply(row) @ sy.di)[0])
        f = own.mul(row.tocsr(), U.astype(LD))[0] - (c[:, None] * psi.astype(LD)).sum(0)
        X.setdefault('flow', []).append((f / own_ / np.sqrt((Dk(U)**2).sum(0))).astype(float).tolist())
        print('flow into the room, over its row and the energy', ['%.1e' % z for z in X['flow'][-1]], 'parts into it', int((c != 0).sum()), flush=True)
    return U, H


fref.answer, jmap.loop = answer, loop
import mg
s = open('join.py').read()
for a, b in (("F, psi, gm, G, D0 = loads(S, Lf, sy, cap);", "F, psi, gm, G, D0 = loads(S, Lf, sy, cap); X_['S'] = reach(S); F = press(sy, K, F, psi, gm, D0);"), ("F, psi, gm, G, D0 = loads(S, Lf, o.sy, o.jm.mp.cap);", "F, psi, gm, G, D0 = loads(S, Lf, o.sy, o.jm.mp.cap); X_['S'] = reach(S); F = press(o.sy, None, F, psi, gm, D0);"), ("def save(): ", "def save(): res['flow'] = X_.get('flow'); ")):
    assert s.count(a) == 1, a
    s = s.replace(a, b)


def reach(S):
    """the far end of every leaf along the channel, cut at the box"""
    return np.array([min((S.org + S.h0 / 2.**k * (np.array(q) + 1))[0], HI[0]) for k, q in S.leaf])


exec(compile(s, 'join.py', 'exec'), dict(__name__='__main__', X_=X, press=press, reach=reach))
