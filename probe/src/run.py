"""run.py OUT key=value ...: resistance of the plate over the floor. gap, tilt=ax,ay,az, at=x,y; org=x,y,z or a seed; turn=ax,ay,az of the lattice; n, beta, eps, smooth;
lv=H:PLACE:LIST/... the sets of cells (each finer one on break planes that contain the coarser one's); ar=LIST,LIST,...;... one solve for each group, '-' leaves a set out."""
import sys, json, time
import numpy as np
from pf import *

LIST = {'50': L50, '59': L59, '110': L110, '86': L86, '30': ((2,), -1), '39': ((2, 0, 0, 0), -1), 'S': ((-1,), 3), 'S4': ((-1,), 4), '80': ((3, 0, 0, 0), 3), '74': ((2, 0, 0, 0), 4), 'M': ((3, 1, 1, 1) + (0,) * 8, 4), '113': ((3, 1, 1, 1), 3), 'V': ((2, 1, 1, 1) + (0,) * 8, -1), '59z': ((2, 0, 0, 0, 0), 3), '59T': ((2, 0, 0, 0, -1, -1, -1, -1, 0), 3), '59zG': ((2, 0, 0, 0, -1, 0, 0, 0), 3), '59TG': ((2, 0, 0, 0, -1, -1, -1, -1, -1, 0, 0, 0), 3), '-': None}


def place(po, name):
    """a set of cells by where their centres are, in the plate's own frame"""
    k = name.rstrip('0123456789.'); r = float(name[len(k):] or 0); H = HALF; f = lambda C: (C - po.c) @ po.R; seg = lambda y, d: np.linalg.norm(np.stack([np.maximum(abs(y[:, i]) - H[i], 0) if i in d else abs(abs(y[:, i]) - H[i]) for i in range(3)], 1), axis=1)
    out = lambda y: np.linalg.norm(np.maximum(abs(y) - H, 0), axis=1); lowz = lambda y: y[:, 2] < 0
    P = dict(faces=lambda y: (out(y) <= r) & (np.min([seg(y, (d,)) for d in range(3)], 0) > r), none=lambda y: out(y) < -1, all=lambda y: np.ones(len(y), bool), box=lambda y: out(y) <= r, far=lambda y: out(y) > r, lowx=lambda y: lowz(y) & (seg(y, (1,)) <= r), lowy=lambda y: lowz(y) & (seg(y, (0,)) <= r), low=lambda y: lowz(y) & (np.minimum(seg(y, (0,)), seg(y, (1,))) <= r), up=lambda y: ~lowz(y) & (np.minimum(seg(y, (0,)), seg(y, (1,))) <= r),
             upx=lambda y: ~lowz(y) & (seg(y, (1,)) <= r), upy=lambda y: ~lowz(y) & (seg(y, (0,)) <= r), post=lambda y: seg(y, (2,)) <= r, corner=lambda y: lowz(y) & (seg(y, ()) <= r), film=lambda y: (y[:, 2] < -H[2] + .02) & (np.abs(y[:, :2]).max(1) < 1 - r), top=lambda y: (y[:, 2] > H[2]) & (np.abs(y[:, :2]).max(1) < 1 - r) & (out(y) < .5), edges=lambda y: np.min([seg(y, (d,)) for d in range(3)], 0) <= r)
    return lambda C: P[k](f(C))


if __name__ == '__main__':
    a = dict(gap='0.1', tilt='0,0,0', at='4,4', org='.37,.21,-.3', turn='0,0,0', n='6', beta='2', eps='.3', cap='1', capn='9', smooth='0', lv='1:all:59', ar=''); a.update(q.split('=', 1) for q in sys.argv[2:])
    if 'pose' in a:
        from poses import POSES
        P = POSES[a['pose']]; a.update({k: ','.join(map(repr, np.atleast_1d(P[k]).tolist())) for k in P if k + '!' not in a and not any(q.startswith(k + '=') for q in sys.argv[2:])})
    v = lambda k: tuple(float(x) for x in a[k].split(',')); po = Pose(float(a['gap']), v('tilt'), v('at'))
    o = np.array(v('org')); Q = turn(*v('turn'))
    if len(o) == 1: o = np.random.default_rng(int(o[0])).random(3)
    lats, kinds, h0 = [], [], float(a['lv'].split(':')[0]); q = h0; oo = {h0: o}
    while q > h0 / 64: oo[q / 2] = oo[q] + Q @ np.ones(3) * q / 8; q /= 2
    for l in a['lv'].split('/'): h, p, k = l.split(':'); h = float(h); lats.append(Lattice(h, oo[h], Q, place(po, p))); kinds.append(LIST[k])
    R = Room(po, lats, kinds, int(a['n']), float(a['beta']), float(a['eps']), float(a['cap']), a['smooth'] == '1', capn=float(a['capn'])); out = dict(args=a, cells=[int((R.of == i).sum()) for i in range(len(lats))], points=R.np, boxes=R.boxes, vol=R.vol, t=R.tass, res={})
    for g in a['ar'].split(';'):
        t = time.time(); E = R.solve([LIST[k] for k in g.split(',')] if g else None); out['res'][g or 'all'] = dict(R=E.tolist(), n=int(R.used), left=R.res, t=time.time() - t); out['peak'] = peak(); json.dump(out, open(sys.argv[1], 'w')); print(g, R.used, np.diag(E).round(4).tolist(), 'left %.0e' % R.res, '%.0f s' % (time.time() - t), '%.2f GB' % (peak() / 1e9), flush=True)
