"""codes3.py OUT ARM...: the refusal inside the two assemblies, the unchanged ones beside, and the rule on stored data.
ARM = accept,SCENE   unchanged and changed assembly on a scene of sets.py: who refuses; the stored-data rule's verdict
      solve,SCENE    motions 'free': both assemblies solved in the motions that ask no net flow: do they agree; a free body pushed where it cannot go"""
import json, os, sys, time, traceback, types, warnings
import numpy as np
import scipy.sparse as sp
import scene, sets, judge, disc, gwdisc, disc0, gwdisc0, guard, levels, two
from flowf import Forest
from judge import tree
warnings.simplefilter('ignore')
disc0.Leaf = judge.Leaf


def pair(c, old, motions=None):
    """rig, first and second assembly; old: the unchanged files"""
    D, W = (disc0.Disc, gwdisc0.WDisc) if old else (disc.Disc, gwdisc.WDisc)
    rig = scene.Scene(c)
    if motions is not None:
        rig.motions = motions
    dc = D(rig)

    class Wet(W):
        def __init__(s, rig, d):
            s.old = d
            super().__init__(rig, 'wet')
        find_leaves = judge.Wet.find_leaves
    return rig, dc, Wet(rig, dc)


def one(o, dc, Y):
    for nm, z in (('cell', dc), ('face', Y)):
        try:
            z.assemble()
            o[nm] = 'accepts'
        except guard.ImpossibleMotion as x:
            o[nm] = 'refuses'
            o['text'] = str(x)


def stored(Y, M):
    """net of each room of the leaf graph over the sum of its terms' sizes, the bound, the verdict, leaves"""
    q, N, E = guard.stored(Y, Y.edges, M)
    S = E / np.maximum(np.bincount(q, Y.net_terms), 1)[:, None] / np.finfo(float).eps
    return [(float((abs(n) / np.maximum(s, 1e-300)).max()), float((e / np.maximum(s, 1e-300)).max()), bool((abs(n) > e).any()), int((q == k).sum())) for k, (n, e, s) in enumerate(zip(N, E, S))]


def accept(q):
    c = sets.get(q)
    M = np.array(c['move'], float)
    M = M[:, None] if M.ndim == 1 else M
    o = dict(scene=q, room=c['note'].get('room'))
    o['old'], o['new'] = {}, {}
    rig, dc, Y = pair(c, True)
    one(o['old'], dc, Y)
    rig, dc, Y = pair(c, False, M)
    one(o['new'], dc, Y)
    # the stored data, taken with the check off
    keep, guard.ask = guard.ask, lambda rig: None
    try:
        rig, dc, Y = pair(c, False, None)
        Y.assemble()
        o['stored'] = stored(Y, M)
    finally:
        guard.ask = keep
    o['rooms'], o['leaf_rooms'] = getattr(rig, 'rooms', None) and rig.rooms.nr, len(o['stored'])
    o['marks'] = [getattr(dc, 'net_mark', None), getattr(Y, 'net_mark', None)]
    print(q, 'room', o['room'], 'old', o['old'], 'new', {k: v for k, v in o['new'].items() if k != 'text'}, 'rooms of the leaves', len(o['stored']), 'stored rule', any(x[2] for x in o['stored']), ['%.0e/%.0e' % x[:2] for x in o['stored']][:4], flush=True)
    return o


def solve(q):
    import sealed0
    a = q.split('~')
    c = sealed0.make(a[0], float(a[1]), int(a[2]))
    rig, dc, Y = pair(c, False, 'free')
    dc.assemble()
    Zc = rig.kept
    Y.assemble()
    Z = rig.kept
    assert Z.shape == Zc.shape
    # one basis for both
    T = np.linalg.lstsq(Zc, Z, rcond=None)[0]
    dc.F, dc.G, dc.D0 = dc.F @ T, dc.G @ T, T.T @ dc.D0 @ T
    nl = len(dc.leaves)
    vol = np.array([l.vol for l in dc.leaves])
    levels.KCUT = 1e-14
    l = levels.leaf_level(dc)
    B = l.G.tocsr()
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(v)) for k, v in enumerate(l.cols)])
    j = np.concatenate([np.tile(v, len(D)) for D, v in zip(l.D, l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n))
    D.eliminate_zeros()
    e = np.array(dc.edges)
    M = tree(e, np.minimum(vol[e[:, 0]], vol[e[:, 1]]), nl)
    R0 = (M @ sp.diags(1 / dc.m00)).tocoo()
    rest = np.setdiff1d(np.arange(4 * nl), np.arange(0, 4 * nl, 4))
    Rc = sp.csr_matrix((np.concatenate([R0.data, np.ones(len(rest))]), (np.concatenate([R0.row, M.shape[0] + np.arange(len(rest))]), np.concatenate([4 * R0.col, rest]))), (M.shape[0] + len(rest), 4 * nl))
    A = Y.sparse_root()
    fo = Forest(nl, Y.pi, Y.sg, np.asarray(Y.F.multiply(Y.F).multiply(1 / Y.kd).sum(1)).ravel())
    y, left = fo.route(Y.net)
    inc = Y.Inc.tocsc()
    inc.sort_indices()
    ee, g = inc.indices.reshape(-1, 2), inc.data.reshape(-1, 2)
    ee = np.where(g[:, :1] > 0, ee, ee[:, ::-1])
    Rf = sp.block_diag([tree(ee, np.asarray(Y.area), nl) @ Y.Inc, sp.identity(3 * nl)]).tocsr()
    lc = np.repeat(np.arange(nl), np.diff(l.off))
    lf = np.repeat(np.arange(nl), [len(d) for d in Y.D])
    uc, _, hc = two.settled(D, B, Rc, dc.F, dc.G, lc)
    uf, _, hf = two.settled(A, sp.vstack([Y.F, Y.Bm]).tocsr(), Rf, Y.load, np.vstack([y, Y.gm]), lf)

    def drag(D, u, F, D0):
        V = two.mul(D, u)
        h = F.astype(np.longdouble).T @ u
        E = (D0 - h - h.T + V.T @ V).astype(float)
        return .5 * (E + E.T)
    Ec, Ef = drag(D, uc, dc.F, dc.D0), drag(A, uf, Y.load, Y.D0)
    s = np.sqrt(np.diag(Ef))
    o = dict(scene=q, rooms=rig.rooms.nr, leaf_rooms=int(fo.ns), Z=Z.tolist(), cell=Ec.tolist(), face=Ef.tolist(), apart=float((abs(Ec - Ef) / np.outer(s, s)).max()), net_left=float(abs(left[fo.par < 0]).max()), last=[max(hc['last']), max(hf['last'])])
    # body 2 free, pushed along each axis and turned: what net flow is left, does the ball stay
    U = [Z @ np.linalg.solve(E, Z.T @ np.eye(len(Z))[:, 6:]) for E in (Ec, Ef)]
    N = rig.rooms.net.reshape(rig.rooms.nr, -1)
    o['free_net'] = [float(abs(N @ u).max() / (abs(N) @ abs(u)).max()) for u in U]
    o['ball'] = [np.diag(np.linalg.pinv((Z @ np.linalg.solve(E, Z.T))[:6, :6])).tolist() for E in (Ec, Ef)]
    Pb = Z.T[:, :6]                                                  # drag of the ball alone: its own unit motions lie in Z
    a = np.linalg.lstsq(Z, np.eye(len(Z))[:, :6], rcond=None)[0]
    o['ball_drag'] = [np.diag(a.T @ E @ a).tolist() for E in (Ec, Ef)]
    print(q, 'rooms', o['rooms'], o['leaf_rooms'], 'motions kept', Z.shape[1], 'of', len(Z), 'forms apart %.1e' % o['apart'], 'net left %.1e' % o['net_left'], 'solves', o['last'], 'free body, net flow left', o['free_net'], 'ball', np.round(o['ball_drag'], 4).tolist(), flush=True)
    return o


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for a in sys.argv[2:]:
        k, q = a.split(',')
        t = time.time()
        try:
            o = dict(accept=accept, solve=solve)[k](q)
        except Exception as x:
            traceback.print_exc()
            o = dict(scene=q, fail='%s: %s' % (type(x).__name__, x))
        o['seconds'] = time.time() - t
        json.dump(o, open('%s/%s_%s.json' % (sys.argv[1], k, q.replace(':', '_').replace('~', '_')), 'w'), default=str)
        print('  %.0f s' % o['seconds'], flush=True)
