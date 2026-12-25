"""sealed.py OUT ARM...: small scenes with rooms sealed by a body that runs through the vessel: two assemblies, three places for a net flow that no field can carry.
ARM = scene,lattice,levels[,plant]. Scenes: S0 one room; S1 one slab, two rooms; S2 two slabs, four rooms; S3 one slab with a wide hole; T1, T2 as S1, S2 with slabs thicker than a cell; S4 a closed box shell holding a ball, nothing through the vessel."""
import json, os, sys, time
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import judge, disc, scene, levels, two
from judge import Wet, tree
from flowf import Forest
LD = np.longdouble


def make(q, h, L):
    c = np.array([0.031, -0.047, 0.023])
    ang = 0.3
    R = scene.rot(np.random.default_rng(5), ang)
    slab = lambda d, y, t=0.35: scene.box(c + R @ (y * np.eye(3)[d]), np.where(np.arange(3) == d, t, 9.0), R)
    T1 = 0.9                                                         # thicker than a cell's diagonal: no cell holds fluid on both sides
    b = c + R @ np.array([1.25, 1.1, 0.2])
    if q == 'S0':
        W = [scene.box(c + R @ np.array([-0.6, 0, 0]), [0.35, 0.9, 1.1], R)]
    elif q == 'S1':
        W = [slab(0, -0.2)]
    elif q == 'S2':
        W = [slab(0, -0.2), slab(1, -0.3)]
    elif q == 'T1':
        W = [slab(0, -0.7, T1)]
    elif q == 'T2':
        W = [slab(0, -0.7, T1), slab(1, -0.7, T1)]
    elif q == 'S3':
        W = []
        for d in (1, 2):
            for s in (-1, 1):
                p, f = np.array([-0.2, 0, 0]), np.array([0.35, 9.0, 9.0])
                p[d], f[d] = s * (0.8 + 4.5), 4.5
                W.append(scene.box(c + R @ p, f, R))
    else:
        W = []
        for d in range(3):
            for s in (-1, 1):
                f = np.full(3, 1.65)
                f[d] = 0.4
                W.append(scene.box(c + R @ (s * 1.25 * np.eye(3)[d]), f, R))
        b = c + R @ np.array([0.1, 0.05, 0.02])
    B = [[scene.ball(b, 0.5)], W]
    return dict(name=q, kind=q, seed=0, i=0, cavity=dict(c=c.tolist(), r=3.0), mid=(b - 0.3).tolist(), h=h, L=L, m=2.0, alpha=0.0, mu=None,
                bodies=[dict(centre=(b if j == 0 else c).tolist(), length=2.0, parts=p) for j, p in enumerate(B)], note={})


def drag(D, u, F, D0):
    V = two.mul(D, u)
    q = F.astype(LD).T @ u
    E = (D0 - q - q.T + V.T @ V).astype(float)
    return (E + E.T) / 2


def run(arm):
    a = arm.split(',')
    t0 = time.time()
    if ':' in arm:                                                  # a drawn scene, as judge.py makes it
        import run as drawn
        a = [arm]
        c = drawn.get(arm)
        if c['note'].get('angle', 1) == 0.0:
            scene.FORCE = True
            c = drawn.get(arm)
        rig = scene.Scene(c)
    else:
        rig = scene.Scene(make(a[0], float(a[1]), int(a[2])))
    dc = disc.Disc(rig)
    Y = Wet(rig, dc)
    dc.assemble()
    Y.assemble()
    nl = len(dc.leaves)
    vol = np.array([l.vol for l in dc.leaves])
    # what the two assemblies ask of a leaf: outflow, with one sign
    gc = dc.Graw[::4] / dc.m00[:, None]
    gf = Y.net
    fo = Forest(nl, Y.pi, Y.sg, np.asarray(Y.F.multiply(Y.F).multiply(1 / Y.kd).sum(1)).ravel())
    ns, rooms = fo.ns, fo.set
    S = sp.csr_matrix((np.ones(nl), (rooms, np.arange(nl))), (ns, nl)).toarray()
    size = np.abs(gf).sum(0)
    o = dict(arm=arm, leaves=nl, n=[dc.n, Y.n], rooms=ns, closure=float(dc.closure), same_data=float(np.abs(gc - gf).max() / np.abs(gf).max()))
    o['room_volume'] = (S @ vol).tolist()
    o['net_cell'], o['net_face'] = (S @ gc).tolist(), (S @ gf).tolist()
    if len(a) > 3:                                                  # planted: one leaf's flux datum of the first assembly off by 1 per cent, given back in the next leaf of its room
        r = np.random.default_rng(int(a[3]))
        i = int(r.integers(nl))
        j = [k for e in dc.edges if i in e for k in e if k != i][0]
        t = 0.01 * np.abs(gf[i]).max(0) * np.ones(12)
        gc = gc.copy()
        gc[i] += t
        gc[j] -= t
        for k, s in ((i, t), (j, -t)):
            dc.Graw[4 * k:4 * k + 4] += np.outer(dc.Mb[k][:, 0], s)
    N = S @ gf
    root = np.zeros((nl, ns))
    for i in np.flatnonzero(fo.par < 0):
        root[i, rooms[i]] = 1
    even = (S * vol / (S @ vol)[:, None]).T
    # the first assembly's own rule: one constant a room taken out of the scaled rows
    one = 1 / dc.m00
    O = (S * one / np.linalg.norm(S * one, axis=1)[:, None]).T
    dl = O @ (O.T @ dc.Graw[::4])                                    # taken from the scaled mean rows
    own_mean = np.zeros((nl, 12))
    own_mom = np.zeros((nl, 3, 12))
    for i in range(nl):
        x = np.linalg.solve(dc.Mb[i], np.eye(4)[:, 0])[:, None] * dl[i]
        own_mean[i], own_mom[i] = x[0], x[1:]
    # systems
    levels.KCUT = 1e-14
    l = levels.leaf_level(dc)
    B = l.G.tocsr()
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)])
    j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n))
    D.eliminate_zeros()
    Bm = B[::4]
    e = np.array(dc.edges)
    M = tree(e, np.minimum(vol[e[:, 0]], vol[e[:, 1]]), nl)
    R0 = (M @ sp.diags(1 / dc.m00)).tocoo()
    rest = np.setdiff1d(np.arange(4 * nl), np.arange(0, 4 * nl, 4))
    Rc = sp.csr_matrix((np.concatenate([R0.data, np.ones(len(rest))]), (np.concatenate([R0.row, M.shape[0] + np.arange(len(rest))]), np.concatenate([4 * R0.col, rest]))), (M.shape[0] + len(rest), 4 * nl))
    A = Y.sparse_root()
    C0 = sp.vstack([Y.F, Y.Bm]).tocsr()
    inc = Y.Inc.tocsc()
    inc.sort_indices()
    ee, g = inc.indices.reshape(-1, 2), inc.data.reshape(-1, 2)
    ee = np.where(g[:, :1] > 0, ee, ee[:, ::-1])
    M2 = tree(ee, np.asarray(Y.area), nl)
    Rf = sp.block_diag([M2 @ Y.Inc, sp.identity(3 * nl)]).tocsr()
    lc = np.repeat(np.arange(nl), np.diff(l.off))
    lf = np.repeat(np.arange(nl), [len(d) for d in Y.D])
    Gs, gs, names = [], [], ['own', 'root', 'vol']
    for nm in names:
        dm, mo = dict(own=(own_mean, own_mom), root=(root @ N, None), vol=(even @ N, None))[nm]
        G = dc.Graw.copy()
        gm = Y.gm.copy()
        for k in range(nl):
            x = np.zeros((4, 12))
            x[0] = dm[k]
            if mo is not None:
                x[1:] = mo[k]
                lv = dc.leaves[k]
                gm[3 * k:3 * k + 3] -= Y.R3[k] @ (mo[k] * lv.h / lv.l[:, None])
            G[4 * k:4 * k + 4] -= dc.Mb[k] @ x
        y, left = fo.route(gf - dm)
        o['left_' + nm] = float(np.abs(left[fo.par < 0]).max() / np.abs(N).max().clip(1e-300)) if ns > 0 else 0
        Gs.append(G)
        gs.append(np.vstack([y, gm]))
    t1 = time.time()
    rep = lambda F: np.hstack([F] * 3)
    uc, pc, hc = two.settled(D, B, Rc, rep(dc.F), np.hstack(Gs), lc)
    uf, pf, hf = two.settled(A, C0, Rf, rep(Y.load), np.hstack(gs), lf)
    o['solve'] = dict(cell=[max(hc['last']), max(hc['force']), max(hc['rows'])], face=[max(hf['last']), max(hf['force']), max(hf['rows'])], seconds=time.time() - t1, before=t1 - t0)
    E = {}
    for q, nm in enumerate(names):
        E['cell', nm] = drag(D, uc[:, 12 * q:12 * q + 12], dc.F, dc.D0)
        E['face', nm] = drag(A, uf[:, 12 * q:12 * q + 12], Y.load, Y.D0)
    o['drag'] = {'%s_%s' % k: v.tolist() for k, v in E.items()}
    # motions of the second body without a net flow into any room
    w = 1 / size[6:]
    big = np.linalg.svd(N[:, 6:] * w)
    sv = big[1]
    rk = int((sv > 1e-6 * max(1e-3, 1)).sum())
    Z = np.zeros((12, 6 + 6 - rk))
    Z[:6, :6] = np.eye(6)
    Z[6:, 6:] = w[:, None] * big[2][rk:].T * size[6:].max()
    o['rank'], o['sv'], o['Z'] = rk, sv.tolist(), Z.tolist()
    nrm = lambda X, r: float((np.abs(X) / np.sqrt(np.outer(np.abs(np.diag(r)), np.abs(np.diag(r))))).max())
    ref = E['face', 'vol']
    print(arm, 'leaves', nl, 'rooms', ns, 'closure %.0e' % dc.closure, 'data apart %.0e' % o['same_data'], 'net rank', rk, 'sv', ' '.join('%.0e' % x for x in sv), 'residuals', ' '.join('%.0e' % x for x in o['solve']['cell'] + o['solve']['face']), '%.0f + %.0f s' % (t1 - t0, time.time() - t1))
    o['same'], o['free'], o['places'] = {}, {}, {}
    for nm in names:
        d = E['cell', nm] - E['face', nm]
        o['same'][nm] = nrm(d, E['face', nm])
        o['free'][nm] = nrm(Z.T @ d @ Z, Z.T @ E['face', nm] @ Z)
        o['places'][nm] = [nrm(E['face', nm] - ref, ref), nrm(Z.T @ (E['face', nm] - ref) @ Z, Z.T @ ref @ Z)]
    o['as_built'] = [nrm(E['cell', 'own'] - E['face', 'root'], E['face', 'root']), nrm(Z.T @ (E['cell', 'own'] - E['face', 'root']) @ Z, Z.T @ ref @ Z)]
    f = lambda q: {k: '%.1e' % v if np.isscalar(v) else ' '.join('%.1e' % x for x in v) for k, v in o[q].items()}
    print('   forms apart, same place: all', f('same'), 'no net flow', f('free'))
    print('   face form, place against vol (all, no net flow)', f('places'), ' as built', '%.1e %.1e' % tuple(o['as_built']))
    print('   diag body 2:', {nm: ' '.join('%.4g' % x for x in np.diag(E['face', nm])[6:]) for nm in names})
    print('   diag body 1 and motions free of net flow:', {nm: ' '.join('%.6g' % x for x in np.diag(Z.T @ E['face', nm] @ Z)) for nm in names}, flush=True)
    return o


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for a in sys.argv[2:]:
        o = run(a)
        json.dump(o, open('%s/%s.json' % (sys.argv[1], a.replace(',', '_').replace(':', '_').replace(';', '__')), 'w'))
