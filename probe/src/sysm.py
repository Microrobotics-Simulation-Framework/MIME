"""A 2-D cut-cell system for the solvers: energy roots a leaf, volume rows as signed sums of the fluxes of the wet parts of the faces, two moment rows a leaf."""
import types
import numpy as np
import scipy.sparse as sp
import bz, boxq
import bench_cases as bc
from bz import ber


class BP(boxq.BP):
    """the box is off the lattice by the pose; a lattice line on a wall of the box is allowed"""


def plate(gl, gr, box, y=(3.4, 4.4), r=.25):
    """a plate across the whole box, open by gl at its left end and by gr at its right end"""
    x0, x1 = box.b[0] + gl, box.b[1] - gr
    return bc.Pieces(bc.fillet([(x0, y[0]), (x1, y[0]), (x1, y[1]), (x0, y[1])], [r] * 4), (0, 0), 0.0)


def pot(l, c=(3.9, 3.8), a=2.75, b=1.75, r=.2):
    """a closed pot with one mouth of width l through its upper wall"""
    P = [(-a, -a), (a, -a), (a, a), (l / 2, a), (l / 2, b), (b, b), (b, -b), (-b, -b), (-b, b), (-l / 2, b), (-l / 2, a), (-a, a)]
    return bc.Pieces(bc.fillet(P, [.15, .15, .15, r, r, r, r, r, r, r, r, .15]), c, 0.0)


def case(name):
    """two:L[:L2] a plate with two gaps, pot:L one mouth, open:SEED a disc and a bar at random places"""
    k, *z = name.split(':')
    box = bc.Box(.31, 7.83, .22, 7.71)
    if k == 'two':
        B = [plate(float(z[1]) if len(z) > 1 else float(z[0]), float(z[0]), box)]
    elif k == 'pot':
        B = [pot(float(z[0]))]
    elif k == 'open':
        r = np.random.default_rng(int(z[0]))
        B = [bc.Disc((2.4 + r.random() * .6, 2.4 + r.random() * .6), .9 + .3 * r.random()), bc.stadium(1.1, .35, (5.4, 5.3 + .4 * r.random()), r.random() * np.pi)]
    else:
        raise KeyError(name)
    return dict(box=box, bodies=B)


def shift(name, where, h):
    """offset and angle of the lattice. mid: the gap well inside a face; end: it starts just inside a face's end; vertex: a lattice vertex in it; n: random"""
    k, *z = name.split(':')
    if where[0] == 'n':
        r = np.random.default_rng(100 + int(where[1:]))
        return (*r.random(2), 0.0 if int(where[1:]) % 2 == 0 else float(r.random() * np.pi / 2))
    if ',' in where:                                                # vX,Y,S: a lattice vertex at (X, Y) moved S in x and y
        x, y, s, t = (float(q) for q in where[1:].split(','))
        return ((x + s) / h % 1.0, (y + t) / h % 1.0, 0.0)
    l = float(z[0])
    a, y = (7.83 - l, 4.4 - .5) if k == 'two' else (3.9 - l / 2, 3.8 + 2.25)
    x = {'mid': a + l / 2 - .43 * h, 'end': a - .1 * l, 'vertex': a + .4 * l}[where]
    return x / h % 1.0, (y + .013 * h) / h % 1.0, 0.0


class Sys2:
    dim, nr = 2, 3

    def __init__(s, name, where, h=1.0, region=None, L=0, tol=1e-6, ng=10):
        cs = case(name)
        split = region or (lambda p, X, hp: np.zeros(len(X), bool))
        p = s.p = BP(cs, h, shift(name, where, h), split, L, tol, ng)
        p.assemble('BKS')
        s.setup()

    def setup(s):
        p = s.p
        nn, nl = p.nn, p.nleaf
        s.n, s.nl = 2 * nn, nl
        s.leaves = [types.SimpleNamespace(k=int(k), I=(int(i), int(j))) for k, i, j in zip(p.lv, p.li, p.lj)]
        s.reg, s.rig = p.reg, types.SimpleNamespace(L=int(p.lv.max()))
        s.kmin = -int(np.ceil(np.log2(max(p.reg[0].shape)))) + 1
        key = [None] * nn
        for k, u in p.num.items():
            key[u] = k
        s.keys = key
        new = lambda u: 2 * (u % nn) + u // nn
        # wet parts: flux functionals, leaf from which it leaves and leaf it enters
        ids, val, ptr, ends = [], [], [0], []
        for c, o, d, sd, us, f in p.SF:
            sg = 1.0 if sd else -1.0
            k = f != 0
            ids.append(new(us[k])), val.append(sg * f[k]), ptr.append(ptr[-1] + int(k.sum())), ends.append((int(c), int(o)))
        s.F = sp.csr_matrix((np.concatenate(val), np.concatenate(ids), ptr), (len(ends), s.n))
        s.F.sum_duplicates()
        live = np.asarray(abs(s.F).max(1).todense()).ravel() > 0
        s.F, s.ends = s.F[live], np.array(ends)[live]
        s.F.sort_indices()
        m = s.m = len(s.ends)
        s.W = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[s.ends[:, 0], s.ends[:, 1]], np.r_[np.arange(m), np.arange(m)])), (nl, m))
        s.FT = s.F.T.tocsr()
        s.B0 = (s.W @ s.F).tocsr()                                  # volume rows
        s.cols, s.D, s.V = [], [], []
        s.diag = np.zeros(s.n)
        for dof, m_, D, V, _, _ in p.cells:
            c = new(dof)
            D = D[:, :2 * m_]
            D = np.linalg.qr(D, mode='r') if len(D) > D.shape[1] else D
            s.cols.append(c), s.D.append(D), s.V.append(V)
            s.diag[c] += (D * D).sum(0)
        cnt = np.zeros(s.n, int)
        for c in s.cols:
            cnt[c] += 1
        dead = s.diag <= 0
        s.dead = int(dead.sum())
        s.di = np.where(dead, 0, 1 / np.where(dead, 1, s.diag))
        s.own = (cnt == 1) & ~dead
        touched = np.asarray(abs(s.F).sum(0)).ravel() > 0
        assert not (touched & s.own).any()
        # moment rows, scaled to unit strength; block-scaled rows for the cycle
        I, J, X, s.B, s.m00 = [], [], [], [], np.zeros(nl)
        for i, (c, V) in enumerate(zip(s.cols, s.V)):
            V = V.copy()
            V[0] = s.B0[i, c].toarray().ravel()
            k = np.sqrt((V * V * s.di[c]).sum(1))
            V[1:] /= k[1:, None]
            I.append(np.repeat([2 * i, 2 * i + 1], len(c))), J.append(np.tile(c, 2)), X.append(V[1:].ravel())
            V[0] /= k[0]
            L = np.linalg.cholesky((V * s.di[c]) @ V.T)
            s.B.append(np.linalg.solve(L, V))
            s.m00[i] = 1 / k[0]
        s.Bm = sp.csr_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), (2 * nl, s.n))
        s.Bm.eliminate_zeros()
        s.BmT = s.Bm.T.tocsr()
        s.edges = sorted({(int(min(a, b)), int(max(a, b))) for a, b in s.ends})
        rows = np.concatenate([np.repeat(np.arange(len(D)) + o, D.shape[1]) for D, o in zip(s.D, np.cumsum([0] + [len(D) for D in s.D]))])
        s.A = sp.csr_matrix((np.concatenate([D.ravel() for D in s.D]), (rows, np.concatenate([np.tile(c, len(D)) for D, c in zip(s.D, s.cols)]))), (rows.max() + 1, s.n))
        s.A.eliminate_zeros()
        s.AT = s.A.T.tocsr()
        # own functions of a leaf in its box, in the lattice functions
        s.own_t()

    def own_t(s):
        p, h = s.p, s.p.h0
        s.ownT = []
        t = np.array([.11270166537925831, .5, .8872983346207417])
        for c, (o, S) in p.OS.items():
            box = p.ext[c]
            X = np.stack([a.ravel() for a in np.meshgrid(box[0] + t * (box[1] - box[0]), box[2] + t * (box[3] - box[2]), indexing='ij')], -1)
            x = (X - p.i0 * h) / p.hh[c] - (p.li[c], p.lj[c])
            Nl = ((ber(x[:, 0])[0][:, :, None] * ber(x[:, 1])[0][:, None, :]).reshape(-1, 9) @ p.EE[c])[:, o]
            s.ownT.append((int(p.lv[c]), p.ND[c][o], np.linalg.lstsq(p.ownbox(c, X, S, box)[0], Nl, rcond=None)[0]))

    def pj(s, p):
        return p


