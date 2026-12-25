"""two.py: one plain description of the discrete problem, read from either code, unchanged copies:
   min |R x|^2 / 2 - F'x   over   B x = G,   R = the leaves' energy rows stacked, B = 4 rows a leaf (row 0 = flux).
code 'b' = disc.py (second code), code 'a' = light.py, lf.py, bx.py, mot.py (first code). Nothing here changes a number of theirs."""
import numpy as np, scipy.sparse as sp
import rigs
from geom import Rig, pose


def rig_of(c):
    """q3: held-out pose 3, gap 0.03; g3: gap 0.01; p7_0.03: old pose 7; d1:5:3, b:0:3, c:1:4: family, pose, levels; else a name of xcases.json"""
    if ':' in c:
        f, p, L = c.split(':')
        return rigs.make(f, int(p), int(L))
    if c[0] in 'qg' and c[1:].isdigit():
        off, d = rigs.held()
        return Rig(off[int(c[1:])], d[int(c[1:])], 3.97 if c[0] == 'q' else 3.99)
    return rigs.known(c)


class P:
    def finish(s):
        """leaf lists: the unknowns with energy or a row entry in the leaf"""
        s.cols, s.R, s.dead = [], [], 0
        D, B = s.D, s.B
        for c in range(s.N):
            A = D[s.at[c]:s.at[c + 1]]
            q = B[4 * c:4 * c + 4]
            e = np.unique(A.indices[A.data != 0])
            r = np.unique(q.indices[q.data != 0])
            s.dead += len(np.setdiff1d(r, e))                       # a row entry on an unknown without energy in the leaf
            u = np.union1d(e, r)
            s.cols.append(u)
            s.R.append(A[:, u].toarray())
        r = s.rig
        s.cut = s.share < 1 - 1e-9
        s.jump = np.zeros(s.N, int)                                  # fine side: number of directions in which the leaf lies on its region's surface
        s.coarse = np.zeros(s.N, bool)                               # coarse side: touches the next region (face, edge or corner)
        for c, (k, I) in enumerate(s.leaf):
            if k:
                s.jump[c] = sum((I[d] == r.o[k][d] and r.o[k][d] > 0) or (I[d] + 1 == r.o[k][d] + r.n[k] and r.o[k][d] + r.n[k] < r.n0 * 2**k) for d in range(3))
            if k < r.L:
                lo, hi = r.o[k + 1] // 2, (r.o[k + 1] + r.n[k + 1]) // 2
                s.coarse[c] = all(lo[d] - 1 <= I[d] <= hi[d] for d in range(3))
        return s


def code_b(name):
    from disc import Disc
    from geom import near_far
    s = P()
    s.rig = r = rig_of(name)
    s.dc = dc = Disc(r)
    dc.assemble()
    s.N, s.n = len(dc.leaves), dc.n
    s.at = np.cumsum([0] + [len(d) for d in dc.D])
    i = np.concatenate([np.repeat(np.arange(a, b), len(c)) for a, b, c in zip(s.at[:-1], s.at[1:], dc.cols)])
    j = np.concatenate([np.tile(c, len(d)) for d, c in zip(dc.D, dc.cols)])
    s.D = sp.csr_matrix((np.concatenate([d.ravel() for d in dc.D]), (i, j)), (s.at[-1], s.n))
    i = np.concatenate([np.repeat(np.arange(4 * c, 4 * c + 4), len(q)) for c, q in enumerate(dc.cols)])
    s.B = sp.csr_matrix((np.concatenate([b.ravel() for b in dc.B]), (i, np.concatenate([np.tile(c, 4) for c in dc.cols]))), (4 * s.N, s.n))
    s.F, s.G, s.Graw, s.D0, s.one = dc.F, dc.G, dc.Graw, dc.D0, dc.one
    s.leaf = [(l.k, tuple(l.I)) for l in dc.leaves]
    s.share = np.array([l.vol / l.h**3 for l in dc.leaves])
    s.links = np.array(dc.edges)
    s.both = np.array([near_far(l.x0, l.h, r.C0)[0] <= 3.0 and near_far(l.x0, l.h, r.C1)[1] > 7.0 for l in dc.leaves])
    return s.finish()


def code_a(name, mgon=False):
    import poses, light, lf, mg, sysb, mot
    from geom import near_far
    s = P()
    s.rig = r = rig_of(name)
    poses.poses = lambda n=16, seed=None: (np.tile(r.off, (16, 1)), np.tile(r.d, (16, 1)))
    s.Y = Y = sysb.Sys(0, r.L, r.m, r.h, r.ecc, w='box:parts:block', mgon=mgon)
    S, Lf = Y.S, Y.Lf
    s.S, s.Lf = S, Lf
    s.N, s.n = len(Lf.lv), Lf.n
    s.at = 81 * np.arange(s.N + 1)
    s.D = Lf.D.tocsr()[:Lf.nk]
    s.B = Lf.B.tocsr()
    s.F, s.G, s.D0, _ = mot.six(S, Lf)
    V = np.eye(6)
    V[3:] /= S.R[0]
    fe, ge, e0 = np.empty((s.N, 81, 6)), np.empty((s.N, 4, 6)), np.empty((s.N, 6, 6))
    mot.asm6(*Lf.arg, V, fe, ge, e0)
    s.Graw = np.einsum('cij,cjt->cit', Lf.Mm, ge).reshape(-1, 6)    # the row values before the code takes the net part out
    s.one = S.one
    s.leaf = [(int(k), tuple(int(v) for v in x)) for k, x in S.leaf]
    h = S.h0 / 2.0**np.array([k for k, _ in s.leaf])
    s.share = Lf.vol / h**3
    s.links = np.unique(np.sort(mg.wet(S), axis=1), axis=0)
    x0 = [S.org + h[i] * np.array(x) for i, (_, x) in enumerate(s.leaf)]
    s.both = np.array([near_far(x, t, r.C0)[0] <= 3.0 and near_far(x, t, r.C1)[1] > 7.0 for x, t in zip(x0, h)])
    return s.finish()


def raw_b(s):
    """energy matrix of every leaf straight from the volume points of the unchanged rule (no factor, no square root), in the leaf's list; and the least weight"""
    from disc import lattice_eval
    out, least = [], np.inf
    dc, r = s.dc, s.rig
    for c, lf in enumerate(dc.leaves):
        P_, W, _ = r.vol_quad(lf.x0, lf.h)
        least = min(least, W.min())
        cf = dc.cell(lf.k, lf.I)
        gsh, gow = dc.gather(lf.k, lf.I)
        keys = sorted({kk for g in gsh for kk, _ in g}, key=lambda z: z[1:])
        loc = {kk: i for i, kk in enumerate(keys)}
        H = np.zeros((len(gsh) + len(gow), len(keys) + len(gow)))
        for i, g in enumerate(gsh):
            for kk, w_ in g:
                H[i, loc[kk]] = w_
        H[len(gsh):, len(keys):] = np.eye(len(gow))
        w, gw, _, _ = r.fields(P_)
        v, g = lattice_eval(lf.x0, lf.h, P_, True)
        ov, og = cf.own_eval(P_, True)
        f = np.concatenate([v[:, cf.sh], ov], 1) @ H
        X = [w[:, None] * (np.concatenate([g[d][:, cf.sh], og[d]], 1) @ H) + gw[:, d:d + 1] * f for d in range(3)]
        at = {int(u): i for i, u in enumerate(dc.cols[c])}
        q = np.array([at[int(u)] for u in s.cols[c]])                # their local order -> the sorted list
        out.append(energy(X, W)[np.ix_(q, q)])
    return out, least


def energy(X, W):
    """sum of W * 2 e:e over the points, functions x components"""
    n = X[0].shape[1]
    M = [[(X[i] * W[:, None]).T @ X[j] for j in range(3)] for i in range(3)]
    K = np.zeros((3 * n, 3 * n))
    tr = M[0][0] + M[1][1] + M[2][2]
    for i in range(3):
        for j in range(3):
            K[i::3, j::3] = M[j][i] + (tr if i == j else 0)
    return K


def raw_a(s):
    """the same for the first code: its own points, functions and weight, summed here"""
    from raw3 import points
    X, hk, org, C, R, lk, gx, gw, hx, hw, qx, qw, ownp, e, a, l, z, deg, N, refd, rows, phi = s.Lf.arg
    Gm = s.Lf.Gact.tocsr()
    out, least = [], np.inf
    for c in range(s.N):
        A, W = points(X[c], hk[c], org, C, R, lk, gx, gw, hx, hw, ownp[c], e[c], a[c], l[c], z[c], deg[c], N[c], phi)
        least = min(least, W.min())
        g = Gm[81 * c:81 * c + 81][:, s.cols[c]].toarray()
        out.append(g.T @ energy([A[:, :, d] for d in range(3)], W) @ g)
    return out, least
