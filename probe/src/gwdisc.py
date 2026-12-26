"""The leaf system written in functions on wet boxes (space.py): roots, one flux row a wet part of a face, three moment rows a leaf kept apart from the leaf's sum.
Weight, lift, rules and leaves are those of disc.py: here for any number of bodies, a viscosity a point and the mass of one step (the frozen file knows one body only). mode 'wet': every function group on the wet box of the leaves where it lives; 'lat': lattice functions but for a cell's own."""
import itertools
import math
import numpy as np
import scipy.sparse as sp
import space
from disc import Disc, bern

I3 = np.eye(3)


OLD = False                                                         # True: the dry parts of faces for every body, as before


class Lat:
    """the lattice as space.py reads it"""

    def __init__(s, r):
        s.L, s.h0, s.org, s.o, s.n = r.L, r.h, r.org, r.o, r.n


class Cells:
    def __init__(s, K, cells, of_leaf):
        s.K, s.nc, s.k, s.I, s.of_leaf = K, len(cells), np.array([c[0] for c in cells]), np.array([c[1] for c in cells], np.int64), np.asarray(of_leaf)


class WDisc(Disc):
    def __init__(s, rig, mode='wet'):
        s.mode = mode
        super().__init__(rig)
        s.lat = Lat(rig)
        s.lo, s.hi = np.array([l.a for l in s.leaves]), np.array([l.a + l.l for l in s.leaves])
        s.boxes = s.cf = None

    def space(s, K, cells, of_leaf):
        return space.Space(s.lat, Cells(K, cells, of_leaf), s.lo, s.hi, s.mode)

    def meets(s, i):
        """bodies whose wall the leaf holds, and whether the vessel's wall cuts it: from the cuts, as disc.py"""
        r, lf = s.rig, s.leaves[i]
        met = {int(r.owner[t]) for t in lf.touch if t < len(r.parts)}
        for d in range(3):
            for t in (0, 1):
                nb = list(lf.I)
                nb[d] += 2 * t - 1
                y = lf.x0.copy()
                y[d] += t * lf.h
                half = r.in_region(lf.k, tuple(nb)) and r.refined(lf.k, tuple(nb))
                for a_, b_ in (itertools.product((0, 1), (0, 1)) if half else ((0, 0),)):
                    z = y.copy()
                    z[(d + 1) % 3] += a_ * lf.h / 2
                    z[(d + 2) % 3] += b_ * lf.h / 2
                    met |= {j for j, q in enumerate(r.face_quad(z, lf.h / 2 if half else lf.h, d)[1:]) if len(q[1])}
        c = np.array(list(itertools.product((0, 1), repeat=3)))
        return met, r.cavity.dist(lf.x0 + lf.h * c)[0].max() > 0

    def assemble(s):
        r, lv, nl = s.rig, s.leaves, len(s.leaves)
        s.nl = nl
        import guard
        asked = guard.ask(r)                                        # refuses a motion that asks a sealed room for a net flow
        r.out = set() if OLD else {j for j, b in enumerate(r.bodies) if b.farthest(r.cavity.c)[0] > r.cavity.r[0]}
        s.sp = Sp = s.space(r.L, [(l.k, l.I) for l in lv], np.arange(nl))
        s.cell = np.arange(nl)
        n = s.n = 3 * Sp.n
        nb_, nt = r.nb, r.nt
        Jb = [slice(6 * j, 6 * j + 6) for j in range(nb_)]
        s2, gV = math.sqrt(2), [r.gradV(j) for j in range(nb_)]
        s.cols, s.D, Rl, s.no, Xs = [], [], [], [], []
        mt, D0 = np.zeros((nl, 3)), np.zeros((nt, nt))
        s.net_size, s.net_terms = np.zeros((nl, nt)), np.zeros(nl)     # sizes and number of the terms of a leaf's outflow (for the rule on stored data)
        gg, both, shift = np.zeros((nl, 4, nt)), np.zeros((nl, nb_), bool), np.zeros((nl, nb_), bool)
        Br = [None] * nl
        for i, lf in enumerate(lv):
            q, X = Sp.local(i)
            own = sum(Sp.g[j].n for j in Sp.incell[i] if len(Sp.g[j].supp) == 1)
            assert all(len(Sp.g[j].supp) == 1 for j in Sp.incell[i][-1:]) and own > 0
            s.no.append(3 * own)
            P, W = lf.q
            w, gw, qs, gq, cq = r.fields(P)
            t = (P - lf.a) / lf.l
            mt[i] = W @ t / W.sum()
            f1 = [bern(t[:, d], 2) for d in range(3)]
            f = space.tens([a for a, _ in f1])
            g = [space.tens([f1[e][1] / lf.l[e] if e == d else f1[e][0] for e in range(3)]) for d in range(3)]
            sq = np.sqrt(W * r.mu(P))[:, None]
            GR = [sq * (w[:, None] * g[d] + gw[:, d:d + 1] * f) for d in range(3)]
            Vp = [r.V(P, j) for j in range(nb_)]
            LG = [[np.concatenate([sq * (gq[:, d:d + 1, j] * Vp[j][:, c] + qs[:, j:j + 1] * gV[j][d, c]) for j in range(nb_)], 1) for c in range(3)] for d in range(3)]
            M = np.concatenate(GR + [LG[d][c] for d in range(3) for c in range(3)], 1)
            if len(M) > M.shape[1]:
                M = np.linalg.qr(M, mode='r')
            n0 = len(M)
            S = np.zeros((6 * n0, 81 + nt))
            GR = [M[:, d * 27:(d + 1) * 27] for d in range(3)]
            LG = [[M[:, 81 + nt * (3 * d + c):81 + nt * (3 * d + c) + nt] for c in range(3)] for d in range(3)]
            for a in range(3):
                S[a * n0:(a + 1) * n0, a:81:3] = s2 * GR[a]
                S[a * n0:(a + 1) * n0, 81:] = s2 * LG[a][a]
                j = (a + 1) % 3
                b = slice((3 + a) * n0, (4 + a) * n0)
                S[b, j:81:3], S[b, a:81:3] = GR[a], GR[j]
                S[b, 81:] = LG[a][j] + LG[j][a]
            if r.beta:
                sm = np.sqrt(r.beta * r.rho(P) * W)[:, None]
                Mv = np.concatenate([sm * w[:, None] * f] + [np.concatenate([sm * qs[:, j:j + 1] * Vp[j][:, c] for j in range(nb_)], 1) for c in range(3)], 1)
                Mv = np.linalg.qr(Mv, mode='r') if len(Mv) > Mv.shape[1] else Mv
                nm = len(Mv)
                Sm = np.zeros((3 * nm, 81 + nt))
                for c in range(3):
                    Sm[c * nm:(c + 1) * nm, c:81:3] = Mv[:, :27]
                    Sm[c * nm:(c + 1) * nm, 81:] = Mv[:, 27 + nt * c:27 + nt * c + nt]
                S = np.concatenate([S, Sm])
            R = np.linalg.qr(S, mode='r')
            D0 += R[:, 81:].T @ R[:, 81:]
            X3 = np.kron(X, I3)
            s.cols.append((3 * q[:, None] + np.arange(3)).ravel())
            s.D.append(R[:81, :81] @ X3)
            Rl.append(R[:81, 81:])
            Xs.append(X)
            B = np.zeros((3, len(q) * 3))
            vf = (w * W) @ f @ X
            for d in range(3):
                B[d, d::3] -= vf / lf.l[d]
            Br[i] = B
            met, wall = s.meets(i)
            for j in range(nb_):
                shift[i, j], both[i, j] = j in met, j in met and (wall or len(met) > 1)
                if both[i, j]:
                    gg[i, 1:, Jb[j]] = (t - mt[i]).T @ (np.einsum('nct,nc->nt', Vp[j], gq[:, :, j]) * W[:, None])
                else:
                    for d in range(3):
                        gg[i, d + 1, Jb[j]] = -(Vp[j][:, d] * ((-cq[:, j] if shift[i, j] else qs[:, j]) * W)[:, None]).sum(0) / lf.l[d]
            lf.q = None
        # faces, each from its finer (or first) leaf
        def data(P, W, Pb, d, sides):
            """the lift's flux and moments through one square, for the leaves beside it"""
            if len(W):
                _, _, qf, _, cf = r.fields(P)
                Vn = [r.V(P, j)[:, d] for j in range(nb_)]
            for u, e in sides:
                if len(W):
                    Q = np.concatenate([np.ones((len(P), 1)), (P - lv[u].a) / lv[u].l - mt[u]], 1)
                    s.net_terms[u] += len(W)
                    for j in range(nb_):
                        s.net_size[u, Jb[j]] += (W * (qf[:, j] if both[u, j] or not shift[u, j] else cf[:, j])) @ abs(Vn[j])
                        if both[u, j]:
                            gg[u, 0, Jb[j]] += e * (W * qf[:, j]) @ Vn[j]
                        else:
                            gg[u][:, Jb[j]] += e * (Q * (W * (-cf[:, j] if shift[u, j] else qf[:, j]))[:, None]).T @ Vn[j]
                for j in range(nb_):
                    if both[u, j] and j not in r.out and len(Pb[j][1]):
                        gg[u, 0, Jb[j]] += e * Pb[j][1] @ r.V(Pb[j][0], j)[:, d]
                        s.net_size[u, Jb[j]] += Pb[j][1] @ abs(r.V(Pb[j][0], j)[:, d])
                        s.net_terms[u] += len(Pb[j][1])
        pi, sg, fr, fc, fv, s.area, s.lost = [], [], [], [], [], [], 0
        for i, lf in enumerate(lv):
            for d in range(3):
                for t in (0, 1):
                    nb = list(lf.I)
                    nb[d] += 2 * t - 1
                    nb = tuple(nb)
                    j, mine = None, True
                    if r.in_region(lf.k, nb):
                        if r.refined(lf.k, nb):
                            mine = False
                            for a_ in (0, 1):                       # squares of a finer level behind which no leaf lies
                                for b_ in (0, 1):
                                    z = [0, 0, 0]
                                    z[d] = 2 * nb[d] + 1 - t
                                    z[(d + 1) % 3], z[(d + 2) % 3] = 2 * nb[(d + 1) % 3] + a_, 2 * nb[(d + 2) % 3] + b_
                                    if (lf.k + 1, tuple(z)) in s.leafid:
                                        continue
                                    y = lf.x0.copy()
                                    y[d] += t * lf.h
                                    y[(d + 1) % 3] += a_ * lf.h / 2
                                    y[(d + 2) % 3] += b_ * lf.h / 2
                                    (P, W), *Pb = r.face_quad(y, lf.h / 2, d)
                                    data(P, W, Pb, d, [(i, 2 * t - 1)])
                        else:
                            j = s.leafid.get((lf.k, nb))
                    else:
                        k, z = lf.k, nb
                        while k > 0 and j is None:
                            k, z = k - 1, tuple(x >> 1 for x in z)
                            j = s.leafid.get((k, z))
                    if not mine or (t == 0 and j is not None and lv[j].k == lf.k):
                        continue
                    y = lf.x0.copy()
                    y[d] += t * lf.h
                    (P, W), *Pb = r.face_quad(y, lf.h, d)
                    sn = 2 * t - 1
                    data(P, W, Pb, d, [(u, e) for u, e in ((i, sn), (j, -sn)) if u is not None])
                    if not len(W) or not W.sum() > 0:
                        continue
                    if j is None:
                        s.lost += 1
                        continue
                    js = Sp.incell[i]
                    ok = np.concatenate([np.full(Sp.g[x].n, j in Sp.g[x].supp) for x in js])
                    w = W * r.fields(P)[0]
                    tt = (P - lf.a) / lf.l
                    T = space.tens([bern(tt[:, c], 2)[0] for c in range(3)]) @ Xs[i][:, ok]
                    cg = s.cols[i][d::3][ok]
                    v = w @ T
                    if not (v != 0).any():
                        s.lost += 1
                        continue
                    fr.append(np.full(len(cg), len(pi))), fc.append(cg), fv.append(v)
                    pi.append((i, j)), sg.append(sn), s.area.append(W.sum())
                    for u, e in ((i, sn), (j, -sn)):
                        Q = (P - lv[u].a) / lv[u].l - mt[u]
                        at = {c: x for x, c in enumerate(s.cols[u].tolist())}
                        Br[u][:, [at[c] for c in cg.tolist()]] += e * (Q * w[:, None]).T @ T
        s.pi, s.sg, np_ = np.array(pi), np.array(sg), len(pi)
        cat = np.concatenate
        s.F = sp.csr_matrix((cat(fv), (cat(fr), cat(fc))), (np_, n))
        t = np.arange(np_)
        s.Inc = sp.csr_matrix((cat([s.sg, -s.sg]).astype(float), (cat([s.pi[:, 0], s.pi[:, 1]]), cat([t, t]))), (nl, np_))
        s.edges = sorted({(min(a, b), max(a, b)) for a, b in pi})
        s.D0 = 0.5 * (D0 + D0.T)
        s.kd = np.zeros(n)
        s.load = np.zeros((n, nt))
        for c, D, L in zip(s.cols, s.D, Rl):
            s.kd[c] += (D**2).sum(0)
            s.load[c] -= D.T @ L
        assert (s.kd > 0).all(), 'a function without energy'
        s.diag = s.kd
        for i, lf in enumerate(lv):                                 # a body that leaves the vessel: its wet wall itself
            for j in r.out:
                if both[i, j]:
                    gg[i, 0, Jb[j]] += lf.flux[j]
        s.net, gm = -gg[:, 0], -gg[:, 1:]
        s.net = s.net + guard.even(s, s.edges, s.net)
        # scales: the three moments by the leaf's own functions (loop); the four rows of a leaf together (levels), as disc.py
        B0 = (s.Inc @ s.F).tocsr()
        B0.sort_indices()
        s.B, s.m00, s.M4, s.R3, s.koo, Bm, Qv = [], np.zeros(nl), np.zeros((nl, 4, 4)), np.zeros((nl, 3, 3)), np.ones(nl), [], []
        for i, (c, D, no) in enumerate(zip(s.cols, s.D, s.no)):
            ns = len(c) - no
            Do, B4 = D[:, ns:], np.zeros((4, len(c)))
            at = {x: k for k, x in enumerate(c.tolist())}
            a, b = B0.indptr[i], B0.indptr[i + 1]
            B4[0, [at[x] for x in B0.indices[a:b].tolist()]] = B0.data[a:b]
            B4[1:] = Br[i]
            sc = np.linalg.norm(Do, axis=0)
            _, sv, Vt = np.linalg.svd(Do / sc, full_matrices=False)
            s.koo[i] = sv[-1] / sv[0]
            Wo = (Vt @ (B4[:, ns:] / sc).T) / sv[:, None]
            cs = np.linalg.norm(Wo[:, 1:], axis=0)
            q, R = np.linalg.qr(Wo[:, 1:] / cs)
            s.R3[i] = np.linalg.inv(R).T / cs
            Qv.append((Vt.T @ (q / sv[:, None])) / sc[:, None])
            Bm.append(s.R3[i] @ Br[i])
            Wt = np.concatenate([(B4[:, :ns] / np.sqrt(s.kd[c[:ns]])).T, Wo])
            cs = np.linalg.norm(Wt, axis=0)
            R = np.linalg.qr(Wt / cs, mode='r')
            R = R * np.sign(np.diag(R))[:, None]
            M = np.linalg.inv(R).T / cs
            s.m00[i], s.M4[i] = M[0, 0], M
            s.B.append(M @ B4)
        s.gm = np.concatenate([s.R3[i] @ gm[i] for i in range(nl)])
        s.G4 = np.concatenate([s.M4[i] @ np.concatenate([s.net[i:i + 1], gm[i]]) for i in range(nl)])
        rep = lambda k: np.concatenate([np.repeat(np.arange(k * i, k * i + k), len(c)) for i, c in enumerate(s.cols)])
        s.Bm = sp.csr_matrix((cat([b.ravel() for b in Bm]), (rep(3), cat([np.tile(c, 3) for c in s.cols]))), (3 * nl, n))
        s.Bm.eliminate_zeros()
        s.Bmt = s.Bm.T.tocsr()
        oc = [c[len(c) - k:] for c, k in zip(s.cols, s.no)]
        s.Q = sp.csr_matrix((cat([q.ravel() for q in Qv]), (cat([np.repeat(c, 3) for c in oc]), cat([np.tile(np.arange(3 * i, 3 * i + 3), len(c)) for i, c in enumerate(oc)]))), (n, 3 * nl))
        s.Qt = s.Q.T.tocsr()
        one = np.zeros(4 * nl)
        one[::4] = 1 / s.m00
        s.one = one / np.linalg.norm(one)
        s.G = np.zeros((4 * nl, 1))
        guard.take(s, asked, ('load', 'gm', 'G4'), s.edges)
        Sp.X = {}

    def sparse_root(s):
        off = np.cumsum([0] + [len(D) for D in s.D])
        r = np.concatenate([np.repeat(np.arange(len(D)) + o, D.shape[1]) for D, o in zip(s.D, off)])
        A = sp.csr_matrix((np.concatenate([D.ravel() for D in s.D]), (r, np.concatenate([np.tile(c, len(D)) for D, c in zip(s.D, s.cols)]))), (off[-1], s.n))
        A.eliminate_zeros()
        return A
