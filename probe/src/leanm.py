"""lean.py: WDisc and wslots.Slots with a small peak. Functions, rows, forest, patches, cut and transfers are those of wdisc.py, wslots.py and space.py; only what is held at the same time differs.
Leaves: a root is packed as soon as it is made. Merges: a coarse cell at a time, no tree blocks, no row blocks. Loop: no image of the whole system, a cell's image lives from the first to the last patch that touches it."""
import ctypes
import gc
import math
import os
ALPHA = 0.
import numpy as np
import scipy.sparse as sp
import space
from disc import bern
from facemap import nr
from geom import near_far, A as RA, Bb as RB
from levels import complement
from slots import Lazy, Trap, Visit, pack
from space import transfer
from store import Factor, Pool
from wdisc import WDisc, I3
from wslots import WLevel, Slots

TOL, ROWS = 1e-8, 1e-10


TRIM = os.environ.get('LEAN_TRIM', '1') == '1'                       # settings of the allocator only: no number of the solver depends on them
if TRIM:
    try:                                                            # blocks from 256 KiB on have pages of their own and go back when freed
        ctypes.CDLL(None).mallopt(-3, 1 << 18), ctypes.CDLL(None).mallopt(-1, 1 << 18)
    except AttributeError:
        pass


def tidy():
    """hands the allocator's free pages back to the system"""
    gc.collect()                                                    # empties the interpreter's lists of spare small objects too
    if TRIM:
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except AttributeError:
            pass


def again(R):
    T = Trap.__new__(Trap)
    T.m, T.n, T.a = R.m, R.n, R.a.view()
    return T


def plans(dc):
    """for each merge: the coarse cells, their children, and the coarse functions written in the fine ones (scalar). The coarser meshes' function groups are large and nothing after needs them: made here one mesh after the other, before any root"""
    out, K, cells = [], dc.rig.L, [(q.k, q.I) for q in dc.leaves]
    while K > dc.kmin:
        Kc, par = K - 1, {}
        for i, (k, I) in enumerate(cells):
            q = (k, I) if k <= Kc else (Kc, tuple(a >> (k - Kc) for a in I))
            par.setdefault(q, []).append(i)
        new = sorted(par)
        out.append([new, [par[q] for q in new], None])
        cells, K = new, Kc
    fm = dc.sp
    for o, K in zip(out, range(dc.rig.L - 1, dc.kmin - 1, -1)):
        up = np.empty(len(fm.M.k), np.int64)
        for e, c in enumerate(o[1]):
            up[c] = e
        cm = dc.space(K, o[0], up[fm.M.of_leaf])
        E = transfer(fm, cm, up)
        o[2] = sp.csr_matrix((dc.store(E.data), dc.store(E.indices), dc.store(E.indptr)), E.shape)
        fm = cm
        del cm, E
    return out


class LDisc(WDisc):
    def __init__(s, rig, mode='wet'):
        super().__init__(rig, mode)
        s.store = Pool()

    def assemble(s):
        """WDisc.assemble; a leaf's root is packed and stored as soon as it is made, no block is kept twice"""
        r, lv, nl = s.rig, s.leaves, len(s.leaves)
        s.nl = nl
        s.sp = Sp = s.space(r.L, [(l.k, l.I) for l in lv], np.arange(nl))
        s.plan = plans(s)
        s.cell = np.arange(nl)
        n = s.n = 3 * Sp.n
        s2, gV = math.sqrt(2), r.gradV()
        s.cols, s.roots, s.slots, s.no, Xs, own_, s.refactored = [], [], [], [], [], [], 0
        perm = []
        s.kd, s.load = np.zeros(n), np.zeros((n, 6))
        mt, D0 = np.zeros((nl, 3)), np.zeros((6, 6))
        gg, both = np.zeros((nl, 4, 6)), np.zeros(nl, bool)
        Br = [None] * nl
        shift = np.zeros(nl)
        for i, lf in enumerate(lv):
            q, X = Sp.local(i)
            Sp.X.clear()
            own = sum(Sp.g[j].n for j in Sp.incell[i] if len(Sp.g[j].supp) == 1)
            assert all(len(Sp.g[j].supp) == 1 for j in Sp.incell[i][-1:]) and own > 0
            s.no.append(3 * own)
            P, W = lf.q
            w, gw, qs, gq = r.fields(P)
            t = (P - lf.a) / lf.l
            mt[i] = W @ t / W.sum()
            f1 = [bern(t[:, d], 2) for d in range(3)]
            f = space.tens([a for a, _ in f1])
            g = [space.tens([f1[e][1] / lf.l[e] if e == d else f1[e][0] for e in range(3)]) for d in range(3)]
            sq = np.sqrt(W)[:, None]
            GR = [sq * (w[:, None] * g[d] + gw[:, d:d + 1] * f) for d in range(3)]
            Vp = r.V(P)
            LG = [[sq * (gq[:, d:d + 1] * Vp[:, c] + qs[:, None] * gV[d, c]) for c in range(3)] for d in range(3)]
            M = np.concatenate(GR + [LG[d][c] for d in range(3) for c in range(3)] + [sq * w[:, None] * f] + [sq * qs[:, None] * Vp[:, c] for c in range(3)] + ([sq * (qs[:, None] * Vp[:, c] - s.old[i][:, c]) for c in range(3)] if hasattr(s, 'old') else []), 1)
            if len(M) > M.shape[1]:
                M = np.linalg.qr(M, mode='r')
            n0 = len(M)
            S = np.zeros((9 * n0, 87)); Sv = np.zeros((3 * n0, 87))
            for a in range(3): Sv[a * n0:(a + 1) * n0, a:81:3] = M[:, 135:162]; Sv[a * n0:(a + 1) * n0, 81:] = M[:, 162 + 6 * a:168 + 6 * a]
            S[6 * n0:] = math.sqrt(ALPHA) * Sv
            if hasattr(s, 'old'):
                for a in range(3): S[(6 + a) * n0:(7 + a) * n0, 81:] = math.sqrt(ALPHA) * M[:, 180 + 6 * a:186 + 6 * a]
                Sd = S[6 * n0:] / math.sqrt(ALPHA)
            GR = [M[:, d * 27:(d + 1) * 27] for d in range(3)]
            LG = [[M[:, 81 + 6 * (3 * d + c):87 + 6 * (3 * d + c)] for c in range(3)] for d in range(3)]
            for a in range(3):
                S[a * n0:(a + 1) * n0, a:81:3] = s2 * GR[a]
                S[a * n0:(a + 1) * n0, 81:] = s2 * LG[a][a]
                j = (a + 1) % 3
                b = slice((3 + a) * n0, (4 + a) * n0)
                S[b, j:81:3], S[b, a:81:3] = GR[a], GR[j]
                S[b, 81:] = LG[a][j] + LG[j][a]
            R = np.linalg.qr(S, mode='r')
            D0 += R[:, 81:].T @ R[:, 81:]
            X3 = np.kron(X, I3)
            c = (3 * q[:, None] + np.arange(3)).ravel(); Sv = np.concatenate([Sv[:, :81] @ X3, Sv[:, 81:]], 1); s.mass = getattr(s, 'mass', []); s.mass.append((c, Sv.T @ Sv, X)); Sd = np.concatenate([Sd[:, :81] @ X3, Sd[:, 81:]], 1) if hasattr(s, 'old') else None; s.dif = getattr(s, 'dif', []); s.dif.append(None if Sd is None else Sd.T @ Sd)
            D = R[:81, :81] @ X3
            s.kd[c] += (D**2).sum(0)
            s.load[c] -= D.T @ R[:81, 81:]
            Do = D[:, len(c) - 3 * own:]
            sc = np.linalg.norm(Do, axis=0)
            own_.append((sc,) + np.linalg.svd(Do / sc, full_matrices=False)[1:])
            T, o, new = pack(D)
            T.a = s.store(T.a)
            s.refactored += new
            s.cols.append(c.astype(np.int32)), perm.append(o), s.roots.append(T), s.slots.append(s.store(c[o].astype(np.int32)))
            Xs.append(X)
            del D, Do, S, M, GR, LG, X3
            B = np.zeros((3, len(q) * 3))
            vf = (w * W) @ f @ X
            for d in range(3):
                B[d, d::3] -= vf / lf.l[d]
            Br[i] = B
            meets = near_far(lf.x0, lf.h, r.C0)[0] <= RA
            meets = True; both[i] = True                        # the plate's scene: the body's part of every cut face is given
            shift[i] = float(meets)
            if both[i]:
                vq = np.einsum('nct,nc->nt', Vp, gq) * W[:, None]
                gg[i, 1:] = (t - mt[i]).T @ vq
            else:
                for d in range(3):
                    gg[i, d + 1] = -(Vp[:, d] * ((qs - shift[i]) * W)[:, None]).sum(0) / lf.l[d]
            lf.q = None
        # faces, each from its finer (or first) leaf
        def data(P, W, Pb, Wb, d, sides):
            """the lift's flux and moments through one square, for the leaves beside it"""
            if len(W):
                qf, Vn = r.fields(P)[2], r.V(P)[:, d]
            for u, e in sides:
                if len(W):
                    Q = np.concatenate([np.ones((len(P), 1)), (P - lv[u].a) / lv[u].l - mt[u]], 1)
                    if both[u]:
                        gg[u, 0] += e * (W * qf) @ Vn
                    else:
                        gg[u] += e * (Q * (W * (qf - shift[u]))[:, None]).T @ Vn
                if both[u] and len(Wb):
                    gg[u, 0] += e * Wb @ r.V(Pb)[:, d]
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
                                    (P, W), (Pb, Wb) = r.face_quad(y, lf.h / 2, d)
                                    data(P, W, Pb, Wb, d, [(i, 2 * t - 1)])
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
                    (P, W), (Pb, Wb) = r.face_quad(y, lf.h, d)
                    sn = 2 * t - 1
                    data(P, W, Pb, Wb, d, [(u, e) for u, e in ((i, sn), (j, -sn)) if u is not None])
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
                    pi.append((i, j)), sg.append(sn)
                    for u, e in ((i, sn), (j, -sn)):
                        Q = (P - lv[u].a) / lv[u].l - mt[u]
                        at = {c: x for x, c in enumerate(s.cols[u].tolist())}
                        Br[u][:, [at[c] for c in cg.tolist()]] += e * (Q * w[:, None]).T @ T
        del Xs, data
        s.pi, s.sg, np_ = np.array(pi), np.array(sg), len(pi)
        cat = np.concatenate
        s.F = sp.csr_matrix((cat(fv), (cat(fr), cat(fc))), (np_, n))
        del fr, fc, fv
        t = np.arange(np_)
        s.Inc = sp.csr_matrix((cat([s.sg, -s.sg]).astype(float), (cat([s.pi[:, 0], s.pi[:, 1]]), cat([t, t]))), (nl, np_))
        s.edges, s.area = np.array(sorted({(min(a, b), max(a, b)) for a, b in pi})), None
        del pi, sg
        s.D0 = 0.5 * (D0 + D0.T)
        assert (s.kd > 0).all(), 'a function without energy'
        s.diag = s.kd
        s.net, gm = -gg[:, 0], -gg[:, 1:]
        # scales: the three moments by the leaf's own functions (loop); the four rows of a leaf together (levels), as disc.py
        B0 = (s.Inc @ s.F).tocsr()
        B0.sort_indices()
        rows, s.m00, s.koo, Bm, Qv, g3 = [], np.zeros(nl), np.ones(nl), [], [], []
        for i, (c, no, (sc, sv, Vt)) in enumerate(zip(s.cols, s.no, own_)):
            ns = len(c) - no
            B4 = np.zeros((4, len(c)))
            at = {x: k for k, x in enumerate(c.tolist())}
            a, b = B0.indptr[i], B0.indptr[i + 1]
            B4[0, [at[x] for x in B0.indices[a:b].tolist()]] = B0.data[a:b]
            B4[1:] = Br[i]
            s.koo[i] = sv[-1] / sv[0]
            Wo = (Vt @ (B4[:, ns:] / sc).T) / sv[:, None]
            cs = np.linalg.norm(Wo[:, 1:], axis=0)
            q, R = np.linalg.qr(Wo[:, 1:] / cs)
            R3 = np.linalg.inv(R).T / cs
            g3.append(R3 @ gm[i])
            Qv.append((Vt.T @ (q / sv[:, None])) / sc[:, None])
            Bm.append(R3 @ Br[i])
            Br[i] = None
            Wt = np.concatenate([(B4[:, :ns] / np.sqrt(s.kd[c[:ns]])).T, Wo])
            cs = np.linalg.norm(Wt, axis=0)
            R = np.linalg.qr(Wt / cs, mode='r')
            R = R * np.sign(np.diag(R))[:, None]
            M = np.linalg.inv(R).T / cs
            s.m00[i] = M[0, 0]
            rows.append((M @ B4)[:, perm[i]])
        s.gm = np.concatenate(g3)
        del B0, own_, perm, Br
        ptr = lambda k: np.cumsum([0] + [len(c) for c in s.cols for _ in range(k)])
        s.Bm = sp.csr_matrix((cat([b.ravel() for b in Bm]), cat([np.tile(c, 3) for c in s.cols]), ptr(3)), (3 * nl, n))
        del Bm
        s.Bm.sort_indices()
        s.Bm.eliminate_zeros()
        s.Bmt = s.Bm.T                                              # a view: no transposed copy
        s.rows = sp.csr_matrix((cat([b.ravel() for b in rows]), cat([np.tile(c, 4) for c in s.slots]), ptr(4)), (4 * nl, n))
        del rows
        s.rows.sort_indices()
        s.rows.eliminate_zeros()
        oc = [c[len(c) - k:] for c, k in zip(s.cols, s.no)]
        s.Q = sp.csr_matrix((cat([q.ravel() for q in Qv]), (cat([np.repeat(c, 3) for c in oc]), cat([np.tile(np.arange(3 * i, 3 * i + 3), len(c)) for i, c in enumerate(oc)]))), (n, 3 * nl))
        s.Qt = s.Q.T
        s.cols = None


class LSlots(Slots):
    """stale, lose: controls only (a cell not stored again; rows handed up dropped)"""

    def __init__(s, dc, hook=lambda name: None, stale=False, lose=False):
        s.stats, s.keep_dc, s.store, s.stale, s.lose, s.same = [], dc, dc.store, stale, lose, False
        plan, dc.plan, dc.sp = dc.plan, None, None
        for z in dc.leaves:
            z.q = None
        gc.collect()
        # the function groups are gone; the small objects that outlive them are made anew, so that they do not hold the groups' memory
        dc.roots, dc.slots, plan = [again(R) for R in dc.roots], [c.view() for c in dc.slots], [[[(int(k), tuple(map(int, I))) for k, I in new], [np.array(c).tolist() for c in ch], E] for new, ch, E in plan]
        tidy()
        s.refactored, s.n, s.nl = dc.refactored, dc.n, dc.nl
        s.roots, s.cols, s.ns, s.nr, s.lv = dc.roots, dc.slots, dc.n, 4 * dc.nl, []
        s.pool, s.changed, s.kept_least, s.cut_most, s.cut_sets, s.row_least, s.gaps, s.handed, s.live = True, 0, 1.0, 0.0, 0, 1.0, {}, 0, set()
        mean, wt, ids = np.zeros(4 * s.nl, bool), np.zeros(4 * s.nl), list(range(s.nl))
        mean[::4], wt[::4] = True, 1 / dc.m00**2
        l = WLevel(dc.rig.L, [(q.k, q.I) for q in dc.leaves], list(s.cols), Lazy(s.roots, ids), [list(range(4 * i, 4 * i + 4)) for i in range(s.nl)], dc.rows, mean, wt, [(4 * i, 4 * j) for i, j in dc.edges.tolist()], s.n)
        l.ids, l.slot, l.rslot = ids, np.arange(s.n, dtype=np.int32), np.arange(4 * s.nl, dtype=np.int32)
        dc.rows, dc.leaves, dc.leafid, dc.edges, dc.wet, dc.roots, dc.slots, dc.store = None, None, None, None, None, None, None, None
        hook('leaf level')
        while l.K > dc.kmin:
            v = Visit()
            v.K = l.K
            s.patches(l, v)
            hook('patches %d' % l.K)
            s.pool = l.K - 1 > dc.kmin
            l = s.merge(l, plan.pop(0), v)
            s.lv.append(v)
            hook('merge to %d' % l.K)
        t, _ = l.closing(range(l.G.shape[0]))
        Y, _, _, info = l.local(np.arange(l.n), range(len(l.cells)), list(range(l.G.shape[0])), complement(t))
        s.last_slots, s.last, s.last_info = l.slot, Factor(Y), info
        s.gap(info, 'last')
        for i in range(s.nl, len(s.roots)):
            if i not in s.live:
                s.roots[i] = None
        s.keep_dc = s.store = dc.lat = dc.lo = dc.hi = dc.rig = None
        s.pos, s.mark, s.skip = np.full(s.ns, -1, np.int32), np.full(s.ns, -1, np.int32), None
        hook('last')

    def put(s, D, slots):
        R, o, new = pack(D)
        s.refactored += new
        if s.pool:                                                  # (the last level's roots are not kept)
            R.a = s.store(R.a)
        s.roots.append(R)
        s.cols.append(s.store(np.asarray(slots)[o].astype(np.int32)))
        return o

    def patches(s, l, v):
        super().patches(l, v)
        v.patches = [(s.store(C.astype(np.int32)), s.store(cs), W) for C, cs, W in v.patches]
        s.live.update(v.T.tolist())                                 # touched: kept for good

    def form(s, Y):
        W = Factor(Y)
        W.a = s.store(W.a)
        return W

    def merge(s, f, plan, v):
        """wslots.Slots.merge, one coarse cell at a time: the transfer's rows of a cell's inside functions, its root and its rows are made, stored and let go. What the loop does not use (tree blocks, row blocks) is not made"""
        K, Kc, (cells, ch, E) = f.K, f.K - 1, plan
        st = dict(K=K, to=Kc, merged=0, closing=0, short=0, case_b=0, case_c1=0, least_row_sv=1.0)
        E3 = sp.kron(E, sp.identity(3), format='csr')
        E = plan = None
        # functions passed on: the fine function's row is a single 1, and no merged cell keeps it inside. They keep their slot.
        tree = {e: f.inside(c) for e, c in enumerate(ch) if f.cells[c[0]] != cells[e]}
        nr, mean, wt, crow, rowof, rslot, inner = 0, [], [], [], np.full(f.G.shape[0], -1), [], np.zeros(f.n, bool)
        close = {}
        for e, C in tree.items():
            close[e] = f.closing([r for i in ch[e] for r in f.crow[i]])
            if len(C) and close[e][0].shape[1] > len(close[e][0]):
                inner[C] = True
            else:
                tree[e] = None
        one = np.nonzero((np.diff(E3.indptr) == 1) & ~inner)[0]
        one = one[E3.data[E3.indptr[one]] == 1.0]
        cj, first = np.unique(E3.indices[E3.indptr[one]], return_index=True)
        fj = one[first]
        to = np.full(f.n, -1)
        to[fj] = cj
        # every column becomes a function of the coarser level (checked below); the slots are known before the cells
        slot = np.full(E3.shape[1], -1)
        slot[cj] = f.slot[fj]
        newc = np.nonzero(slot < 0)[0]
        slot[newc] = np.arange(s.ns, s.ns + len(newc))
        v.N = np.array([s.ns, s.ns + len(newc)], np.int32)
        s.ns += len(newc)
        cols, used, pos = [], np.zeros(E3.shape[1], bool), np.full(f.n, -1)
        ids, v.M, seen, live, new_rows = [], [], np.zeros(f.n, bool), s.live, []
        for e, c in enumerate(ch):
            rows = [r for i in c for r in f.crow[i]]
            C = T = None
            if e not in tree:                                       # not merged: its rows go on as they are
                crow.append(list(range(nr, nr + len(rows))))
                for r in rows:
                    rowof[r] = nr
                    mean.append(f.mean[r]), wt.append(f.wt[r]), rslot.append(f.rslot[r])
                    nr += 1
                R = sp.identity(len(rows), format='csr')
                q = to[f.cols[c[0]]]
                if (q >= 0).all() or s.stale:                       # (stale: a control only)
                    for i in np.nonzero(q < 0)[0]:                  # the control: taken for the coarse function it most resembles
                        x = E3[f.cols[c[0]][i]]
                        q[i] = x.indices[abs(x.data).argmax()]
                        s.changed += 1
                    cols.append(q), ids.append(f.ids[c[0]])
                    used[q] = True
                    Ge = f.G[rows]
                    if s.stale:                                     # (its rows in the same wrong names)
                        pos[f.cols[c[0]]] = q
                        new_rows.append(sp.csr_matrix((Ge.data, pos[Ge.indices], Ge.indptr), (len(rows), E3.shape[1])))
                        assert (new_rows[-1].indices >= 0).all()
                        pos[f.cols[c[0]]] = -1
                        continue
                    new_rows.append(R @ Ge @ E3)
                    continue
                s.changed += 1                                      # its shared functions have a wider box on the coarser mesh: the cell is stored again
            else:
                C, (t, sets) = tree[e], close.pop(e)
                nt, m = len(t), len(rows)
                st['merged'] += 1
                st['closing'] += nt
                left, rk = np.zeros((0, m)), 0
                if m > nt:
                    left = Q = complement(t)
                    if C is not None:
                        T, left, info = f.meet(C, c, rows, Q)
                        rk = info['rk']
                        s.gap(info, 'merge %d' % f.K)
                        st['least_row_sv'] = min(st['least_row_sv'], info.get('svmin', 1))
                    st['short'] += rk < m - nt
                new = np.arange(s.nr, s.nr + nt, dtype=np.int32)
                s.nr += nt
                crow.append(list(range(nr, nr + nt)))
                RI, RJ, RV = [], [], []
                for i in range(nt):
                    for j, r in enumerate(rows):
                        if t[i, j]:
                            RI.append(i), RJ.append(j), RV.append(t[i, j])
                            rowof[r] = nr
                    mean.append(True), wt.append(sum(f.wt[r] for r in sets[i])), rslot.append(new[i])
                    nr += 1
                n1 = nt
                for x in (left if not s.lose else ()):              # rows handed on
                    crow[-1].append(nr)
                    for j in range(m):
                        if x[j]:
                            RI.append(n1), RJ.append(j), RV.append(x[j])
                    mean.append(False), wt.append(0.0), rslot.append(s.nr)
                    s.nr += 1
                    s.handed += 1
                    nr += 1
                    n1 += 1
                R = sp.csr_matrix((RV, (RI, RJ)), (n1, m))
            # the transfer's rows of all functions of the cell
            fn = np.unique(np.concatenate([f.cols[i] for i in c]))
            Ge = f.G[rows]
            P = E3[fn]
            if T is not None:
                X = np.zeros((len(fn), len(rows)))
                X[np.searchsorted(fn, C)] = T
                P = (P - sp.csr_matrix(X) @ (Ge @ E3)).tocsr()
                P.eliminate_zeros()
                del X, T
            pos[fn] = np.arange(len(fn))
            sub = [P[pos[f.cols[i]]] for i in c]
            q = np.unique(np.concatenate([x.indices for x in sub]))
            A = np.concatenate([f.D[i] @ x[:, q].toarray() for i, x in zip(c, sub)])
            del sub
            if e in tree and len(A) > len(q):
                A = np.linalg.qr(A, mode='r')
            ok = np.abs(A).max(0) > 0
            q = q[ok]
            o = s.put(A[:, ok], slot[q])
            del A
            cols.append(q[o]), ids.append(len(s.roots) - 1)
            used[q] = True
            assert s.stale or (pos[Ge.indices] >= 0).all(), 'a row reaches out of its cell'
            Ge = sp.csr_matrix((Ge.data, pos[Ge.indices], Ge.indptr), (len(rows), len(fn)))
            new_rows.append(R @ Ge @ P)
            if C is not None:
                seen[C] = True
                v.M.append((ids[-1], s.store(f.slot[C].astype(np.int32)), s.store(np.asfortranarray(P[pos[C]][:, cols[e]].toarray()))))
            pos[fn] = -1
            for i in c:                                             # read again only where a patch touches the cell
                if f.ids[i] >= s.nl and f.ids[i] not in live:
                    s.roots[f.ids[i]] = None
        st['dropped'] = int((~used).sum())
        assert used.all() or s.stale, 'a function lost on the way'
        nc = E3.shape[1]
        G = sp.vstack(new_rows, format='csr')
        del new_rows
        rest = np.nonzero((to < 0) & ~seen)[0]
        p = E3[rest]
        del E3
        q = np.unique(p.indices)
        v.A2, v.J2, v.P2 = f.slot[rest].astype(np.int32), slot[q].astype(np.int32), p[:, q].tocsr()
        F = [s.cols[i] for i in v.T] + [v.A2] + [m[1] for m in v.M]
        v.F = np.unique(np.concatenate(F)).astype(np.int32)
        edges = {(min(rowof[i], rowof[j]), max(rowof[i], rowof[j])) for i, j in f.edges}
        edges = sorted((int(i), int(j)) for i, j in edges if i != j)
        l = WLevel(Kc, cells, cols, Lazy(s.roots, ids), crow, G, np.array(mean), np.array(wt), edges, nc)
        l.ids, l.slot, l.rslot = ids, slot.astype(np.int32), np.array(rslot, np.int32)
        st.update(n_fine=f.n, n_coarse=l.n, new_slots=len(newc), cells=len(cells))
        s.stats.append(st)
        return l

    # ---- the leaf system, one leaf at a time ----
    def KE(s, x):
        """K x and x'K x."""
        out, E = np.zeros_like(x), np.zeros((x.shape[1],) * 2)
        for i in range(s.nl):
            D, c = s.roots[i].full(), s.cols[i]
            y = D @ x[c]
            E += y.T @ y
            out[c] += D.T @ y
        return out, E

    def size(s, x):
        """energy norm of each column."""
        E = np.zeros(x.shape[1])
        for i in range(s.nl):
            E += ((s.roots[i].full() @ x[s.cols[i]])**2).sum(0)
        return np.sqrt(E)

    def tri(s, x):
        """triangle of the QR of D x, a few leaves at a time."""
        R = np.zeros((0, x.shape[1]))
        for a in range(0, s.nl, 32):
            R = np.linalg.qr(np.concatenate([R] + [s.roots[i].full() @ x[s.cols[i]] for i in range(a, min(a + 32, s.nl))]), mode='r')
        return R

    # ---- cycle ----
    def cycle(s, b):
        bg, xg = np.zeros((s.ns, b.shape[1])), np.zeros((s.ns, b.shape[1]))
        bg[:s.n] = b
        s.visit(0, bg, xg)
        del bg
        return xg[:s.n].copy()

    def visit(s, i, bg, xg):
        if i == len(s.lv):
            xg[s.last_slots] = s.last.apply(bg[s.last_slots])
            return
        v, pos = s.lv[i], s.pos
        b = bg[v.F]
        x, out = np.zeros_like(b), np.zeros_like(b)
        pos[v.F] = np.arange(len(v.F))
        s.sweep(v, v.patches, b, x, out)
        np.subtract(b, out, out)
        bg[v.F] = out
        pos[v.F] = -1
        del out
        bg[v.N[0]:v.N[1]] = 0
        for e, C, B in v.M:
            bg[s.cols[e]] += B.T @ bg[C]
        bg[v.J2] += v.P2.T @ bg[v.A2]
        s.visit(i + 1, bg, xg)
        for e, C, B in v.M:
            xg[C] = B @ xg[s.cols[e]]
        xg[v.A2] = v.P2 @ xg[v.J2]
        pos[v.F] = np.arange(len(v.F))
        x += xg[v.F]
        s.sweep(v, v.patches[::-1], b, x, None)
        xg[v.F] = x
        pos[v.F] = -1

    def sweep(s, v, patches, b, x, out):
        """patches in turn. A cell's image y = D x lives from the first patch that touches the cell to the last;
        out (first sweep, x from zero): gathers D'y when a cell is done."""
        if s.skip == v.K:
            return
        mark, pos, left, Y = s.mark, s.pos, {}, {}
        for _, cs, _ in patches:
            for c in cs.tolist():
                left[c] = left.get(c, 0) + 1
        for C, cs, W in patches:
            Cl = pos[C]
            r = b[Cl]
            mark[C] = np.arange(len(C))
            blk = []
            for c in cs.tolist():
                D, cols = s.roots[c].full(), s.cols[c]
                p = mark[cols]
                k = np.nonzero(p >= 0)[0]
                A, p = D[:, k], p[k]
                if c not in Y:
                    Y[c] = np.zeros((len(D), b.shape[1])) if out is not None else D @ x[pos[cols]]
                r[p] -= A.T @ Y[c]
                blk.append((c, A, p))
            mark[C] = -1
            dx = W.apply(r)
            x[Cl] += dx
            for c, A, p in blk:
                Y[c] += A @ dx[p]
                left[c] -= 1
                if left[c] == 0:
                    y = Y.pop(c)
                    if out is not None:
                        out[pos[s.cols[c]]] += s.roots[c].full().T @ y


def loop(S, Y, P, f, d, limit=40, fn=None, past=0, truth=None, D0=None, hook=None):
    """j2.loop: same start, put-back twice a step and three readings; no image of the whole system is formed. truth: (field, its size) for the true error at each step"""
    tidy()
    fn = nr(f) if fn is None else fn
    U = P.start(d)
    Q = KQ = None
    H, hit = [], None
    for k in range(limit + 1):
        if k:
            U += P.T(P.res(d, U))
        rr, E = S.KE(U)
        un = np.maximum(np.sqrt(np.diag(E)), 1e-300)
        h = dict()
        if truth is not None:
            h['err'] = (S.size(U - truth[0]) / truth[1]).tolist()
        if D0 is not None:
            c = f.T @ U
            h['E'] = D0 - c - c.T + E
        np.subtract(f, rr, rr)
        rr = P.rest(rr)
        left = P.res(d, U)
        h['whole'] = float((nr(rr) / fn).max())
        h['rows'] = float((P.rows(left) / un).max())
        Z = P.back(S.cycle(rr))
        t = np.einsum('ij,ij->j', rr, Z)
        h['neg'] = bool((t < 0).any())
        h['energy'] = float(np.hypot(np.sqrt(abs(t)) / un, S.size(P.T(left)) / un).max())
        h['diag'] = float((nr(P.wk * rr) / un).max())
        H.append(h)
        if hook is not None:
            hook('step %d' % k)
        if not np.isfinite(h['energy']):
            break
        if hit is None and h['energy'] < TOL and h['rows'] < ROWS and h['whole'] < TOL and not h['neg']:
            hit = k
        if k == limit or hit is not None and k >= hit + past:
            break
        del left
        if Q is not None:
            for _ in range(2):
                Z -= Q @ (KQ.T @ Z)
        Q = KQ = None
        R = S.tri(Z)
        t = nr(R)
        try:
            Z /= t
            Q = np.linalg.solve((R / t).T, Z.T).T
        except np.linalg.LinAlgError:
            break
        del Z
        KQ = S.KE(Q)[0]
        U += Q @ (Q.T @ rr)
        del rr
    return U, H, hit


def face_map(Y, FaceMap):
    """the by-face map, its transposed copies replaced by views"""
    P = FaceMap(Y)
    P.Ct, P.Ft, P.fo.Zt = P.C.T, P.F.T, P.fo.Z.T
    Y.cell = Y.no = None
    P.fo.seq, P.fo.order = np.array(P.fo.seq), None
    return P
