"""arm.py OUTDIR CASE [CASE ...]: one system, start checks of the tree and of the graph map, then the same loop in four arms.
arms: tree = the unchanged version; graph = start and read by the graph map; graph+ = and the rows met again after each step by one pass of it;
tree+ = the tree's start and read, rows met again by the graph map."""
import json, resource, sys, time
import numpy as np
import scipy.sparse as sp
from disc import Disc, FACEN, LOC
from graph import Graph, Failed
from gcases import rig, isbox
from levels import Solver
from loop import Sys

nr = np.linalg.norm
ARMS = {'tree': (0, 0), 'graph': (1, 0), 'graph+': (1, 1), 'tree+': (0, 1)}
# the second set: each correction of the cycle put back in the rows before it is made conjugate, z <- z - T(B z), by the graph map (cg) or the tree (ct)
CORR = {'tree': (0, 0), 'tree:ct': (0, 'ct'), 'tree:cg': (0, 'cg'), 'graph:ct': (1, 'ct'), 'graph:cg': (1, 'cg')}


def cg(S, F, G, start, read, pj, meet=None, limit=45, stop=1e-10, ref=None, keep=False, back=None):
    """the unchanged block loop (no early ending by the fallen energy); meet: rows met again after every step"""
    sv = S.sv
    S.norms(F, G)
    U = start(G)
    Q = DQ = None
    H = []
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = pj(read(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        E = -F.T @ U
        E = E + E.T + DU.T @ DU
        H.append(dict(whole=w, scaled=sc, rows=rows, E=E, DU=DU if keep else None, err=None if ref is None else float((nr(DU - ref, axis=0) / nr(ref, axis=0)).max())))
        if w < stop or k == limit or not np.isfinite(w):
            break
        Z = sv.cycle(rr)
        if back is not None:
            Z = Z - back(pj(S.B @ Z))
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = nr(DZ, axis=0)
        q, r = np.linalg.qr(DZ / s)
        Q = np.linalg.solve(r.T, (Z / s).T).T
        DQ = q
        U = U + Q @ (Q.T @ rr)
        if meet is not None:
            U = U + meet(G - pj(S.B @ U))
    H[-1]['DU'] = DU
    return U, p, H


def first(H, tol):
    return next((k for k, h in enumerate(H) if h['whole'] < tol), None)


def asserts(dc, S):
    """largest level jump over a face; faces of one leaf only; sum of the mean rows over their size"""
    jump = max(abs(dc.leaves[i].k - dc.leaves[j].k) for i, j in dc.edges)
    r, near, single, worst = dc.rig, {}, 0, 0.0
    for i, j in dc.edges:
        near.setdefault(i, set()).add(j), near.setdefault(j, set()).add(i)
    for i, lf in enumerate(dc.leaves):
        for d in range(3):
            for s in (0, 1):
                nb = list(lf.I)
                nb[d] += 2 * s - 1
                nb = tuple(nb)
                if r.in_region(lf.k, nb) and r.refined(lf.k, nb):
                    continue                                        # counted from the finer side
                k, q = lf.k, nb
                j = dc.leafid.get((k, q)) if r.in_region(k, q) else None
                if not r.in_region(k, q):
                    while k > 0 and j is None:
                        k, q = k - 1, tuple(a >> 1 for a in q)
                        j = dc.leafid.get((k, q))
                if j is None:
                    y = lf.x0.copy()
                    y[d] += s * lf.h
                    W = r.face_quad(y, lf.h, d)[0][1]
                    if len(W) and W.sum() > 0:
                        single += 1
                        worst = max(worst, float(W.sum()) / lf.h**2)
    B0 = S.B[::4]
    a = sp.diags(1 / dc.m00) @ B0
    size = np.asarray(abs(a).sum(0)).ravel()
    tot = np.abs(np.asarray(a.sum(0)).ravel())
    own = size == 0
    return dict(level_jump=jump, one_leaf_faces=single, one_leaf_worst_share=worst, mean_sum=float((tot[~own] / size[~own]).max()))


def unit_data(g, tree=None, extra=20, seed=5):
    """every leaf's mean row (against its set's anchor) and every row 1..3 with a unit datum: rows left after ONE pass; and the planted error, all leaves"""
    nl, B = g.nl, g.B
    ot = dict(mean=0.0, moments=0.0, planted_least=np.inf, planted_seen=0, planted_told=0, planted=0, tree=0.0, clean_worst_leaf=None)
    anch = np.array(g.anchor)[g.set]
    todo = np.arange(nl)
    if nl > 6000:                                                   # the smallest ones and others at random
        o = np.argsort(g.one)
        todo = np.sort(np.concatenate([o[:500], np.random.default_rng(seed).choice(o[500:], 500, replace=False)]))
    for b in range(0, len(todo), 128):
        i = todo[b:b + 128]
        i = i[anch[i] != i]
        q = np.arange(len(i))
        D = np.zeros((4 * nl, len(i)))
        D[4 * i, q] = 1
        D[4 * anch[i], q] -= g.one[i] / g.one[anch[i]]
        e = abs(D - B @ g.T(D)).max(0)
        if e.max() > ot['mean']:
            ot['mean'], ot['clean_worst_leaf'] = float(e.max()), int(i[e.argmax()])
        if tree is not None:
            ot['tree'] = max(ot['tree'], float(abs(D - B @ tree(D)).max()))
        # one leaf's row of the carrier times (1 + 1e-10): S~ = f S f, so T~ g = T (g / f)
        P = D.copy()
        P[4 * i, q] /= 1 + 1e-10
        e0, e = e, abs(D - B @ g.T(P)).max(0)
        ot['planted_told'] += int((e > np.maximum(1e-11, 3 * e0)).sum())
        ot['planted'] += len(i)
        ot['planted_seen'] += int((e > 1e-11).sum())
        ot['planted_least'] = min(ot['planted_least'], float(e.min()))
        for r in (1, 2, 3):
            D = np.zeros((4 * nl, len(i)))
            D[4 * i + r, q] = 1
            ot['moments'] = max(ot['moments'], float(abs(D - B @ g.T(D)).max()))
    return ot


def replanted(dc, B, g, seed=5, n=12):
    """the same planted error made for real in the matrix, at the smallest leaf and at others"""
    c = [i for i in np.argsort(g.one) if i not in g.anchor]
    c = c[:2] + [int(x) for x in np.random.default_rng(seed).choice(c[2:], n - 2, replace=False)]
    seen, one, two = 0, [], []
    for i in c:
        a = g.anchor[g.set[i]]
        h = Graph(dc, B, plant=(i, 1e-10))
        D = np.zeros((4 * g.nl, 1))
        D[4 * i], D[4 * a] = 1, -g.one[i] / g.one[a]
        u = h.T(D)
        e = float(abs(D - B @ u).max())
        one.append(e)
        two.append(float(abs(D - B @ (u + h.T(D - B @ u))).max()))
        seen += e > 1e-11
    return dict(tried=len(c), seen=int(seen), least_one_pass=min(one), worst_two_passes=max(two))


def midnodes(dc):
    """control: only the middle nodes of equal faces carry flux (and every node of a coarse face with finer neighbours)"""
    m = np.zeros(dc.n, bool)
    idx = {k: i for i, k in enumerate(dc.keys)}
    mid = [j for j in range(27) if (LOC[j] == 1).sum() == 2]
    for lf in dc.leaves:
        c = dc.cell(lf.k, lf.I)
        sh, _ = dc.gather(lf.k, lf.I)
        at = {int(j): a for j, a in zip(c.sh, sh)}
        for d in range(3):
            for s in (0, 1):
                j = [q for q in FACEN[d, s] if q in mid][0]
                if j in at:
                    a = at[j]
                    for kk, _ in a:
                        m[3 * idx[kk] + d] = True
                    if len(a) > 1:
                        for q in FACEN[d, s]:
                            for kk, _ in at.get(int(q), []):
                                m[3 * idx[kk] + d] = True
    return m


def loads(dc, S, name, pj):
    """the drag loads, or for the boxes: three white loads and two fluxes from a leaf left of x = 0 to one right of it"""
    if not isbox(name):
        return dict(drag=(dc.F, pj(dc.G), None))
    r = np.random.default_rng(1)
    zu, zp = r.standard_normal((dc.n, 3)), pj(r.standard_normal((S.B.shape[0], 3)))
    o = dict(white=(S.K(zu) + S.BT @ zp, pj(S.B @ zu), zu))
    x = np.array([l.x0[0] + 0.5 * l.h for l in dc.leaves])
    vol = np.array([l.vol for l in dc.leaves])
    L, R = np.nonzero((x < -1) & (vol > 0.1))[0], np.nonzero((x > 1) & (vol > 0.01))[0]
    G = np.zeros((S.B.shape[0], 2))
    for j in range(2):
        G[4 * L[j * (len(L) - 1)], j], G[4 * R[j * (len(R) - 1)], j] = dc.m00[L[j * (len(L) - 1)]], -dc.m00[R[j * (len(R) - 1)]]
    o['flux'] = (np.zeros((dc.n, 2)), G, None)
    return o


def main(out, name, arms=ARMS, tail=''):
    checks = arms is ARMS
    t0 = time.time()
    log = lambda *a: print('[%6.1f]' % (time.time() - t0), name, *a, flush=True)
    rec = dict(case=name)

    def write():
        with open('%s/%s.json' % (out, name.replace(':', '_') + tail), 'w') as f:
            json.dump(rec, f, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    dc = Disc(rig(name))
    dc.assemble()
    lv = dc.leaves
    sm = min(l.vol / l.h**3 for l in lv)
    rec.update(unknowns=dc.n, leaves=len(lv), L=dc.rig.L, gap=float(4 - dc.rig.ecc) if hasattr(dc.rig, 'ecc') else None, smallest_share=sm, least_extent=float(min((l.l / l.h).min() for l in lv)),
               one_ratio=float((1 / dc.m00).min() / (1 / dc.m00).max()))
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    rec['asserts'] = asserts(dc, S)
    mg = [x for x in sv.stats if 'most_restoring' in x]
    rec['most_restoring'], rec['least_row_sv'], rec['short'] = max(x['most_restoring'] for x in mg), min(x['least_row_sv'] for x in mg), sum(x['short'] for x in mg)
    by = sv.bytes()
    rec['bytes_total'], rec['bytes_T0'], rec['bytes_Tt'], rec['bytes_R'] = by['total'], by['T0'], by['Tt'], by['R']
    rec['tree_touched_a_pass'] = int(sum(l.G.nnz for l in sv.lv[:-1]) + sum(M.nnz for M in sv.Tt + sv.R + sv.P) + sv.T0.size)
    log('system', dc.n, len(lv), 'smallest %.1e' % sm, rec['asserts'])
    try:
        g = Graph(dc, S.B)
        rec['graph'] = dict(failed=None, sets=g.nsets, least_pivot=float(g.piv.min()), symmetric=g.symmetric, koo_least=g.koo, **g.size())
    except Failed as x:
        g = None
        rec['graph'] = dict(failed=str(x))
        log('FACTOR FAILED', x)
    pj = g.pj if g else S.pj
    rnd = np.random.default_rng(3)
    LD = loads(dc, S, name, pj)
    if g and checks:
        A = g.A
        rec['graph']['condition'] = cond(A, g.lu)
        # planted, unit data
        rec['unit'] = unit_data(g, sv.tree)
        rec['planted_real'] = replanted(dc, S.B, g)
        # transpose and read
        w = pj(rnd.standard_normal((4 * len(lv), 4)))
        f = rnd.standard_normal((dc.n, 4)) * np.sqrt(dc.diag)[:, None]
        t = {}
        for ps in (1, 2):
            a, b = (g.start(w, ps) * f).sum(0), (w * g.read(f, ps)).sum(0)
            t['transpose%d' % ps] = float((abs(a - b) / (nr(g.start(w, ps), axis=0) * nr(f, axis=0))).max())
            t['transpose_own_size%d' % ps] = float((abs(a - b) / abs(a)).max())
            t['read%d' % ps] = float((nr(pj(g.read(S.BT @ w, ps)) - w, axis=0) / nr(w, axis=0)).max())
            t['white_rows%d' % ps] = float((abs(w - S.B @ g.start(w, ps)).max(0) / abs(w).max(0)).max())
        t['tree_read'] = float((nr(pj(sv.treeT(S.BT @ w)) - w, axis=0) / nr(w, axis=0)).max())
        rec['maps'] = t
        # other anchors, one pass, unit data at every leaf is too much: white data
        rec['anchors'] = {}
        for an in ('first', 'smallest'):
            try:
                h = Graph(dc, S.B, anchor=an)
                rec['anchors'][an] = dict(least_pivot=float(h.piv.min()), rows=[float(abs(w - S.B @ h.start(w, ps)).max()) for ps in (1, 2)], one=float(h.one[h.anchor[0]] / g.one[g.anchor[0]]))
            except Failed as x:
                rec['anchors'][an] = dict(failed=str(x))
        try:
            h = Graph(dc, S.B, carriers=midnodes(dc))
            rec['midnode'] = {}
            for q, (F, G, _) in LD.items():
                rec['midnode'][q] = dict(rows=float((nr(G - S.B @ h.start(G), axis=0) / nr(G, axis=0)).max()), energy=nr(S.l.Dx(h.start(G)), axis=0).tolist())
        except Failed as x:
            rec['midnode'] = dict(failed=str(x))
        log('unit', rec['unit'], 'maps', {k: '%.1e' % v for k, v in t.items()})
    write()
    rec['loads'] = {}
    big = dc.n > 200000                                             # no reference: the direct solve does not fit
    part = name.split(':')[3] if name[0] == 'w' and name.count(':') > 2 else None
    for q, (F, G, zu) in LD.items():
        o = rec['loads'][q] = dict(arms={}, start={})
        gn = nr(G, axis=0)
        starts = dict(tree=lambda ps: sv.tree(G) if ps == 1 else sv.start(G))
        if g:
            g.lam = 0.0
            starts['graph'] = lambda ps: g.start(G, ps)
        ref = None
        if zu is not None:
            ref = S.l.Dx(zu)
        elif not isbox(name) and not big:
            ref, D0 = reference(dc, S, G, pj, o, log), dc.D0
        U0 = {}
        for k, st in starts.items():
            o['start'][k] = dict(rows=[float((nr(pj(S.B @ st(ps)) - G, axis=0) / gn).max()) for ps in (1, 2)] + ([float((nr(pj(S.B @ st(3)) - G, axis=0) / gn).max())] if k == 'graph' else []))
            U0[k] = S.l.Dx(st(2))
        if g:
            o['start']['graph']['largest_lam'] = g.lam
        Ue = {}
        for a, (gr, me) in arms.items():
            if (gr or me in (1, 'cg')) and not g or part and part != str(gr):
                continue
            t1 = time.time()
            try:
                U, p, H = cg(S, F, G, g.start if gr else sv.start, g.read if gr else sv.treeT, pj, g.T if me == 1 else None, back={'cg': g and g.T, 'ct': sv.tree}.get(me), ref=ref, keep=isbox(name))
            except (np.linalg.LinAlgError, ValueError) as x:
                o['arms'][a] = dict(broke=str(x))
                continue
            Ue[a] = H[-1]['DU']
            o['arms'][a] = dict(steps8=first(H, 1e-8), steps10=first(H, 1e-10), run=len(H) - 1, whole=[h['whole'] for h in H], scaled=[h['scaled'] for h in H], rows=[h['rows'] for h in H],
                                E=H[-1]['E'].tolist(), H=H)
            log(q, a, 'steps', first(H, 1e-8), first(H, 1e-10), 'last %.1e' % min(h['whole'] for h in H), 'rows start %.1e worst %.1e' % (H[0]['rows'], max(h['rows'] for h in H)))
        if ref is None:                                             # no reference: the end of the arm with the least whole residual, said so
            b = min((a for a in Ue), key=lambda a: o['arms'][a]['whole'][-1])
            ref = Ue[b]
            o['reference'] = 'end of ' + b
        rn = nr(ref, axis=0)
        o['size'] = rn.tolist()
        for k in U0:
            o['start'][k]['distance'] = float((nr(U0[k] - ref, axis=0) / rn).max())
            o['start'][k]['energy'] = float((nr(U0[k], axis=0) / rn).max())
        for a, r in o['arms'].items():
            H = r.pop('H', None)
            if H:
                r['energy_error'] = [h['err'] for h in H] if H[0]['err'] is not None else [float((nr(h['DU'] - ref, axis=0) / rn).max()) for h in H if h['DU'] is not None]
                if 'D' in (o.get('reference') or {}):
                    D = np.array(o['reference']['D'])
                    r['drag_error'] = [float(nr(D0 + h['E'] - D) / nr(D)) for h in H]
        H = None
        write()
    rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write()
    log('done')


def cond(A, lu):
    """largest over smallest eigenvalue of the scaled scalar system"""
    import scipy.sparse.linalg as sl
    n = A.shape[0]
    try:
        hi = sl.eigsh(A, 1, which='LA', return_eigenvectors=False, tol=1e-3)[0]
        lo = sl.eigsh(sl.LinearOperator((n, n), matvec=lu.solve, dtype=float), 1, which='LA', return_eigenvectors=False, tol=1e-3)[0]
        return float(hi * lo)
    except Exception as x:
        return str(x)


def reference(dc, S, G, pj, o, log):
    import corr
    import ref
    l = S.l
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)])
    j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n))
    D.eliminate_zeros()
    C = corr.Corr(D, S.B, l)
    Y = ref.System(D, S.B, dc.F, G, dc.D0, dc.one)
    U, P, h = Y.refine(C, 25)
    C.free()
    o['reference'] = dict(D=Y.E(U).f().tolist(), ru=h[-1]['ru'], rp=h[-1]['rp'], last_change=h[-1]['dE'], rounds=len(h) - 1)
    log('reference', {k: o['reference'][k] for k in ('ru', 'rp', 'last_change', 'rounds')})
    return l.Dx(U.f())


if __name__ == '__main__':
    bad = 0
    second = sys.argv[2] == '-z'
    for c in sys.argv[2 + second:]:
        try:
            main(sys.argv[1], c, *((CORR, '_z') if second else ()))
        except Exception:
            import traceback
            traceback.print_exc()
            bad = 1
    sys.exit(bad)
