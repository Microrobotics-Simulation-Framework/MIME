"""python run.py MODE OUT [A B]: arms on the model of att.py. Arms:
pg<r>   penalty cycle, corrections put back by the row map (dense QR, rank by counting), rows = one a piece
pl<r>   the same with the sparse anchored factor in place of the QR
pf<r>   the same cycle, row map and data on the fundamental cuts of a largest-capacity spanning forest (data by face)
cut     the present loop of m2d.py (copied unchanged), fed this model's matrices (one piece a cell, all functions live)
turn    pg with the put-back's sign turned (control)"""
import json, sys
import numpy as np
import att
import m2d
from att import Model, RowMap, GraphMap, PG, loop, summary

FULL = (0.0, 1.0, 0.0, 1.0)


def allfull(n):
    return {(i, j): [FULL] for i in range(n) for j in range(n)}


def rand_pose(n, seed, pe=0.0, two=True):
    """each cell: full, a part box on a random side, a sliver box (10^-12 .. 10^-1), two bits split by a thin plate, or empty."""
    rng = np.random.default_rng(seed)
    bx = {}
    for i in range(n):
        for j in range(n):
            u = rng.random()
            if u < 0.45:
                bl = [FULL]
            elif u < 0.75 or (not two and u >= 0.87):
                c = rng.uniform(0.15, 0.85)
                bl = [[(0.0, c, 0.0, 1.0)], [(c, 1.0, 0.0, 1.0)], [(0.0, 1.0, 0.0, c)], [(0.0, 1.0, c, 1.0)]][rng.integers(4)]
            elif u < 0.87:
                l = float(10**rng.uniform(-12, -1))
                bl = [[(0.0, l, 0.0, 1.0)], [(1 - l, 1.0, 0.0, 1.0)], [(0.0, 1.0, 0.0, l)], [(0.0, 1.0, 1 - l, 1.0)],
                      [(0.0, l, 0.0, l)], [(1 - l, 1.0, 1 - l, 1.0)]][rng.integers(6)]
            elif u < 1 - pe:
                c, w = rng.uniform(0.2, 0.8), float(10**rng.uniform(-8, -1))
                bl = [(0.0, 1.0, 0.0, c - w / 2), (0.0, 1.0, c + w / 2, 1.0)] if rng.random() < 0.5 else [(0.0, c - w / 2, 0.0, 1.0), (c + w / 2, 1.0, 0.0, 1.0)]
            else:
                bl = []
            bx[i, j] = bl
    return bx


def birth(n, eps, rho):
    bx = allfull(n)
    bx[2, 3] = [(0.0, rho * eps, 0.0, eps)]
    return bx


def throat(n, eps, a=0.37, col=3, jt=2):
    bx = allfull(n)
    for j in range(n):
        bx[col, j] = [(0.0, 0.9, 0.0, 1.0)]
    bx[col, jt] = [(0.0, 1.0, 0.0, a + eps)]
    bx[col + 1, jt] = [(0.0, 1.0, a, 1.0)]
    return bx


def film(n, t, i0, i1, j0=None, a=0.4):
    """a film of thickness t along x through a body: cells i0 .. i1 - 1 of row j0; the body fills those columns otherwise."""
    j0 = n // 2 if j0 is None else j0
    bx = allfull(n)
    for i in range(i0, i1):
        for j in range(n):
            bx[i, j] = [(0.0, 1.0, a, a + t)] if j == j0 else []
    return bx


def pockets(n, k, wall=False, i=3, j=3):
    """k closed pockets in one cell, each wet only on the face to the left neighbour."""
    if wall:
        i, j = 0, 0
    bx = allfull(n)
    h = 0.8 / k
    bx[i + 1, j] = [(0.0, 0.5, 0.1 + h * m + 0.1 * h * (m % 2), 0.1 + h * m + 0.7 * h) for m in range(k)]
    return bx


def hangpose(n, k1, k2, i=3, j=2):
    """pockets behind the two fine faces of one hanging face (the nodes at 1/4 and 3/4 follow the coarse quadratic)."""
    bx = allfull(n)
    for jj, k in ((j, k1), (j + 1, k2)):
        h = 0.8 / max(k, 1)
        bx[i + 1, jj] = [(0.0, 0.5, 0.1 + h * m, 0.1 + h * m + 0.6 * h + 0.05 * h * m) for m in range(k)]
    p = 2 * i + 2
    hang = []
    for c in (0, 1):
        d = [att.dof(n, p, 2 * j + q, c) for q in range(5)]
        for q, s in ((1, 0.25), (3, 0.75)):
            w = att.shp(s)
            hang.append((d[q], [(d[0], w[0]), (d[2], w[1]), (d[4], w[2])]))
    return bx, hang


def exact_cut_res(md, N, phi, U):
    """the face-posed rows, evaluated in exact rationals: for each cut, |sum of (flux of U - datum)| over the sum of the terms' sizes."""
    from fractions import Fraction as Fr
    Fd = md.F
    worst = 0.0
    fl = []
    for e in range(Fd.shape[0]):
        nz = np.nonzero(Fd[e])[0]
        terms = [Fr(float(Fd[e, d])) * Fr(float(U[d])) for d in nz]
        fl.append((sum(terms, Fr(0)) - Fr(float(phi[e])), sum((abs(t) for t in terms), Fr(0)) + abs(Fr(float(phi[e])))))
    for k in range(N.shape[0]):
        nz = np.nonzero(N[k])[0]
        num = sum((int(N[k, e]) * fl[e][0] for e in nz), Fr(0))
        den = sum((fl[e][1] for e in nz), Fr(0))
        if den > 0:
            worst = max(worst, float(abs(num) / den))
    return worst


def reference(md, Bc, gc, F):
    rm = RowMap(Bc, md.mi)
    K = md.K
    Z = rm.null()
    U0 = rm.lift(gc)
    U0 = U0 + rm.lift(gc - Bc @ U0)
    A = Z.T @ (K @ Z)
    d = 1 / np.sqrt(np.diag(A))
    y = d * np.linalg.solve(A * np.outer(d, d), d * (Z.T @ (F - K @ U0)))
    Ud = U0 + Z @ y
    return Ud, float(np.abs(gc - Bc @ Ud).max() / (np.abs(Bc) @ np.abs(Ud) + np.abs(gc)).max()), \
        float(np.linalg.norm(d * (Z.T @ (F - K @ Ud))) / np.linalg.norm(d * (Z.T @ F))), float(np.linalg.cond(A * np.outer(d, d)))


def reference_svd(md, Bc, gc, F):
    """reference for rows that may be dependent: rank read off the singular values at their largest gap below 1e-6 (reference only)."""
    K = md.K
    Us, sv, Vt = np.linalg.svd(Bc * md.mi, full_matrices=True)
    ratio = sv[1:] / sv[:-1]
    k = int(np.argmin(ratio)) + 1 if ratio.min() < 1e-6 else len(sv)
    gap = float(ratio.min())
    Z = md.mi[:, None] * Vt[k:].T
    U0 = md.mi * (Vt[:k].T @ ((Us[:, :k].T @ gc) / sv[:k]))
    A = Z.T @ (K @ Z)
    d = 1 / np.sqrt(np.diag(A))
    y = d * np.linalg.solve(A * np.outer(d, d), d * (Z.T @ (F - K @ U0)))
    Ud = U0 + Z @ y
    return Ud, float(np.abs(gc - Bc @ Ud).max() / (np.abs(Bc) @ np.abs(Ud) + np.abs(gc)).max()), \
        float(np.linalg.norm(d * (Z.T @ (F - K @ Ud))) / np.linalg.norm(d * (Z.T @ F))), float(np.linalg.cond(A * np.outer(d, d))), len(sv) - k, gap


def case(n, boxes, seed, arms, data='face', energy='cut', sigma=0.0, flat=False, hang=(), ref=True, limit=100, plant=None, noref_face=False, svdref=False, sym=False):
    md = Model(n, boxes, energy, sigma, flat, hang)
    big = md.K.shape[0] > 2500
    if not big:
        md.B, md.F, md.D = md.B.toarray(), md.F.toarray(), md.D.toarray()
    K, B = md.K, md.B
    rng = np.random.default_rng(seed)
    nd = K.shape[0]
    F = K @ rng.standard_normal(nd)
    ul = rng.standard_normal(nd)
    phi = md.F @ ul
    if data == 'zero':
        phi = np.zeros(len(md.edges))
    if data in ('face', 'zero'):
        g = (md.D @ phi) / md.sc
    else:
        g = md.pj(rng.standard_normal(B.shape[0]))
        phi = None
    if plant is not None:                                # a planted dependent row: row k made an exact copy of row j, data too
        k, j = plant
        B = B.copy()
        B[k], g[k] = B[j], g[j]
        md.B = B
    out = dict(n=nd, pieces=B.shape[0], sets=md.nsets, edges=len(md.edges), zero_rows=len(md.zero_rows), arms={})
    N = sc_cut = None
    if not big:
        Q = np.linalg.qr(md.t0.T, mode='complete')[0][:, md.nsets:].T
        Bq, gq = Q @ B, Q @ g
    if phi is not None and not big:
        N, tree = md.cuts()
        Bh = N @ md.F
        sc_cut = np.sqrt(((Bh * md.mi)**2).sum(1))
        Bh, gh = Bh / sc_cut[:, None], (N @ phi) / sc_cut
    Ud = None
    if ref and not big:
        try:
            if svdref:
                Ud, rr_, rg_, rc_, short, gap = reference_svd(md, Bq, gq, F)
                out.update(ref_kind='svd', ref_short=short, ref_svgap=gap)
            elif phi is not None and not noref_face:
                Ud, rr_, rg_, rc_ = reference(md, Bh, gh, F)
                out['ref_kind'] = 'cuts'
            else:
                Ud, rr_, rg_, rc_ = reference(md, Bq, gq, F)
                out['ref_kind'] = 'pieces'
            out.update(ref_UKU=float(Ud @ (K @ Ud)), ref_rows=rr_, ref_grad=rg_, ref_cond=rc_, ref_rows_pieces=float(np.abs(md.pj(g - B @ Ud)).max() / (abs(B) @ np.abs(Ud) + np.abs(g)).max()))
            if N is not None:
                out['ref_exact_cut'] = exact_cut_res(md, N, phi, Ud)
            if phi is not None and not noref_face and not svdref:       # the same problem solved from the piece rows: how far apart
                U2 = reference(md, Bq, gq, F)[0]
                e = U2 - Ud
                out['ref_gap'] = float(np.sqrt(abs(e @ (K @ e)) / (Ud @ (K @ Ud))))
        except Exception as ex:
            out['ref_error'] = type(ex).__name__
            Ud = None
    for a in arms:
        try:
            if a[:2] == 'pf' and phi is None:
                continue
            if a == 'cut':
                if len(md.pieces) != n * n or len(md.act) != 2 * (2 * n - 1)**2 or len(hang):
                    out['arms'][a] = dict(error='not applicable')
                    continue
                m2d.assemble = lambda n_, w_: (m2d.Mesh(n), K.toarray(), B, md.sc, [(e[0], e[1]) for e in md.edges])
                sv = m2d.Solver(n, None)
                m = sv.maps()
                H, U = loop(K, B, g, F, m.start(g), lambda rr: m.pj(m.treeT(rr)), m.cycle, Ud, md.pj, limit)
                o = summary(H)
                if N is not None:
                    o['exact_cut'] = exact_cut_res(md, N, phi, U)
                o.update(UKU=float(U @ (K @ U)), short=int(sv.stat['short']), amp=float(sv.stat['amp']))
            else:
                kind, r = a[:2], float(a[2:]) if a[:2] in ('pg', 'pl', 'pf', 'ps', 'pt') else 1e2
                sg = 1.0 if a == 'turn' else -1.0
                pg = PG(md, r, np.float32 if kind in ('ps', 'pt') else np.float64)
                kind = {'ps': 'pg', 'pt': 'pf'}.get(kind, kind)
                if kind == 'pf':
                    Bc, gc, rm, pjc = Bh, gh, RowMap(Bh, md.mi), (lambda v: v)
                elif kind == 'pl':
                    Bc, gc, pjc = B, g, md.pj
                    rm = GraphMap(md)
                else:
                    Bc, gc, rm, pjc = Bq, gq, RowMap(Bq, md.mi), (lambda v: v)
                U0 = rm.lift(gc)
                U0 = U0 + rm.lift(pjc(gc - Bc @ U0))
                cyc = lambda rr: (lambda z: z + sg * rm.lift(pjc(Bc @ z)))(pg.cycle(rr))
                H, U = loop(K, Bc, gc, F, U0, rm.liftT, cyc, Ud, pjc, limit)
                o = summary(H)
                if N is not None:
                    o['exact_cut'] = exact_cut_res(md, N, phi, U)
                if sym:                                  # the whole preconditioner as a matrix: symmetry, sign on the rows' kernel
                    Pm = np.array([cyc(rv - Bc.T @ rm.liftT(rv)) for rv in np.eye(nd)]).T
                    Zk = RowMap(Bq, md.mi).null()
                    A = Zk.T @ Pm @ Zk
                    As = (A + A.T) / 2
                    ev = np.linalg.eigvalsh(As)
                    Kz = Zk.T @ (K @ Zk)
                    Lk = np.linalg.cholesky(Kz)
                    ge = np.linalg.eigvalsh(Lk.T @ As @ Lk)
                    o.update(asym=float(np.abs(A - A.T).max() / np.abs(A).max()), pmin=float(ev[0] / ev[-1]), spec_lo=float(ge[0]), spec_hi=float(ge[-1]),
                             leak=float(np.abs(Bq @ Pm).max() / np.abs(Pm).max()))
                o.update(UKU=float(U @ (K @ U)), least=rm.least, patch_cond=pg.cond,
                         rows_pieces_end=float(np.abs(md.pj(g - B @ U)).max() / (abs(B) @ np.abs(U) + np.abs(g)).max()))
                if kind == 'pf':
                    o['cut_len'] = int(np.abs(N).sum(1).max())
        except (np.linalg.LinAlgError, AssertionError, FloatingPointError, ValueError, RuntimeError) as ex:
            o = dict(error=type(ex).__name__ + ': ' + str(ex)[:50])
        out['arms'][a] = o
    return out


def main(mode, outf, a=0, b=0):
    recs = []

    def add(name, *args, **kw):
        recs.append(dict(case=name, **case(*args, **kw)))
        r = recs[-1]
        print(name, 'ref', '%.0e %.0e gap %.0e' % (r.get('ref_rows', -1), r.get('ref_grad', -1), r.get('ref_gap', -1)), 'sets', r['sets'],
              {k: (v.get('steps'), '%.0e' % v['rows_worst'], '%.0e' % v.get('err_end', -1), '%.0e' % v.get('least', -1), '%.0e' % v.get('exact_cut', -1)) if 'error' not in v else v['error']
               for k, v in r['arms'].items()}, flush=True)
    n = 8
    main_arms = ['cut', 'pg1e2', 'pf1e2']
    if mode == 'tiny':
        add('full', n, allfull(n), 1, main_arms + ['pl1e2'])
        add('throat_1e-3', n, throat(n, 1e-3), 1, main_arms)
        add('rand_n16', 16, rand_pose(16, 9200), 1, ['pl1e2', 'pg1e2'])
        add('rand_n32', 32, rand_pose(32, 9200), 1, ['pl1e2'], ref=False)
    elif mode == 'one':
        add('full', n, allfull(n), 1, main_arms + ['pl1e2', 'turn'])
        add('full_fullK', n, allfull(n), 1, main_arms, energy='full')
        add('rand_0', n, rand_pose(n, 0), 1, main_arms)
        add('throat_1e-3', n, throat(n, 1e-3), 1, main_arms)
        add('pockets4', n, pockets(n, 4), 1, ['pg1e2', 'pl1e2', 'pf1e2'])
    elif mode == 'poses':                                # the 200 fresh poses
        for s in range(a, b):
            add('rand_%d' % s, n, rand_pose(n, 7000 + s, pe=0.03 if s % 4 == 3 else 0.0, two=s % 2 == 1), s, main_arms + (['pl1e2'] if s % 5 == 0 else []))
    elif mode == 'ctrl':
        for s in range(20):
            add('rand_%d' % s, n, rand_pose(n, 7000 + s), s, ['pg1e2', 'turn'])
    elif mode == 'poses_fullK':
        for s in range(a, b):
            add('randF_%d' % s, n, rand_pose(n, 7000 + s), s, main_arms, energy='full')
    elif mode == 'rank':                                 # attack 1: dependent where counting says not
        ar = ['pg1e2', 'pl1e2', 'pf1e2']
        for en in ('full', 'cut'):
            for d in ('face', 'free'):
                for k in (2, 3, 4, 5):
                    add('pockets%d_%s_%s' % (k, en, d), n, pockets(n, k), 1, ar, energy=en, data=d, svdref=True)
                for k in (1, 2, 3):
                    add('wallpockets%d_%s_%s' % (k, en, d), n, pockets(n, k, wall=True), 1, ar, energy=en, data=d, svdref=True)
                for k1, k2 in ((1, 1), (1, 2), (2, 2), (3, 1)):
                    bx, hg = hangpose(n, k1, k2)
                    add('hang%d%d_%s_%s' % (k1, k2, en, d), n, bx, 1, ar, energy=en, data=d, hang=hg, svdref=True)
                add('plant_%s_%s' % (en, d), n, allfull(n), 1, ar[:2], energy=en, data=d, plant=(27, 28), svdref=True)
                add('noplant_%s_%s' % (en, d), n, allfull(n), 1, ar[:2], energy=en, data=d)
        for e in (30, 60, 100, 110, 120, 200):           # a throat whose flux numbers underflow: joined by the count, not in the numbers
            add('throat_1e-%d' % e, n, throat(n, 10.0**-e, a=0.0), 1, ar, energy='full', svdref=True)
        add('throat_0', n, throat(n, 0.0, a=0.0), 1, ar, energy='full', svdref=True)
    elif mode == 'throat':                               # the way out: data by face
        for en in ('full', 'cut'):
            for eps in (0.3, 0.1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8):
                add('throat_%g_%s' % (eps, en), n, throat(n, eps), 1, main_arms + ['pg1e4'], energy=en)
            for eps in (1e-2, 1e-4, 1e-6):
                add('throatflat_%g_%s' % (eps, en), n, throat(n, eps), 1, main_arms, energy=en, flat=True)
                bx = throat(n, eps)
                bx[3, 5], bx[4, 5] = [(0.0, 1.0, 0.0, 0.6 + eps / 3)], [(0.0, 1.0, 0.6, 1.0)]
                add('throat2_%g_%s' % (eps, en), n, bx, 1, main_arms, energy=en)
    elif mode == 'sym':
        ar = ['pg1e2', 'pf1e2', 'pl1e2', 'pg1e8', 'ps1e2']
        add('full', n, allfull(n), 1, ar, sym=True)
        add('rand_7001', n, rand_pose(n, 7001), 1, ar, sym=True)
        add('rand_7004', n, rand_pose(n, 7004, two=False), 4, ar, sym=True)
        add('throat_1e-2', n, throat(n, 1e-2), 1, ar, sym=True)
        add('throat_1e-4', n, throat(n, 1e-4), 1, ar, sym=True)
        add('film_1e-2', n, film(n, 1e-2, 2, 6), 1, ar, sym=True)
        add('birth_1e-10', n, birth(n, 1e-10, 1e-3), 1, ar, sym=True)
    elif mode == 'sym2':                                 # the put-back's amplification against film thickness
        for t in (0.3, 0.1, 0.03, 0.01, 0.003):
            add('film_%g' % t, n, film(n, t, 2, 6), 1, ['pg1e2', 'pf1e2'], sym=True)
        for eps in (0.1, 1e-3):
            add('throat_%g' % eps, n, throat(n, eps), 1, ['pg1e2', 'pf1e2'], sym=True, energy='full')
    elif mode == 'single':                               # patch factors in single precision
        for s in range(a, b):
            add('rand_%d' % s, n, rand_pose(n, 7000 + s, two=s % 2 == 1), s, ['pg1e2', 'ps1e2', 'pt1e2', 'ps1e4'])
    elif mode == 'thin':                                 # thinner throats: where the loud window ends
        for e in (4.5, 5, 5.5, 6, 7, 9, 10, 12, 14, 16, 20):
            add('throat_1e-%g' % e, n, throat(n, 10.0**-e), 1, main_arms + ['pl1e2'], energy='full')
        for e in (2, 3, 4, 5, 6, 8):                     # no flux asked through the throat and zero row data
            add('throatz_1e-%d' % e, n, throat(n, 10.0**-e), 1, main_arms, energy='full', data='zero')
    elif mode == 'birth':
        for en in ('full', 'cut'):
            for rho in (1.0, 1e-3):
                for e in (2, 4, 6, 8, 10, 12):
                    add('birth_1e-%d_%g_%s' % (e, rho, en), n, birth(n, 10.0**-e, rho), 1, main_arms, energy=en)
    elif mode == 'film':                                 # attack 3: patch solves at thin films through a body
        for t in (0.3, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14):
            for r in ('1e0', '1e2', '1e4', '1e6', '1e8'):
                add('film_%g_r%s' % (t, r), n, film(n, t, 2, 6), 1, ['pg' + r, 'pf' + r])
    elif mode == 'rscan':                                # attack 2 at 8 cells, with the reference
        rs = ['pg1e0', 'pg1e1', 'pg1e2', 'pg1e3', 'pg1e4', 'pg1e6', 'pg1e8', 'pg0']
        for s in range(a, b):
            add('rand_%d' % s, n, rand_pose(n, 9000 + s, two=s % 2 == 1), s, rs + ['cut'])
        if a == 0:
            for sg in (1e2, 1e4, 1e6):
                add('full_sigma%g' % sg, n, allfull(n), 1, rs + ['cut'], sigma=sg)
                add('rand_sigma%g' % sg, n, rand_pose(n, 9100, two=False), 1, rs + ['cut'], sigma=sg)
    elif mode == 'levels':                               # attacks 2 and 5: depth, the mass term, long films; no reference
        nn, fam = a, b
        rs = ['pl1e0', 'pl1e2', 'pl1e4', 'pl1e6', 'pl1e8']
        if fam == 0:
            add('full_n%d' % nn, nn, allfull(nn), 1, rs, ref=False, limit=60)
            add('rand_n%d' % nn, nn, rand_pose(nn, 9200), 1, rs, ref=False, limit=60)
        elif fam in (1, 3):
            sg = 1e2 if fam == 1 else 1e5
            add('full_n%d_sigma%g' % (nn, sg), nn, allfull(nn), 1, rs, ref=False, sigma=sg, limit=60)
            add('rand_n%d_sigma%g' % (nn, sg), nn, rand_pose(nn, 9200), 1, rs, ref=False, sigma=sg, limit=60)
        elif fam == 2:
            for t in (1e-1, 1e-3):
                add('film_n%d_t%g' % (nn, t), nn, film(nn, t, nn // 8, nn - nn // 8), 1, rs, ref=False, limit=60)
    json.dump(recs, open(outf, 'w'), indent=0)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
