"""pair.py CFG POSE L OUT [h m]: the unchanged solver and the one with everything stored once, on the same rig: one cycle, the loop, bytes, work, controls.
POSE 100 + p, 200 + p: fresh pose p of the first and of the second set."""
import json, resource, sys, time
import numpy as np
import scipy.sparse as sp
import rigs
from disc import Disc
from levels import Solver
from loop import Sys
from steps import ops
from depth import live
from run import write
from slots import Slots, Plain, cg, Dense, FORM

FRESH = 40521


def make(cfg, p, L, h=1.0, m=3.0):
    if p < 100:
        return rigs.make(cfg, p, L, h, m)
    old = rigs.held
    rigs.held = lambda: old(12, FRESH + p // 200)
    try:
        return rigs.make(cfg, p % 100, L, h, m)
    finally:
        rigs.held = old


def walk(root, seen, hold):
    """bytes of arrays and of other objects reachable from root, each once"""
    box, st = [0, 0], [root]
    while st:
        o = st.pop()
        if isinstance(o, np.ndarray):
            while isinstance(o.base, np.ndarray):
                o = o.base
            if id(o) not in seen:
                seen.add(id(o)), hold.append(o)
                box[0] += o.nbytes
            continue
        if o is None or isinstance(o, (bool, str, int, float, type)) or type(o).__name__ in ('module', 'function', 'method') or id(o) in seen:
            continue
        seen.add(id(o)), hold.append(o)
        box[1] += sys.getsizeof(o)
        if sp.issparse(o):
            st += [o.data, o.indices, o.indptr]
        elif isinstance(o, dict):
            st += list(o.keys()) + list(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            st += list(o)
        else:
            if hasattr(o, '__dict__'):
                st.append(vars(o))
            for t in type(o).__mro__:
                sl = getattr(t, '__slots__', ())
                st += [getattr(o, k, None) for k in ((sl,) if isinstance(sl, str) else sl)]
    return box


def kept(S, loc):
    """everything the slot solver and its loop hold at the second cycle call, by kind"""
    seen, hold = set(), []
    kinds = {}
    put = lambda k, o: kinds.__setitem__(k, walk(o, seen, hold))
    put('loop blocks', loc)
    put('loads', [S.F, S.G, S.D0, S.one])
    put('roots: leaves', S.roots[:S.nl]), put('roots: merged cells', S.roots[S.nl:])
    put('function lists', S.cols), put('row blocks', [S.rowid, S.rowblk])
    put('patches', [[q[2] for q in v.patches] for v in S.lv] + [S.last])
    put('patch lists', [[(q[0], q[1]) for q in v.patches] for v in S.lv])
    put('transfers', [[m[3] for m in v.M] + [v.P2] for v in S.lv])
    put('tree', [[m[4:] for m in v.M] for v in S.lv] + [S.T0])
    put('level lists', [S.lv, S.pos, S.mark, S.last_slots, S.last_rows])
    put('left over', S)
    return dict(kinds=kinds, arrays=sum(k[0] for k in kinds.values()), objects=sum(k[1] for k in kinds.values()))


def rel(P, x, y):
    d = x - y
    return [float((np.linalg.norm(d, axis=0) / np.linalg.norm(x, axis=0)).max()),
            float((np.linalg.norm(P.Dx(d), axis=0) / np.linalg.norm(P.Dx(x), axis=0)).max())]


def loads(P, dc_diag, seed):
    """six random residuals: two white, two white times the root of the diagonal, two projected K z."""
    r = np.random.default_rng(seed)
    z = r.standard_normal((P.n, 6))
    q = np.sqrt(dc_diag)[:, None]
    f = P.Dty(P.Dx(z[:, 4:] / q))
    return np.concatenate([z[:, :2], z[:, 2:4] * q, f - P.BTx(P.pj(P.treeT(f)))], 1)


class LongZeros:
    """numpy, but new arrays of zeros are long doubles"""

    def __getattr__(s, k):
        return getattr(np, k)

    def zeros(s, shape, dtype=np.longdouble, **k):
        return np.zeros(shape, dtype, **k)


def reordered(sv, b):
    """the unchanged cycle, every patch reading and writing its cells in the reverse order: the same map, its sums in another order"""
    old = sv.patch
    sv.patch = [[(C, Y, parts[::-1]) for C, Y, parts in q] for q in old]
    try:
        return sv.cycle(b)
    finally:
        sv.patch = old


class Reordered(Plain):
    """the unchanged solver, its patches' cells in the reverse order"""

    def __init__(s, sv):
        super().__init__(sv)
        s.cycle = lambda b: reordered(sv, b)


def long_double(P, sv, cfg, p, L, h, m, diag):
    """both cycles in long doubles on the same stored doubles (roots not refactored, the unchanged code's Y in both): the algebra alone"""
    import levels, slots
    d = Disc(make(cfg, p, L, h, m))
    d.cf.update(sv.dc.cf)
    d.assemble()
    S = Slots(d, 'full', same=True)
    theirs = [q for pt in sv.patch[:-1] for q in pt]
    j = 0
    diff = dict(transfers=0.0, merged_roots=0.0, unmerged_copies_refactored=0)
    inv = np.full(S.ns, -1)
    for i, v in enumerate(S.lv):
        v.patches = [(C, cs, FORM['full'](theirs[j + q][1])) for q, (C, cs, _) in enumerate(v.patches)]
        j += len(v.patches)
        # the same numbers in the transfers and merged roots as the unchanged code holds
        (sf, _), (sc, ids) = S.maps[i], S.maps[i + 1]
        fine, coarse = inv.copy(), inv.copy()
        fine[sf], coarse[sc] = np.arange(len(sf)), np.arange(len(sc))
        at = {c: q for q, c in enumerate(ids)}
        new, Pm = {m[0] for m in v.M}, sv.P[i]
        for e, _, C, B, T, *_ in v.M:
            if T is not None:
                q = Pm[fine[C]][:, coarse[S.cols[e]]].toarray()
                diff['transfers'] = max(diff['transfers'], float(np.abs(q - B).max() / np.abs(q).max()))
                B[...] = q
            D, c = sv.lv[i + 1].D[at[e]], sv.lv[i + 1].cols[at[e]]
            D = D[:, np.argsort(c)][:, np.searchsorted(np.sort(c), coarse[S.cols[e]])]
            if S.roots[e] is not None:
                K0, K1 = D.T @ D, S.roots[e].full()
                diff['merged_roots'] = max(diff['merged_roots'], float(np.abs(K0 - K1.T @ K1).max() / np.abs(K0).max()))
                S.roots[e] = Dense(D)
        v.P2 = Pm[fine[v.A2]][:, coarse[v.J2]].tocsr()
        # an unmerged cell whose copy the unchanged code factored again on this level: same energy, other numbers
        for c, q in at.items():
            if c not in new:
                diff['unmerged_copies_refactored'] += len(sv.lv[i + 1].D[q]) != S.roots[c].m
    S.last = FORM['full'](sv.patch[-1][0][1])
    b = loads(P, diag, 900)[:, [0, 2, 4]].astype(np.longdouble)
    old = levels.np, slots.np
    res = dict(double=rel(P, P.cycle(b.astype(float)), S.cycle(b.astype(float))))
    levels.np = slots.np = LongZeros()
    try:
        x, y = sv.cycle(b), S.cycle(b)
    finally:
        levels.np, slots.np = old
    # planted: one stored block off by 1e-6, both sides of the comparison in long doubles
    r = np.random.default_rng(6)
    shared = sorted(set.intersection(set(S.lv[0].T.tolist()), set(range(len(S.roots)))) if len(S.lv) < 2 else {c for i, v in enumerate(S.lv) for c in v.T.tolist() if any(c in w.T for w in S.lv[i + 1:])})
    tr = [m[3] for v in S.lv for m in v.M if m[4] is not None]
    pt = [q[2].a for v in S.lv for q in v.patches]
    dl = lambda x, y: float((np.linalg.norm(x - y, axis=0) / np.linalg.norm(x, axis=0)).max())
    planted = []
    levels.np = slots.np = LongZeros()
    try:
        for kind, arrs in (('root', [S.roots[c].a for c in r.permutation(shared)[:4]]), ('patch', [pt[i] for i in r.permutation(len(pt))[:4]]), ('transfer', [tr[i] for i in r.permutation(len(tr))[:4]])):
            for a in arrs:
                keep = a.copy()
                a *= 1 + 1e-6
                planted.append((kind, dl(x, S.cycle(b))))
                a[...] = keep
    finally:
        levels.np, slots.np = old
    res['planted'] = planted
    f = lambda z: np.asarray(z, float)
    e = lambda z: np.linalg.norm(P.Dx(f(z)), axis=0)
    res.update(long=[float((np.linalg.norm(f(x - y), axis=0) / np.linalg.norm(f(x), axis=0)).max()), float((e(x - y) / e(x)).max())], dtype=str(y.dtype), roots_kept_dense=S.refactored)
    z = P.cycle(b.astype(float))
    res['numbers_differed_before'] = diff
    res['double_rounding_of_unchanged'] = [float((np.linalg.norm(f(x - z), axis=0) / np.linalg.norm(f(x), axis=0)).max()), float((e(x - z) / e(x)).max())]
    return res


def main(cfg, p, L, out, h=1.0, m=3.0, controls=0, form='echelon'):
    t0 = time.time()
    dc = Disc(make(cfg, p, L, h, m))
    dc.assemble()
    diag = dc.diag
    sv = Solver(dc, lambda *a: None)
    P, Sy = Plain(sv), Sys(sv)
    rec = dict(form=form, cfg=cfg, pose=p, L=L, h=h, m=m, unknowns=dc.n, pieces=len(dc.leaves), pieces_by_level=[sum(l.k == k for l in dc.leaves) for k in range(L + 1)], plain_ops=ops(Sy))
    v = live(Sy, dc.F, dc.G)
    rec['plain_live'] = {k: v[k] for k in ('kinds', 'kept', 'system', 'method', 'report', 'left_over')}
    rec['plain_smallest_kept'] = min(x['smallest_kept'] for x in sv.stats if 'patches' in x)
    db = Disc(make(cfg, p, L, h, m))
    db.cf.update(dc.cf)                                            # one basis of the own functions in both (a null space has no unique one)
    db.assemble()
    S = Slots(db, form)
    del db
    print(cfg, p, L, dc.n, 'built', round(time.time() - t0), flush=True)
    rec.update(slot_ops=S.ops(), slot_stats=S.stats, refactored=S.refactored, cells_stored=sum(r is not None for r in S.roots), slots=S.ns)
    # one cycle and the two tree maps
    rec['cycle'], rec['floor'], rec['floor_order'], rec['forms'], rec['tree'] = [], [], [], {}, []
    theirs = [q for pt in sv.patch[:-1] for q in pt]
    mine = [(v, i) for v in S.lv for i in range(len(v.patches))]
    rec['same_patches'] = len(theirs) == len(mine) and all(len(theirs[j][0]) == len(v.patches[i][0]) for j, (v, i) in enumerate(mine))
    B = [loads(P, diag, 900 + s) for s in range(3)]
    X = []
    for s, b in enumerate(B):
        x = P.cycle(b)
        X.append(x)
        y = S.cycle(b)
        rec['cycle'].append([rel(P, x[:, c:c + 2], y[:, c:c + 2]) for c in (0, 2, 4)])
        z = P.cycle(b * (1 + 2.2e-16 * np.random.default_rng(s).standard_normal(b.shape)))
        rec['floor'].append([rel(P, x[:, c:c + 2], z[:, c:c + 2]) for c in (0, 2, 4)])
        z = reordered(sv, b)
        rec['floor_order'].append([rel(P, x[:, c:c + 2], z[:, c:c + 2]) for c in (0, 2, 4)])
        g = P.pj(np.random.default_rng(s).standard_normal((len(P.one), 2)))
        t = P.tree(g)
        u, w = P.treeT(b[:, :4]), S.treeT(b[:, :4])
        rec['tree'].append(rel(P, t, S.tree(g)) + [float((np.linalg.norm(u - w, axis=0) / np.linalg.norm(u, axis=0)).max())])
        rec['symmetry'] = float(np.abs(b.T @ y - y.T @ b).max() / np.abs(b.T @ y).max())
    print('cycle', rec['cycle'], '\nfloor', rec['floor'], '\norder', rec['floor_order'], '\ntree', rec['tree'], flush=True)
    # the same patches written three ways from the unchanged code's own Y
    own = [v.patches for v in S.lv]
    rec['patch_numbers'] = dict(Y=int(sum(Y.size for _, Y, _ in theirs)), product=int(sum(len(C) * (len(C) + 1) // 2 for C, _, _ in theirs)), echelon=int(sum(q[2].a.size for o in own for q in o)))
    for k in ('echelon', 'product', 'full') if form == 'echelon' else ():
        f, j = FORM[k], 0
        for v, o in zip(S.lv, own):
            v.patches = [(C, cs, f(theirs[j + i][1])) for i, (C, cs, _) in enumerate(o)]
            j += len(o)
        rec['forms'][k] = [[rel(P, X[s][:, c:c + 2], y[:, c:c + 2]) for c in (0, 2, 4)] for s in range(3) for y in [S.cycle(B[s])]]
    for v, o in zip(S.lv, own):
        v.patches = o
    print('forms', {k: float(np.max([[c[1] for c in s] for s in v])) for k, v in rec['forms'].items()}, flush=True)
    write(rec, out)
    if controls > 1:
        rec['long_double'] = long_double(P, sv, cfg, p, L, h, m, diag)
        print('long double', rec['long_double'], flush=True)
        write(rec, out)
    # the loop
    box = {}
    Hs = [cg(P)[2], cg(S, lean=True, spy=lambda loc: box.update(kept(S, loc)))[2]]
    Ho = cg(Reordered(sv))[2]
    rec['slot_live'], rec['scratch'] = box, S.scratch
    size = np.linalg.norm(Hs[0][-1]['E'])
    first = lambda H, t: next((k for k, x in enumerate(H) if x['whole'] < t), None)
    rec['steps8'], rec['steps10'] = [first(H, 1e-8) for H in Hs], [first(H, 1e-10) for H in Hs]
    rec['whole'], rec['rows'] = [[x['whole'] for x in H] for H in Hs], [[x['rows'] for x in H] for H in Hs]
    rec['drag_diff'] = [float(np.linalg.norm(a['E'] - b['E']) / size) for a, b in zip(*Hs)]
    rec['reordered'] = dict(steps8=first(Ho, 1e-8), steps10=first(Ho, 1e-10), whole=[x['whole'] for x in Ho], drag_diff=[float(np.linalg.norm(a['E'] - b['E']) / size) for a, b in zip(Hs[0], Ho)])
    k = rec['steps8'][0]
    rec['drag_diff_at_stop'] = rec['drag_diff'][min(k if k is not None else 45, len(rec['drag_diff']) - 1)]
    print('steps', rec['steps8'], rec['reordered']['steps8'], rec['steps10'], 'drag', rec['drag_diff_at_stop'], 'bytes', rec['plain_live']['kept'], box['arrays'], box['objects'], round(time.time() - t0), flush=True)
    write(rec, out)
    if controls:
        r = np.random.default_rng(5)
        used = [int((np.array([c in set(v.T.tolist()) for v in S.lv])).sum()) for c in range(len(S.roots))]
        shared = [c for c in range(len(S.roots)) if used[c] > 1]
        rec['shared_cells'], rec['planted'] = len(shared), []
        tr = [m for v in S.lv for m in v.M if m[3] is not None]
        pt = [q[2] for v in S.lv for q in v.patches]
        base = S.cycle(B[0])
        for kind, arrs in (('root', [S.roots[c].a for c in r.permutation(shared)[:16]]), ('patch', [pt[i].a for i in r.permutation(len(pt))[:8]]), ('transfer', [tr[i][3] for i in r.permutation(len(tr))[:8]])):
            for a in arrs:
                old = a.copy()
                a *= 1 + 1e-6
                d = S.cycle(B[0])
                a[...] = old
                rec['planted'].append([kind] + rel(P, X[0], d) + rel(P, base, d))
        rec['left_out'] = {}
        for K in sorted({L, 1, 0}):
            S.skip = K
            H = cg(S, lean=True)[2]
            S.skip = None
            rec['left_out'][str(K)] = dict(steps8=first(H, 1e-8), last=H[-1]['whole'], run=len(H) - 1)
        print('planted', min(x[1] for x in rec['planted']), 'left out', rec['left_out'], flush=True)
    rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write(rec, out)
    print('done', round(rec['seconds']), rec['peak'] / 2**30, flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], *map(float, a[5:7]), controls=int(a[7]) if len(a) > 7 else 0, form=a[8] if len(a) > 8 else 'echelon')
