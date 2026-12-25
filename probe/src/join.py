"""join.py OUTDIR CASE [--arms tree,local,...] [--limit 60] [--bytes] [--plants] : one system, the block loop in several arms, every step's true error.
arms: tree  = the unchanged storage, start, read and loop                 local = the same loop on the store that keeps everything once
      graph = unchanged storage, start and read by the graph map          back  = unchanged storage and tree start; each correction put back by the graph map
      both  = graph start, read and put back, unchanged storage           all   = both, on the one store, with the honest stop
Readings of a step (relative, worst load): whole residual; rows; energy = root(r'Z + |D T(g - B U)|^2) / |D U|."""
import argparse, json, os, resource, sys, time
import numpy as np
import cases

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('case')
ap.add_argument('--arms', default='tree,local,graph,back,both,all')
ap.add_argument('--limit', type=int, default=60)
ap.add_argument('--bytes', action='store_true')
ap.add_argument('--plants', action='store_true')
ap.add_argument('--tail', default='')
a = ap.parse_args() if __name__ == '__main__' else None
if a:
    os.environ['BODY_R'] = str(cases.radius(a.case))
import scipy.sparse as sp
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, RAUG
from slots import Slots, Plain
from gmap import Graph, ByRows, Tree, Settled
import graph as whole_rows

nr = lambda x: np.linalg.norm(x, axis=0)
ARMS = dict(tree=(0, 0, 0), local=(1, 0, 0), graph=(0, 1, 0), back=(0, 0, 1), both=(0, 1, 1), all=(1, 1, 1), up=(1, 1, 1))       # one store, graph start and read, put back
TOL, ROWS = 1e-8, 1e-10


def loop(S, start, read, pj, back=None, lean=False, limit=60, flat=None, lift=None, truth=None, spy=None, U=None, past=3, final=1e-10, mend=False):
    """block CG with one old block. back: Z <- Z - T(B Z) before Z is made conjugate. lift: the map that turns rows left into energy (measured beside, or part of the stop).
    Runs on `past` steps after all three readings are met (whole under `final` at the latest), so that nothing after a stop stays unseen."""
    F, G = S.F, S.G
    fn = np.sqrt(((F + RAUG * S.BTx(G))**2).sum(0) + (G**2).sum(0))
    gn = nr(G)
    U = start(G) if U is None else U
    Q = KQ = None
    H, hit, why = [], None, 'limit'
    for k in range(limit + 1):
        if mend and k:
            U = U + back(pj(G - S.Bx(U)))                              # the field's own rows put back too
        DU = S.Dx(U)
        un = nr(DU)
        E = -F.T @ U
        E = S.D0 + E + E.T + DU.T @ DU
        h = dict(E=E)
        if truth is not None:
            h['err'] = nr(truth['Dx'](U) - truth['DU']) / truth['size']
        rr = F - S.Dty(DU)
        del DU
        p = pj(read(rr))
        rr = rr - S.BTx(p)
        gB = G - S.Bx(U)
        gq = pj(gB)
        q = rr - S.BTx(pj(p) - p) + RAUG * S.BTx(gB)
        h.update(whole=float((np.sqrt((q**2).sum(0) + (gq**2).sum(0)) / fn).max()), rows=float((nr(gq) / gn).max()))
        del q, gB
        H.append(h)
        if not np.isfinite(h['whole']):
            why = 'broke'
            break
        if spy is not None and k == 1:
            spy(dict(U=U, rr=rr, p=p, Q=Q, KQ=KQ, fn=fn, E=E))
        Z = S.cycle(rr)
        zr = pj(S.Bx(Z))
        h['cycle_rows'] = float((nr(zr) / gn).max())                   # rows one correction loses, before it is put back
        if back is not None:
            Z = Z - back(zr)
            h['back_rows'] = float((nr(pj(S.Bx(Z))) / gn).max()) if truth is not None else None      # measured only
        del zr
        h['rz'] = np.sqrt(np.maximum((rr * Z).sum(0), 0)) / un
        h['lift'] = nr(S.Dx(lift(gq))) / un if lift is not None else 0 * un
        h['energy'] = float(np.hypot(h['rz'], h['lift']).max())
        if hit is None and h['whole'] < TOL and h['rows'] < ROWS and h['energy'] < TOL:
            hit, why = k, 'stopped'
        if k == limit or (hit is not None and k >= hit + past) or h['whole'] < final and h['energy'] < final:
            break
        if flat and hit is None and k - int(np.argmin([x['whole'] for x in H])) >= flat:
            why = 'flat'
            break
        if lean and Q is not None:
            for _ in range(2):
                Z = Z - Q @ (KQ.T @ Z)
        DZ = S.Dx(Z)
        if Q is not None and not lean:
            for _ in range(2):
                c = KQ.T @ DZ
                Z = Z - Q @ c
                DZ = DZ - KQ @ c
        s = nr(DZ)
        try:
            KQ, r = np.linalg.qr(DZ / s)                               # KQ holds D Q; lean: turned into K Q, as long as the unknowns
            Q = np.linalg.solve(r.T, (Z / s).T).T
        except np.linalg.LinAlgError:
            why = 'broke'
            break
        del Z, DZ
        if lean:
            KQ = S.Dty(KQ)
        c = Q.T @ rr
        h['step'] = nr(c) / un
        U = U + Q @ c
    return U, H, hit, why


def reference(dc, S, l, pj, D0):
    import corr, ref
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)])
    j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n))
    D.eliminate_zeros()
    C = corr.Corr(D, S.B, l)
    Y = ref.System(D, S.B, dc.F, dc.G, D0, dc.one)
    U, P, h = Y.refine(C, 25)
    C.free()
    return U.f(), dict(ru=h[-1]['ru'], rp=h[-1]['rp'], last_change=h[-1]['dE'], rounds=len(h) - 1, last_step=h[-2].get('step')), np.array(h[-1]['D'])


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


def kept(S, g, loc):
    """everything the one store, the graph map and the loop hold at the second cycle, by part; g None: with the tree"""
    seen, hold, o = set(), [], {}
    put = lambda k, x: o.__setitem__(k, walk(x, seen, hold))
    put('loop blocks', loc)
    put('loads', [S.F, S.G, S.D0, S.one])
    put('roots', S.roots), put('function lists', S.cols), put('rows', [S.rowid, S.rowblk])
    put('patches', [[q[2] for q in v.patches] for v in S.lv] + [S.last]), put('patch lists', [[(q[0], q[1]) for q in v.patches] for v in S.lv])
    put('transfers', [[m[3] for m in v.M] + [v.P2] for v in S.lv]), put('tree', [[m[4:] for m in v.M] for v in S.lv] + [S.T0])
    put('level lists', [S.lv, S.pos, S.mark, S.last_slots, S.last_rows])
    if g is not None:
        put('graph', [v for k, v in vars(g).items() if k != 'S'])
        o['graph'][0] += g.factor_bytes()
    put('left over', S)
    return dict(kinds=o, arrays=sum(x[0] for x in o.values()), objects=sum(x[1] for x in o.values()))


def kept_plain(sv, S, F, G):
    """every array alive at the second cycle of the unchanged loop, each once, by part; what only its report needs is apart"""
    dc, seen, hold, o, calls = sv.dc, set(), [], {}, [0]
    put = lambda k, x: o.__setitem__(k, walk(x, seen, hold))
    frozen = sv.cycle

    def spy(b, i=0):
        if i == 0:
            calls[0] += 1
            if calls[0] == 2:
                f = dict(sys._getframe(1).f_locals)
                for q in ('H', 'S', 'sv', 'log'):
                    f.pop(q, None)
                l0 = sv.lv[0]
                put('roots', [l.D for l in sv.lv]), put('function lists', [l.cols for l in sv.lv]), put('rows', [[l.G for l in sv.lv], S.BT])
                put('loads', [dc.F, dc.G, dc.D0, dc.one, dc.diag])
                put('patches', [[q[1] for q in p] for p in sv.patch]), put('patch lists', [[(q[0], q[2]) for q in p] for p in sv.patch])
                put('transfers', sv.P), put('tree', [sv.Tt, sv.T0, sv.R]), put('report', [S.aD, S.aB, S.aBT]), put('loop blocks', f)
        return frozen(b, i)
    sv.cycle = spy
    block_cg(S, F, G, limit=2, keep=False)
    del sv.cycle
    return dict(kinds=o, arrays=sum(x[0] for k, x in o.items() if k != 'report'), objects=sum(x[1] for k, x in o.items() if k != 'report'))


def plain_ops(S):
    """numbers used in one step of the unchanged loop, one column"""
    sv = S.sv
    lv = sv.lv
    dn = [int(sum(D.size for D in l.D)) for l in lv]
    cyc = 2 * int(sv.patch[-1][0][1].size)
    for i, l in enumerate(lv[:-1]):
        cyc += 4 * sum(int(l.D[c].shape[0]) * len(lc) for C, Y, q in sv.patch[i] for c, lc, _ in q) + 4 * sum(Y.size for _, Y, _ in sv.patch[i]) + 2 * dn[i] + 2 * int(sv.P[i].nnz)
    tree = 2 * sum(int(T.nnz) for T in sv.Tt) + sum(int(P.nnz) for P in sv.P) + int(sv.T0.size) + sum(int(R.nnz) for R in sv.R) + sum(int(l.G.nnz) for l in lv[:-1])
    return dict(cycle=cyc, tree_read=tree, system=3 * dn[0] + int(S.B.nnz), leaf_product=dn[0], rows=int(S.B.nnz))


def slot_ops(S):
    o = S.ops()
    size = sum(R.a.size for R in S.roots[:S.nl])
    rows = sum(b.size for b in S.rowblk[:S.nl])
    tree = sum(b['tree_transpose'] for b in o['by_level']) + S.T0.size
    return dict(cycle=o['step_one_column'] - tree - o['system'], tree_read=tree, system=o['system'], leaf_product=size, rows=rows)


def no_tree(S):
    """the graph map does all the tree did: its tables and the rows of merged cells are let go"""
    for v in S.lv:
        v.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in v.M]
    S.T0 = S.last_rows = None
    S.rowid = None
    S.rowblk = S.rowblk[:S.nl]


def plants(S, g, st, U, truth, out, n=8):
    """a leaf's mean row lost at a converged field, sized to a true error of 1e-7: do the readings see it? and the loop started from it, the put-back unchanged (it must never stop)."""
    one = np.zeros(g.nl)
    one[:] = g.O
    held = np.setdiff1d(np.arange(g.nl), g.keep)
    c = np.setdiff1d(np.argsort(one)[:n + 1], held)[:n].tolist()
    c += np.random.default_rng(5).choice(np.setdiff1d(g.keep, c), n, replace=False).tolist()
    un, res = nr(S.Dx(U)), []
    for i in c:
        A = held[g.set[held] == g.set[i]][0]
        d = np.zeros((4 * g.nl, 1))
        d[4 * i], d[4 * A] = 1, -one[i] / one[A]
        u = st.T(d)
        V = U + u * (1e-7 * un / nr(S.Dx(u)))
        _, H, _, _ = loop(S, None, st.read, g.pj, st.T, True, 0, lift=st.T, truth=truth, U=V)
        h = H[0]
        res.append(dict(leaf=int(i), one=float(one[i]), true=float(h['err'].max()), whole=h['whole'], rows=h['rows'], energy=h['energy']))
    go = []
    for i in (c[0], c[n]):
        A = held[g.set[held] == g.set[i]][0]
        d = np.zeros((4 * g.nl, 1))
        d[4 * i], d[4 * A] = 1, -one[i] / one[A]
        u = st.T(d)
        _, H, hit, why = loop(S, None, st.read, g.pj, st.T, True, 25, lift=st.T, truth=truth, U=st.T(S.G) + u * (1e-7 * un / nr(S.Dx(u))))
        go.append(dict(leaf=int(i), stop=hit, H=H))
    skip = {}
    for K in sorted({S.lv[0].K, 1, 0}):                                # one level's sweeps left out: does the stop tell?
        S.skip = K
        _, H, hit, why = loop(S, st.T, st.read, g.pj, st.T, True, 40, lift=st.T, truth=truth)
        S.skip = None
        skip[str(K)] = dict(stop=hit, why=why, H=H)
    out['plants'] = dict(converged=res, loops=go, left_out=skip)


def main():
    t0 = time.time()
    rec = dict(case=a.case, limit=a.limit, cut=os.environ.get('CUT'))
    name = '%s/%s%s.json' % (a.out, a.case.replace(':', '_'), a.tail)

    def js(o):
        return ['%.4g' % x for x in o.ravel()] if isinstance(o, np.ndarray) else o.item()

    def write():
        rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        with open(name, 'w') as f:
            json.dump(rec, f, default=js)
    arms = a.arms.split(',')
    rig = cases.make(a.case)
    dc = Disc(rig)
    dc.assemble()
    lv = dc.leaves
    sh = [l.vol / l.h**3 for l in lv]
    rec.update(unknowns=dc.n, leaves=len(lv), L=rig.L, gap=float(rig.ecc), smallest_share=min(sh), inside=cases.inside(rig))
    sv = Solver(dc, lambda *x: None)
    y, P = Sys(sv), Plain(sv)
    rec['ops'] = dict(plain=plain_ops(y))
    rec['short'] = int(sum(x.get('short', 0) for x in sv.stats))
    if a.bytes:
        rec['bytes'] = dict(plain=kept_plain(sv, y, dc.F, dc.G))
    gs = whole_rows.Graph(dc, P.B)
    rec['graph'] = dict(sets=gs.nsets, least_pivot=float(gs.piv.min()), **gs.size())
    Sr = Settled(ByRows(gs), P.Bx, P.BTx)
    Uref, info, Dref = reference(dc, P, sv.lv[0], dc.pj, dc.D0)
    rec['reference'] = info
    rec['dragmat'] = Dref.tolist()
    truth = dict(Dx=P.Dx, DU=P.Dx(Uref))
    truth['size'] = nr(truth['DU'])
    rec['row_sum'] = float(abs(P.BTx(gs.O)).max())
    print('%s n %d leaves %d L %d inside %.1e ref %s  %.0f s' % (a.case, dc.n, len(lv), rig.L, rec['inside'], info, time.time() - t0), flush=True)
    S = g = None
    if 'local' in arms or 'all' in arms or 'up' in arms:
        db = Disc(rig)
        db.cf.update(dc.cf)
        db.assemble()
        g = Graph(db)
        S = Slots(db, 'long')
        g.attach(S)
        rec['ops']['store'] = slot_ops(S)
        rec['ops']['graph'] = g.touched()
        rec['graph'].update(store_nnz=g.nnz, store_pivot=g.least_pivot)
        # the two writings of the map, and the transpose
        w = g.pj(np.random.default_rng(3).standard_normal((4 * g.nl, 2)))
        f = np.random.default_rng(4).standard_normal((dc.n, 2)) * np.sqrt(dc.diag)[:, None]
        T, Tt = g.T(w), g.Tt(f)
        rec['graph'].update(twin_T=float((nr(P.Dx(T - gs.T(w))) / nr(P.Dx(T))).max()), twin_Tt=float((nr(g.pj(Tt - gs.Tt(f))) / nr(g.pj(Tt))).max()),
                            transpose=float((abs((T * f).sum(0) - (w * Tt).sum(0)) / (nr(T) * nr(f))).max()))
        del db
    rec['arms'] = {}
    keep = {}
    for arm in sorted(arms, key=lambda x: x in ('all', 'up')):                  # last: it lets the tree go
        one, gr, bk = ARMS[arm]
        X = S if one else P
        if arm in ('all', 'up'):
            no_tree(S)
        st = Settled(g, S.Bx, S.BTx) if arm in ('all', 'up') else Sr
        st.used = st.most = 0
        box, t1 = {}, time.time()
        spy = (lambda loc: box.update(kept(S, g if arm in ('all', 'up') else None, loc))) if one and a.bytes else None
        if arm == 'local':
            l_ = Settled(g, S.Bx, S.BTx)
        U, H, hit, why = loop(X, st.T if gr else X.start, st.read if gr else X.treeT, (st.M.pj if gr else X.pj), st.T if bk else None, bool(one), a.limit, None if arm in ('tree', 'all', 'up') else 15,
                              lift=l_.T if arm == 'local' else st.T, truth=truth, spy=spy, mend=arm == 'up')
        nD = np.linalg.norm(Dref)
        for h in H:
            h['drag'] = float(np.linalg.norm(h.pop('E') - Dref) / nD)
        o = rec['arms'][arm] = dict(stop=hit, why=why, steps8=next((k for k, h in enumerate(H) if h['whole'] < 1e-8), None), steps8r=next((k for k, h in enumerate(H) if h['whole'] < 1e-8 and h['rows'] < 1e-10), None),
                                    steps10=next((k for k, h in enumerate(H) if h['whole'] < 1e-10), None), run=len(H) - 1, map_uses=st.used, map_most=st.most, H=H)
        if box:
            rec['bytes'][arm] = box
        k = hit if hit is not None else len(H) - 1
        print('  %-5s stop %s %s, whole8 %s with rows %s; at %d: whole %.1e rows %.1e energy %.1e true %.1e drag %.1e; cycle rows %.1e; map %d most %d; %.0f s' % (
            arm, hit, why, o['steps8'], o['steps8r'], k, H[k]['whole'], H[k]['rows'], H[k].get('energy', 0), H[k]['err'].max(), H[k]['drag'], max(h.get('cycle_rows', 0) for h in H), st.used, st.most, time.time() - t1), flush=True)
        write()
    if a.plants:
        plants(S, g, st, U, truth, rec)
        for h in [h for q in rec['plants']['loops'] + list(rec['plants']['left_out'].values()) for h in q['H']]:
            h.pop('E')
        print('  plants', [(p['rows'] > ROWS, p['energy'] > TOL, '%.1e %.1e %.1e' % (p['true'], p['rows'], p['energy'])) for p in rec['plants']['converged']], [q['stop'] for q in rec['plants']['loops']], {k: q['stop'] for k, q in rec['plants']['left_out'].items()}, flush=True)
    if a.bytes:
        print('  bytes', {k: (v['arrays'], v['objects']) for k, v in rec['bytes'].items()}, flush=True)
    write()
    print('  done %.0f s, peak %.2f GiB' % (rec['seconds'], rec['peak'] / 2**30), flush=True)


if __name__ == '__main__':
    main()
