"""judge.py OUT SPEC...: one scene through two forms of the solver, each against two direct solves of its own stored system that share nothing, and a test by the energy functional between any two answers that differ.
env: FORMS cell,face; LIMIT steps; REF=1: also the shifted reference of the earlier sweep; DEEP, FDEEP halvings of the cuts; TILT=1: bodies parallel to the lattice are drawn at a small angle instead"""
import copy, itertools, json, os, resource, sys, tempfile, time, traceback, types
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
import disc, scene, levels, block, two, own2, own3
LD = np.longdouble
nr = lambda x: np.sqrt((x**2).sum(0)).astype(float)
TMP = tempfile.mkdtemp()


class Leaf(disc.Leaf):
    """a leaf whose long point lists live on the disk"""
    __slots__ = ('_q', '__dict__')

    @property
    def q(s):
        return tuple(np.load(s._q)[c] for c in 'PW') if isinstance(s._q, str) else s._q

    @q.setter
    def q(s, v):
        if v is None:
            return
        if len(v[1]) > 3000:
            f = '%s/%d.npz' % (TMP, next(Leaf.no))
            np.savez(f, P=v[0], W=v[1])
            v = f
        s._q = v


Leaf.no = itertools.count()
disc.Leaf = Leaf
from gwdisc import WDisc


class Wet(WDisc):
    """the leaves of the first assembly, cut once"""

    def __init__(s, rig, d):
        s.old = d
        super().__init__(rig, 'wet')

    def find_leaves(s):
        s.leaves, s.drywet, s.leafid = [copy.copy(l) for l in s.old.leaves], s.old.drywet, s.old.leafid


def tree(ends, wt, nl):
    """rows as sums over the far side of each part of a spanning tree of the widest parts: a combination of leaf rows"""
    m = sp.coo_matrix((-wt, (ends[:, 0], ends[:, 1])), (nl, nl)).tocsr()
    m = cg.minimum_spanning_tree(sp.csr_matrix((m.data - 1e-300, m.indices, m.indptr), m.shape) if m.nnz else m)
    m = (m + m.T).tocsr()
    seen, r, c, k = np.zeros(nl, bool), [], [], 0
    for a in range(nl):
        if seen[a]:
            continue
        o, pr = cg.breadth_first_order(m, a, directed=False)
        seen[o] = True
        sub = {i: [i] for i in o.tolist()}
        for i in o[:0:-1].tolist():
            r += [k] * len(sub[i])
            c += sub[i]
            k += 1
            sub[pr[i]] += sub.pop(i)
    return sp.csr_matrix((np.ones(len(r)), (r, c)), (k, nl))


def quick(u1, p1, h1):
    """in the sweep the second solve runs only where the first is not settled by its own residuals"""
    if os.environ.get('QUICK') and max(h1['last'], h1['rows'], h1['ru']) < 1e-12:
        return u1, p1, dict(last=[h1['last']], rows=[h1['rows']], force=[h1['ru']], skipped=True)


def pick(o, u1, p1, h1, u2, p2, h2):
    """the direct answer whose last correction is smaller serves as the reading of the loop"""
    a = h1['last'] <= max(h2['last'])
    o['reading'] = 'first' if a else 'second'
    return (u1.astype(float), p1) if a else (u2.astype(float), p2)


def compare(o, D, C0, R, F, g, ans, sc, pbest):
    """all pairs of answers. ans: name -> (u, p or None). p is taken from the better direct solve where missing"""
    names = list(ans)
    V = {k: two.mul(D, ans[k][0].astype(LD)) for k in names}
    size = nr(V[names[0]])
    en = lambda a, b: (nr(V[a] - V[b]) / size)
    o['apart'] = {'%s-%s' % (a, b): en(a, b).tolist() for a, b in itertools.combinations(names, 2)}
    o['rows_left'] = {k: (nr(sc[:, None] * two.mul(R, (g - two.mul(C0, ans[k][0].astype(LD))))) / size).tolist() for k in names}
    o['functional'] = {}
    for a, b in itertools.combinations(names, 2):
        if en(a, b).max() > 1e-7:
            pa, pb = (ans[k][1] if ans[k][1] is not None else pbest for k in (a, b))
            o['functional']['%s-%s' % (a, b)] = two.functional(D, C0, F, g, ans[a][0], pa, ans[b][0], pb)


def line(o):
    s = lambda v: '%.1e' % max(v)
    print('   apart', {k: s(v) for k, v in o['apart'].items()}, 'rows', {k: s(v) for k, v in o['rows_left'].items()})
    for k, f in o['functional'].items():
        j = int(np.argmax(f['diff']))
        print('   functional', k, 'load', j, {q: float('%.4g' % f[q][j]) for q in f}, flush=True)


def cell(dc, o, limit, ref):
    """rows by cell: the build under attack"""
    from slots import Slots, Plain
    from gmap import Graph, ByRows, Settled
    import graph
    db = disc.Disc.__new__(disc.Disc)
    for k, v in vars(dc).items():
        setattr(db, k, [x.copy() if isinstance(x, np.ndarray) else x for x in v] if isinstance(v, list) and k in ('cols', 'D', 'B') else v)
    levels.KCUT = 1e-14
    sv = types.SimpleNamespace(dc=dc, lv=[levels.leaf_level(dc)])
    l = sv.lv[0]
    B = l.G.tocsr()
    gs = graph.Graph(dc, B)
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)])
    j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n))
    D.eliminate_zeros()
    F, G = dc.F, gs.pj(gs.pj(dc.G))
    o['net'] = float(abs(gs.O.T @ dc.G).max() / abs(dc.G).max())
    o['sets'] = np.bincount(gs.set).tolist()
    nl = len(dc.leaves)
    drop = 4 * np.setdiff1d(np.arange(nl), gs.keep)
    t = time.time()
    u1, V, E1, h1 = own2.solve(D, B, F, G, dc.D0, drop, np.repeat(np.arange(nl), np.diff(l.off)))
    o['first'] = dict({k: h1[k] for k in ('last', 'its', 'rows', 'ru')}, seconds=time.time() - t)
    p1 = np.zeros((4 * nl, F.shape[1]), LD)
    p1[h1['p'][0]] = h1['p'][1]
    e = np.array(dc.edges)
    Bm = B[::4]
    cap = np.asarray(Bm.multiply(Bm).multiply(1 / dc.diag).sum(1)).ravel()
    wt = np.array([dc.leaves[a].vol for a in range(nl)])
    M = tree(e, np.minimum(wt[e[:, 0]], wt[e[:, 1]]), nl)
    R0 = (M @ sp.diags(1 / dc.m00)).tocoo()                           # leaf rows undone of their scale: sums over a side
    rest = np.setdiff1d(np.arange(4 * nl), np.arange(0, 4 * nl, 4))
    R = sp.csr_matrix((np.concatenate([R0.data, np.ones(len(rest))]), (np.concatenate([R0.row, M.shape[0] + np.arange(len(rest))]), np.concatenate([4 * R0.col, rest]))), (M.shape[0] + len(rest), 4 * nl))
    t = time.time()
    u2, p2, h2 = quick(u1, p1, h1) or two.settled(D, B, R, F, G, np.repeat(np.arange(nl), np.diff(l.off)))
    o['second'] = dict(h2, seconds=time.time() - t)
    print('   direct', {k: '%.1e' % h1[k] for k in ('last', 'rows', 'ru')}, {k: '%.1e' % max(h2[k]) for k in ('last', 'rows', 'force')}, 'plain failed' if 'plain' in h2 else '', flush=True)
    best, pb = pick(o, u1, p1, h1, u2, p2, h2)
    truth = dict(Dx=lambda x: D @ x, DU=D @ best)
    truth['size'] = nr(truth['DU'])
    ans = dict(first=(u1, p1), second=(u2, p2))
    if ref:
        P = types.SimpleNamespace(B=B)
        for nm, sh in (('old', 1e-9), ('old_small_shift', 1e-13)):
            import corr
            if not hasattr(corr, 'C0'):
                corr.C0 = corr.Corr
            corr.Corr = lambda D_, B_, l_, sh=sh: corr.C0(D_, B_, l_, shift=sh)
            try:
                Ur, info, _ = block.reference(dc, P, l, dc.pj, dc.D0, gs.O)
                o[nm] = info
                ans[nm] = (Ur, None)
                print('   ', nm, info, flush=True)
            except Exception as x:
                o[nm] = str(x)[:200]
    g = Graph(db)
    S = Slots(db, 'long')
    g.attach(S)
    st = Settled(g, S.Bx, S.BTx)
    st.used = st.most = 0
    trD = lambda x: S.Dx(x)
    tr = dict(Dx=trD, DU=trD(best))
    tr['size'] = nr(tr['DU'])
    U, H, hit, why = block.loop(S, st.T, st.read, st.M.pj, st.T, True, limit, None, lift=st.T, truth=tr, mend=True)
    k = hit if hit is not None else len(H) - 1
    E2 = H[k].pop('E')
    for h in H:
        h.pop('E', 0)
    o['loop'] = dict(stop=hit, why=why, steps=len(H) - 1, err=nr(tr['Dx'](U) - tr['DU']).tolist() if 0 else H[k]['err'].tolist(), read={q: float(np.max(H[k].get(q, 9))) for q in ('whole', 'rows', 'energy')}, H=[[float('%.3g' % x) for x in (h['whole'], h['rows'], h.get('energy', 9), h['err'].max())] for h in H])
    ans['loop'] = (U, None)
    sc = 1 / np.sqrt(np.asarray((R @ B).multiply(R @ B).multiply(1 / dc.diag).sum(1)).ravel())
    compare(o, D, B, R, F, G, ans, sc, pb)
    o['drag'] = np.asarray(E1, float).tolist()
    print('  CELL stop', hit, why, 'true %.1e' % max(o['loop']['err']), o['loop']['read'])
    line(o)


def face(Y, o, limit):
    """rows by face on wet boxes: the joined form"""
    from wslots import Slots
    from facemap import FaceMap
    import jl
    levels.KCUT = 1e-12
    P = FaceMap(Y)
    y, left = P.fo.route(Y.net)
    o['net'] = float(abs(left[P.fo.par < 0]).max() / abs(Y.net).max())
    o.update(n=Y.n, sets=int(P.fo.ns), parts=len(Y.pi))
    f, m = Y.load, Y.gm
    A, nl = Y.sparse_root(), Y.nl
    off = np.cumsum([0] + [len(d) for d in Y.D])
    inc = Y.Inc.tocsc()
    inc.sort_indices()
    e, g = inc.indices.reshape(-1, 2), inc.data.reshape(-1, 2)
    e = np.where(g[:, :1] > 0, e, e[:, ::-1])
    sy = types.SimpleNamespace(n=Y.n, m=Y.F.shape[0], nl=nl, F=Y.F.tocsr(), ends=e, Bm=Y.Bm.tocsr(), di=1 / Y.kd, leaf=np.repeat(np.arange(nl), np.diff(off)))
    t = time.time()
    _, u1, E1, h1 = own3.solve(sy, A.copy(), f, y, m, Y.D0)
    o['first'] = dict({k: h1[k] for k in ('last', 'its', 'rows', 'ru')}, seconds=time.time() - t)
    C0, g0 = sp.vstack([Y.F, Y.Bm]).tocsr(), np.vstack([y, m])
    M = tree(e, np.asarray(Y.area), nl)
    R = sp.block_diag([M @ Y.Inc, sp.identity(3 * nl)]).tocsr()
    p1 = np.vstack([h1['p'][0], np.zeros((3 * nl, f.shape[1]), LD)])
    p1[Y.F.shape[0] + h1['p'][1]] = h1['p'][2]
    t = time.time()
    u2, p2, h2 = quick(u1, p1, h1) or two.settled(A, C0, R, f, g0, sy.leaf)
    o['second'] = dict(h2, seconds=time.time() - t)
    print('   direct', {k: '%.1e' % h1[k] for k in ('last', 'rows', 'ru')}, {k: '%.1e' % max(h2[k]) for k in ('last', 'rows', 'force')}, 'plain failed' if 'plain' in h2 else '', flush=True)
    best, pb = pick(o, u1, p1, h1, u2, p2, h2)
    G4 = Y.G4
    lG = levels.leaf_level(Y).G
    fn = nr(f + jl.RAUG * (lG.T @ G4))
    S = Slots(Y, 'long')
    S.T0 = S.last_rows = S.rowid = S.rowblk = None
    for v in S.lv:
        v.M = [(q[0], None, q[2], q[3], None if q[4] is None else True) for q in v.M]
    DU = A @ best
    tr = dict(DU=S.Dx(best), E=Y.D0 - f.T @ best - best.T @ f + DU.T @ DU)
    tr['size'] = nr(tr['DU'])
    U, H, hit, big = jl.loop(S, Y, P, f, (y, m), limit, tr, fn)
    k = hit if hit is not None else len(H) - 1
    h = H[k]
    o['loop'] = dict(stop=hit, steps=len(H) - 1, err=h['err'], drag=h['drag'], read={q: float(h[q]) for q in ('whole', 'rows', 'energy', 'diag')}, H=[[float('%.3g' % x) for x in (z['whole'], z['rows'], z['energy'], max(z['err']))] for z in H])
    sc = 1 / np.sqrt(np.asarray((R @ C0).multiply(R @ C0).multiply(1 / Y.kd).sum(1)).ravel())
    compare(o, A, C0, R, f, g0, dict(first=(u1, p1), second=(u2, p2), loop=(U, None)), sc, pb)
    o['drag'] = np.asarray(E1, float).tolist()
    print('  FACE stop', hit, 'at', len(H) - 1, 'true %.1e' % max(h['err']), o['loop']['read'], 'drag %.1e' % h['drag'])
    line(o)


def one(spec, out):
    import run
    t0 = time.time()
    c = run.get(spec)
    if os.environ.get('TILT') and c['note'].get('angle', 1) == 0.0:
        scene.FORCE = True
        c = run.get(spec)
        scene.FORCE = False
    rec = dict(spec=spec, scene=c, env={k: os.environ.get(k) for k in ('DEEP', 'FDEEP', 'TILT', 'LIMIT')})
    limit = int(os.environ.get('LIMIT', 90))

    def write():
        rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        json.dump(rec, open('%s/%s.json' % (out, spec.replace(':', '_').replace(';', '__')), 'w'), default=lambda x: x.tolist() if isinstance(x, np.ndarray) else float(x))
    try:
        rig = scene.Scene(c)
        dc = disc.Disc(rig)
        rec['look'] = run.look(dc, rig)
        rec['least_share'] = min(l.vol / l.h**3 for l in dc.leaves)
        rec['leaves'] = len(dc.leaves)
        forms = os.environ.get('FORMS', 'cell,face').split(',')
        Y = Wet(rig, dc)
        dc.assemble()
        rec.update(n=dc.n, closure=float(dc.closure), geo={k: int(v) for k, v in rig.stat.items()}, t_asm=time.time() - t0)
        print(spec, c['kind'], 'L', c['L'], 'note', c['note'], 'alpha %.0e' % c['alpha'], 'mu', c['mu'] and '%.0e' % c['mu']['ratio'], 'n', dc.n, 'closure %.0e' % dc.closure, rec['look'], '%.0f s' % rec['t_asm'], flush=True)
        write()
        if 'face' in forms:
            Y.assemble()
        rig.faces = {}
    except Exception as x:
        rec['broke'] = '%s: %s' % (type(x).__name__, x)
        traceback.print_exc()
        return write()
    for nm, f in (('cell', lambda o: cell(dc, o, limit, os.environ.get('REF'))), ('face', lambda o: face(Y, o, limit))):
        if nm not in forms:
            continue
        o = rec[nm] = {}
        try:
            f(o)
        except Exception as x:
            o['fail'] = '%s: %s' % (type(x).__name__, str(x)[:300])
            traceback.print_exc()
        write()
    if 'drag' in rec.get('cell', {}) and 'drag' in rec.get('face', {}):
        a, b = np.array(rec['cell']['drag']), np.array(rec['face']['drag'])
        rec['drags_apart'] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
        print('  two assemblies, drag apart %.1e' % rec['drags_apart'])
    write()
    print('  %.0f s %.1f GiB' % (rec['seconds'], rec['peak']), flush=True)


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for q in sys.argv[2:]:
        one(q, sys.argv[1])
