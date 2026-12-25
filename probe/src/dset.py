"""dset.py CASE --mode mem|cmp|same: the set-up that keeps only its result beside the unchanged one. Numbers only.
mem --form old|loc|new: one form alone after a small warm run that compiles everything: peaks by moment, resident and live. cmp: the forms on one rig, loops, drags, times. same: every stored number of the new form against the slot form made after an unchanged set-up fed with the same leaf roots."""
import sys, json, time, gc, argparse, inspect, types, numpy as np, scipy.sparse as sp, scipy.linalg as sla
import mg, light, casesl, sysb, mot, loc, cset, mem, gs
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--mode', default='cmp'); A('--form', default='new'); A('--steps', type=int, default=45); A('--small', type=int, default=0); A('--graph', type=int, default=1); A('--trace', type=int, default=0); A('--walk', default=''); A('--turn', default='ext'); A('--settle', type=int, default=0); A('--plant', type=float, default=0.); A('--spoil', type=float, default=0.); A('--out', default='out/x.json'); a = ap.parse_args()
nr = np.linalg.norm; mg.KEEP = False; t0 = time.time(); res = dict(case=a.case, mode=a.mode, form=a.form, graph=a.graph, trace=a.trace, stage='start')
def save(): res['wall'] = time.time() - t0; json.dump(res, open(a.out, 'w'), indent=0)
def rig(case, small):
    c = casesl.case(case); L = c['L']; h0 = 2. if small else 1.; m = 2. if small else 3.; ecc = 3.9 if small else c['ecc']; return light.Light(3, 7, ecc, c['off'], c['d'], h0, [(c['nest'] + (ecc - c['ecc']) * c['d'], m * h0 / 2**k) for k in range(1, L + 1)], [h0] * (L + 1), 100.), c['d']
class Old:
    """the unchanged solver"""
    def __init__(s, S, d): Y = sysb.Sys.__new__(sysb.Sys); s.S, s.Lf = S, old_leaf(S, d); s.six = mot.six(S, s.Lf); s.M = mg.MG(S, s.Lf, tol=1e-10, null='drop'); s.strip()
    def strip(s):
        for l in s.M.lev: l.E = []; l.Y = []; l.pack = l.pack[:7] + (None, l.pack[8])
        s.Lf.D = s.Lf.Dt = None
    def D(s, x): return s.M.lev[0].D @ x[s.M.perm]
    def Dt(s, y): z = s.M.lev[0].D.T @ y; u = np.empty_like(z); u[s.M.perm] = z; return u
    def cycle(s, r): return mg.cyclec(s.M, r)
    def tree(s, g): return s.M.tree(g, y=False)[0]
    def treeT(s, f): return s.M.treeT(f)
def old_leaf(S, d):
    """sysb.Sys's steps for the box form"""
    import bx, lf
    Lf = lf.Leaf(S, d); mark('old leaves'); Lf.D = Lf.Dt = Lf.B = Lf.Bt = Lf.gather = Lf.bload = None; gc.collect(); Lf = bx.BLeaf(S, d, Lf, 'box', 'parts', 'block', ng=4, nq=8); Lf.Braw = Lf.rawB = None; gc.collect(); return Lf
mark = lambda n: None
def make(form, S, d, graph=False, kd=None):
    if form == 'old': o = Old(S, d); o.x = o.six; o.gr = None; return o
    if form == 'loc': loc.MGL.opt = dict(turn=a.turn); loc.MGL.strip = True; Lf = old_leaf(S, d); x = mot.six(S, Lf); M = loc.MGL(S, Lf, tol=1e-10, null='drop'); o = M.loc; Lf.D = Lf.Dt = Lf.lat = Lf.cell = None; o.S, o.Lf, o.x, o.gr = S, Lf, x, None; return o
    o = cset.CSet(S, d, turn=a.turn, kd=kd, graph=graph, gs=gs); o.x = mot.six(S, o.Lf); o.gr = getattr(o, 'gr', None); return o
def twin(S, d, bit):
    """the unchanged solver with a graph start read off its own finest level; bit: leaf roots times 1 +- 2^-52 entry by entry"""
    Lf = old_leaf(S, d); x = mot.six(S, Lf); own = Lf.ownu
    if bit: Lf.D.data *= 1 + 2.**-52 * np.random.default_rng(11).choice([-1., 1.], len(Lf.D.data))
    D0 = Lf.D[:Lf.nk].tocsc()
    def root(i):
        A = np.zeros((81, len(own[i])))
        for t, q in enumerate(own[i]): z = slice(D0.indptr[q], D0.indptr[q + 1]); A[D0.indices[z] - 81 * i, t] = D0.data[z]
        return A
    o = Old.__new__(Old); o.S, o.Lf, o.x = S, Lf, x; o.gr = gs.Graph(Lf, S, root, mg.wet(S)); o.M = mg.MG(S, Lf, tol=1e-10, null='drop'); o.strip(); return o
def run(o, steps, graph=False, stop=1e-10):
    S, Lf = o.S, o.Lf; F, G, D0, net = o.x; B, Bt = Lf.B, Lf.Bt; one = S.one; pj = lambda p: p - np.outer(one, one @ p); K = lambda x: o.Dt(o.D(x)); read = o.gr.read if graph else o.treeT; f_ = F + 100. * (Bt @ G); nf_ = np.sqrt((f_**2).sum(0) + (G**2).sum(0))
    def true(U, P): q = f_ - K(U) - 100. * (Bt @ (B @ U)) - Bt @ pj(P); g = G - pj(B @ U); return float((np.sqrt((q**2).sum(0) + (g**2).sum(0)) / nf_).max())
    if graph: U = o.gr.start(G)
    else: U = o.tree(G); U = U + o.tree(G - pj(B @ U))
    h, EE, q, fail = [], [], None, None
    for k in range(steps + 1):
        rr = F - K(U); p = pj(read(rr)); V = o.D(U); e = D0 - F.T @ U - U.T @ F + V.T @ V; EE.append((e + e.T) / 2); h.append([true(U, p), float((nr(pj(B @ U) - G, axis=0) / nr(G, axis=0)).max())]); rr = rr - Bt @ p
        if h[-1][0] < stop or k == steps: break
        try:
            Z = o.cycle(rr)
            if graph: Z = Z - o.gr.T(pj(B @ Z))                       # back into the rows' kernel, before it is made conjugate
            if q is not None: Z = Z - q @ (q.T @ K(Z)); Z = Z - q @ (q.T @ K(Z))
            Z = Z / nr(o.D(Z), axis=0); r = np.linalg.qr(o.D(Z), mode='r'); q = sla.solve_triangular(r, Z.T, trans='T').T; U = U + q @ (q.T @ rr)
        except Exception as x: fail = str(x)[:100]; break
    k = next((i for i, x in enumerate(h) if x[0] < 1e-8), None); return dict(count=k, count10=len(h) - 1 if h[-1][0] < 1e-10 else None, floor=min(x[0] for x in h), rows_count=h[k][1] if k is not None else None, hist=h, fail=fail), EE
def slim(o):
    """what only the set-up needed"""
    Lf = o.Lf; Lf.arg = Lf.Gact = Lf.Mm = Lf.ownu = Lf.pts = Lf.act = None
if a.settle: res['settle'] = mem.settle()
if a.mode == 'mem':
    S, d = rig('h0L1', 1); o = make(a.form, S, d, bool(a.graph)); run(o, 3)
    if o.gr is not None: run(o, 2, True)
    del o, S, d; X = types.SimpleNamespace(o=None)
    def roots():
        o = X.o; f = sys._getframe(1); r = {}
        while f:                                                  # the set-up's own objects, wherever it is
            for k, v in f.f_locals.items():
                n = type(v).__name__
                if n in ('CSet', 'Loc', 'MG', 'MGL', 'CLeaf', 'BLeaf', 'Leaf', 'Light', 'Graph'): r.setdefault({'CSet': 'form', 'Loc': 'form', 'CLeaf': 'leaves', 'BLeaf': 'leaves', 'Leaf': 'leaves', 'Light': 'rig', 'Graph': 'graph', 'MG': 'levels', 'MGL': 'levels'}[n], v)
            f = f.f_back
        if o is not None: r.setdefault('leaves', o.Lf); r.setdefault('rig', o.S)
        for n in ('form',):
            v = r.get(n)
            if v is not None and getattr(v, 'gr', None) is not None: r['graph'] = v.gr
            if v is not None and getattr(v, 'l', None) is not None: r['level'] = v.l
        return r
    W = mem.Meter(bool(a.trace), tuple(w for w in a.walk.split(',') if w), roots); W.base(); res['interpreter'] = W.b0; mark = cset.mark = W.mark; cset.grow[:] = [W.before, W.after]
    if a.plant:                                                   # control: bytes held through one patch phase
        def held(n): W.mark(n); W.extra = np.ones(int(a.plant) // 8) if n == 'merged 0' else None
        mark = cset.mark = held
    if a.form != 'new':                                           # moments of the unchanged set-up
        for n in ('stars', 'merge', 'last'): f = getattr(mg.MG, n); setattr(mg.MG, n, (lambda f, n: lambda s, l, tol: (f(s, l, tol), mark('%s %d' % (n, l.M.K) if l.__dict__.get('M') else n))[0])(f, n))
        P_ = sp.csr_matrix.tocsc                                  # in the merge: right after the transfer and root products, where most is alive
    S, d = rig(a.case, a.small); mark('rig'); o = X.o = make(a.form, S, d, bool(a.graph)); mark('set-up'); slim(o); mem.trim(); mark('kept'); sw = loc.sweeps; cc = mg.sweepc; W_ = [0]
    def tap(f):
        def g(*x):
            W_[0] += 1
            if W_[0] == 3: mark('in cycle')
            return f(*x)
        return g
    loc.sweeps = tap(sw); mg.sweepc = tap(cc); r, EE = run(o, a.steps); mark('loop'); res['run'] = r; res['D'] = EE[-1].tolist()
    if o.gr is not None: W_[0] = 0; r, EE = run(o, a.steps, True); mark('graph loop'); res['run_graph'] = r; res['graph_bytes'] = o.gr.bytes()
    res['rows'] = W.rows; res['walks'] = W.walks; res['n'] = int(len(S.one) // 4); res['unknowns'] = int(o.Lf.n)
    for x in W.rows: print('%-14s' % x['name'], *['%s %.3e' % (k, x[k]) for k in x if k != 'name'])
    for k, w in W.walks.items(): print(k, '%.3e python %.2e' % (w['total'], w['python']), {x: '%.2e' % v for x, v in sorted(w['arrays'].items(), key=lambda t: -t[1])[:25]})
elif a.mode == 'twin':                                            # the unchanged code against itself with its leaf roots changed in the last bit, and the new one; tree loop and graph loop
    R = {}
    for f in ('old', 'bit', 'new'):
        gc.collect(); S, d = rig(a.case, a.small); o = make('new', S, d, True) if f == 'new' else twin(S, d, f == 'bit'); R[f] = {}
        for g in (0, 1):
            r, EE = run(o, a.steps, bool(g)); r['D'] = [e.tolist() for e in EE]; R[f]['graph' if g else 'tree'] = r
            if f != 'old': w = R['old']['graph' if g else 'tree']; E0 = np.array(w['D']); k = w['count']; k = len(E0) - 1 if k is None else k; r['drag'] = float(nr(E0[k] - EE[min(k, len(EE) - 1)]) / nr(E0[-1])); r['drag_end'] = float(nr(E0[-1] - EE[-1]) / nr(E0[-1]))
            print(a.case, f, 'graph' if g else 'tree', r['count'], r['count10'], 'floor %.1e' % r['floor'], 'rows', r['rows_count'], 'drag', r.get('drag'), r.get('drag_end'), flush=True)
        res['twin'] = R; save(); del o
elif a.mode == 'cmp':
    S, d = rig('h0L1', 1); [run(make(f, S, d, f == 'new'), 2) for f in ('old', 'loc', 'new')]; R = {}
    for f in ('old', 'loc', 'new'):
        gc.collect(); S, d = rig(a.case, a.small); t, w = time.process_time(), time.time(); o = make(f, S, d, bool(a.graph) and f == 'new'); R[f] = dict(cpu=time.process_time() - t, wall=time.time() - w)
        r, EE = run(o, a.steps); R[f].update(r); R[f]['D'] = [e.tolist() for e in EE]
        res['forms'] = R; res['unknowns'] = int(o.Lf.n); save(); E1 = EE
        if f == 'old': ref = EE
        else: k = R['old']['count']; m = min(len(ref), len(EE)); dn = [float(nr(x - y) / nr(ref[-1])) for x, y in zip(ref, EE)]; R[f].update(drag=dn, drag_count=dn[k] if k is not None and k < m else None, drag_end=float(nr(ref[-1] - EE[-1]) / nr(ref[-1])))
        print(a.case, f, 'cpu %.1f wall %.1f' % (R[f]['cpu'], R[f]['wall']), 'steps', r['count'], r['count10'], 'floor %.1e' % r['floor'], 'rows', r['rows_count'], 'drag', R[f].get('drag_count'), R[f].get('drag_end'), flush=True)
        if o.gr is not None: res['graph_run'], EE = run(o, a.steps, True); k = res['graph_run']['count']; res['graph_run']['drag'] = float(nr(ref[R['old']['count']] - EE[k]) / nr(ref[-1])) if k is not None and R['old']['count'] is not None else None; print('graph', k, res['graph_run']['drag'], flush=True)
        if f == 'new':                                            # control: one root block changed by 1e-6, three blocks, must show in the drag at the count
            g = np.random.default_rng(4); z = res['control'] = []
            for e in g.choice(len(o.leafv), 3, replace=False): u = slice(o.bp[e], o.bp[e + 1]); keep = o.bv[u].copy(); o.bv[u] *= 1 + (a.spoil or 1e-6); q, EE = run(o, a.steps); o.bv[u] = keep; k = min(R['old']['count'] or 10, len(EE) - 1, len(ref) - 1); z.append(float(nr(EE[k] - ref[k]) / nr(ref[-1])))
            print('control', z, flush=True)
        del o
else:
    S, d = rig(a.case, a.small); Lf = old_leaf(S, d); S2, _ = rig(a.case, a.small); Q = cset.CSet(S2, d, turn=a.turn, kd=Lf.kdiag); mx = lambda x, y: float(abs(x - y).max(initial=0)) if x.shape == y.shape else 'shape %s %s' % (x.shape, y.shape); same = res['same'] = {}
    same['B'] = float(abs(Lf.B - Q.Lf.B).max()); same['one'] = mx(S.one, S2.one); same['f'] = mx(Lf.f, Q.Lf.f); same['ge'] = mx(S.ge, S2.ge); x = [mot.six(S, Lf), mot.six(S2, Q.Lf)]; same['loads'] = [mx(p, q) for p, q in zip(*x)]
    r, c, v = [], [], []                                          # the turned leaf roots as the unchanged set-up's input
    M = mg.Mesh(S, S.L); at = np.empty(M.nc, np.int64); at[M.of_leaf] = np.arange(M.nc)
    for e in range(M.nc): w = Q.leafv[e]; b = Q.vc[w]; X = cset.unpk(Q.bv, Q.bp[b], Q.br[b], Q.vp[w + 1] - Q.vp[w]); i, j = np.nonzero(X); r.append(81 * at[e] + i); c.append(Q.perm[Q.vi[Q.vp[w]:Q.vp[w + 1]][j]]); v.append(X[i, j])
    D = sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (81 * M.nc, Lf.n)); K0 = Lf.D[:Lf.nk]; K0 = (K0.T @ K0).tocsc(); sc = sp.diags(1 / np.sqrt(Lf.kdiag)); same['K'] = float(abs(sc @ (K0 - D.T @ D) @ sc).max()); Lf.D = D; del K0
    t = inspect.getsource(mg); u = [('rows_of = [np.flatnonzero(l.drow == e) for e in range(l.M.nc)]', 'live = np.diff(l.D.tocsr().indptr) > 0; rows_of = [np.flatnonzero((l.drow == e) & live) for e in range(l.M.nc)]'), ('np.linalg.qr(X) if X.shape[0] > len(q) else (np.eye(X.shape[0]), X)', 'np.linalg.qr(X)')]
    for p, q in u: assert t.count(p) == 1; t = t.replace(p, q)
    g = types.ModuleType('mgt'); exec(compile(t, 'mgt', 'exec'), g.__dict__); g.KEEP = False; g.wet = mg.wet; old = g.MG(S, Lf, tol=1e-10, null='drop'); O = loc.Loc(old, False, a.turn); [O.push(l, n) for l, n in zip(old.lev[:-1], old.lev[1:])]; O.finish(old.lev[-1]); O.offsets()
    for k in ('perm', 'rowb', 'leafv', 'bp', 'bv', 'br', 'yp', 'vc', 'vp', 'vi', 'T0', 'f0', 'r0'): same[k] = mx(np.asarray(getattr(O, k), float), np.asarray(getattr(Q, k), float))
    for p, q in zip(O.lev, Q.lev): same['lev %d' % p.K] = {k: mx(np.asarray(v, float), np.asarray(getattr(q, k), float)) for k, v in vars(p).items() if isinstance(v, np.ndarray)}
    same['slots'] = [O.nf, Q.nf, O.nr, Q.nr]; print(json.dumps(same))
res['stage'] = 'done'; save()
