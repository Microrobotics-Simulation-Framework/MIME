"""sas.py CASE L: scoring runs of the set-up that keeps only its result (cset.CSet) beside the unchanged solver, the graph start with corrections put back in both. Numbers only.
--mode ans: answers of both on one rig against an 80-bit reference. --mode mem --form old|new: one form alone in its process, bytes from the kernel's counters."""
import sys, os, json, time, gc, resource, argparse, tracemalloc, ctypes, numpy as np, scipy.linalg as sla
import cas, mg, light, sysb, mot, loc, cset, gs, lf, bx, lp, truth
def vm(): s = dict(l.split(':') for l in open('/proc/self/status') if l.startswith('Vm')); return int(s['VmRSS'].split()[0]) * 1024, int(s['VmHWM'].split()[0]) * 1024
def reset(): open('/proc/self/clear_refs', 'w').write('5')
def trim(): gc.collect(); ctypes.CDLL('libc.so.6').malloc_trim(0)
X0 = vm()[0]
nr = np.linalg.norm; ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('L', type=int); A('--mode', default='ans'); A('--form', default='new'); A('--settle', type=int, default=1); A('--trace', type=int, default=0); A('--plant', type=float, default=0.); A('--cold', type=int, default=0); A('--ctl', type=int, default=0); a = ap.parse_args()
t0 = time.time(); os.makedirs('out', exist_ok=True); mg.KEEP = False; res = dict(case=a.case, L=a.L, mode=a.mode, form=a.form, settle=a.settle, trace=a.trace, plant=a.plant, cold=a.cold, stage='start'); name = 'out/s_%s_L%d_%s.json' % (a.case, a.L, a.mode if a.mode == 'ans' else '%s_s%d%s%s%s' % (a.form, a.settle, '_t' * a.trace, '_p' * (a.plant > 0), '_c' * a.cold))
def save(st): res['stage'] = st; res['wall'] = time.time() - t0; res['maxrss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; json.dump(res, open(name, 'w'), default=lambda o: o.item()); print(st, '%.0f s %.2e' % (res['wall'], res['maxrss']), flush=True)
def rig(k, L, small=False):
    c = cas.case(k); h = 2. if small else 1.; m = 2. if small else 3.; e = 3.9 if small else c['ecc']; return light.Light(3, 7, e, c['off'], c['d'], h, [(c['nest'] + (e - c['ecc']) * c['d'], m * h / 2**q) for q in range(1, L + 1)], [h] * (L + 1), 100.), c['d']
def leaves(S, d):
    """the unchanged leaves in box form, as sysb.Sys makes them, nothing else held"""
    q = lf.Leaf(S, d); q.D = q.Dt = q.B = q.Bt = q.gather = q.bload = None; gc.collect(); q = bx.BLeaf(S, d, q, 'box', 'parts', 'block', ng=4, nq=8); q.Braw = q.rawB = None; gc.collect(); return q
class Old:
    def __init__(s, S, d, keep=False):
        s.Lf = q = leaves(S, d); s.x = mot.six(S, q); D0 = q.D[:q.nk].tocsc()
        def root(i):
            W = np.zeros((81, len(q.ownu[i])))
            for t, j in enumerate(q.ownu[i]): z = slice(D0.indptr[j], D0.indptr[j + 1]); W[D0.indices[z] - 81 * i, t] = D0.data[z]
            return W
        s.gr = gs.Graph(q, S, root, mg.wet(S)); s.D_ = D0.tocsr() if keep else None; del D0, root; s.M = M = mg.MG(S, q, tol=1e-10, null='drop')
        for l in M.lev: l.E = []; l.Y = []; l.pack = l.pack[:7] + (None, l.pack[8])
        q.D = q.Dt = None; s.R = M.lev[0].D; s.pm = M.perm
    def D(s, x): return s.R @ x[s.pm]
    def Dt(s, y): z = s.R.T @ y; u = np.empty_like(z); u[s.pm] = z; return u
    def cycle(s, r): return mg.cyclec(s.M, r)
    def tree(s, g): return s.M.tree(g, y=False)[0]
    def treeT(s, f): return s.M.treeT(f)
def make(form, S, d, keep=False):
    if form == 'old': return Old(S, d, keep)
    o = cset.CSet(S, d, turn='ext', graph=True, gs=gs); o.x = mot.six(S, o.Lf); return o
def data(o, S): F, G, D0, net = o.x; one = S.one; return lp.Data(F, G, D0, o.Lf.B, o.Lf.Bt, lambda p: p - np.outer(one, one @ p))
def gloop(o, d, limit=45, stop=1e-10):
    """lp.loop with the graph's start and multiplier read; every correction put back into the rows' kernel before it is made conjugate"""
    g = o.gr; U = g.start(d.G); H = []; Q = None
    for k in range(limit + 1):
        V = o.D(U); c = d.F.T @ U; E = d.D0 - c - c.T + V.T @ V; rr = d.F - o.Dt(V); p = d.pj(g.read(rr)); rr = rr - d.Bt @ p; m = d.pj(d.B @ U) - d.G; q = d.f - o.Dt(V) - lp.RA * (d.Bt @ (d.B @ U)) - d.Bt @ p; w = float((np.sqrt((q**2).sum(0) + (m**2).sum(0)) / d.nf).max()); H.append(dict(whole=w, rows=float((nr(m, axis=0) / d.ng).max()), E=(E + E.T) / 2))
        if w < stop or k == limit or not np.isfinite(w): break
        Z = o.cycle(rr); Z = Z - g.T(d.pj(d.B @ Z)); W = o.D(Z)
        if Q is not None:
            for _ in range(2): b = DQ.T @ W; Z = Z - Q @ b; W = W - DQ @ b
        t = nr(W, axis=0); DQ, r = np.linalg.qr(W / t); Q = sla.solve_triangular(r, (Z / t).T, trans='T').T; U = U + Q @ (Q.T @ rr)
    f = lambda t: next((i for i, x in enumerate(H) if x['whole'] < t), None); return dict(count8=f(1e-8), count10=f(1e-10), floor=min(x['whole'] for x in H), whole=[x['whole'] for x in H], rows=[x['rows'] for x in H]), H
if a.mode == 'mem':
    if a.settle: c = ctypes.CDLL('libc.so.6'); res['settle_ok'] = [c.mallopt(-3, 1 << 18), c.mallopt(-1, 1 << 18)]
    if not a.cold: S, d = rig('p0', 1, True); o = make(a.form, S, d); gloop(o, data(o, S), 3); del o, S, d
    trim(); res['imports'] = X0; res['base'] = vm()[0]; reset(); hold = np.ones(int(a.plant) // 8) if a.plant else None
    if a.trace: tracemalloc.start(1); tracemalloc.reset_peak()
    S, d = rig(a.case, a.L); o = make(a.form, S, d); res['setup_peak'] = vm()[1]; q = o.Lf; q.arg = q.Gact = q.Mm = q.ownu = q.pts = q.act = None; trim(); res['kept'] = vm()[0]; D = data(o, S)
    if a.trace: res['live_setup'] = tracemalloc.get_traced_memory()[1]; tracemalloc.reset_peak()
    reset(); R, H = gloop(o, D); res['loop_peak'] = vm()[1]
    if a.trace: res['live_loop'] = tracemalloc.get_traced_memory()[1]
    res['run'] = R; res['drag'] = H[-1]['E'].tolist(); res['n'] = int(o.Lf.n); res['graph'] = o.gr.bytes(); save('done'); print({k: v for k, v in res.items() if k not in ('run', 'drag')}, R['count8'], R['count10']); sys.exit()
import corr
S, d = rig(a.case, a.L); O = make('old', S, d, True); S2, _ = rig(a.case, a.L); Q = make('new', S2, d); n = O.Lf.n; dO, dQ = data(O, S), data(Q, S2); save('built'); mx = lambda x, y: float(abs(x - y).max()); res.update(n=n, loads=[mx(p, q) for p, q in zip(O.x[:3], Q.x[:3])], B=float(abs(dO.B - dQ.B).max()), room=cas.case(a.case)['inside'])
g = np.random.default_rng(77); kd = np.sqrt(O.Lf.kdiag)[:, None]; en = lambda x: nr(O.D(x), axis=0); rel = lambda x, y: (en(x - y) / en(y)).tolist(); z = O.Dt(O.D(g.standard_normal((n, 3)) / kd)); res['cycle'] = {}
x = g.standard_normal((n, 3)) / kd; u, v = O.Dt(O.D(x)), Q.Dt(Q.D(x)); res['K'] = float((nr((u - v) / kd, axis=0) / nr(u / kd, axis=0)).max())
for nm, r in (('white', kd * g.standard_normal((n, 3))), ('loop', z - dO.Bt @ dO.pj(O.gr.read(z)))): x = O.cycle(r); y = Q.cycle(r); u = O.cycle(r * (1 + 2.2e-16 * g.choice([-1., 1.], r.shape))); res['cycle'][nm] = dict(diff=rel(y, x), floor=rel(u, x)); kr, kx, ky = r, x, y
s_ = dO.pj(g.standard_normal((len(S.one), 3))); res['graph_T'] = rel(Q.gr.T(s_), O.gr.T(s_)); save('cycle')
F, G, D0, _ = O.x; T = truth.Truth(O.D_, dO.B, F, G, D0, S.one); C = corr.Corr(T.D, T.B, corr.level(T.D, np.repeat(np.arange(O.Lf.nk // 81), 81), n), True, 1e-9); res['ref'] = T.refine(C); res['drag'] = np.asarray(T.Es, float).tolist(); C.free(); del C; gc.collect(); save('reference')
R, Hs = {}, {}
for nm, f in (('tree', lp.loop), ('graph', gloop)):
    for fm, o, D in (('old', O, dO), ('new', Q, dQ)): r, H = f(o, D); r['ends'] = [T.ends(h['E']) for h in H]; R[nm + '_' + fm] = r; Hs[nm + fm] = H
    h = np.random.default_rng(500); j = lambda X: X * (1 + 2.2e-16 * h.choice([-1., 1.], X.shape)); r, H = f(O, lp.Data(j(F), dO.pj(j(G)), D0, dO.B, dO.Bt, dO.pj)); R[nm + '_bit'] = r; Hs[nm + 'bit'] = H
    for fm in ('new', 'bit'): R[nm + '_' + fm]['drag'] = [float(nr(x['E'] - y['E']) / T.size) for x, y in zip(Hs[nm + 'old'], Hs[nm + fm])]
    print(a.case, a.L, nm, [(R[nm + q]['count8'], R[nm + q]['count10'], '%.1e' % R[nm + q]['floor'], '%.1e' % R[nm + q].get('drag', [0])[-1], '%.1e' % R[nm + q].get('ends', [[0, 0]])[-1][0]) for q in ('_old', '_new', '_bit')], flush=True)
res['runs'] = R; save('loops')
if a.ctl:
    use = np.zeros(len(Q.br), int)
    for u in Q.lev: use[np.unique(Q.vc[u.ci])] += 1
    pick = g.choice(np.flatnonzero(use > 1), 12, replace=False); m = lambda H: max(nr(x['E'] - y['E']) / T.size for x, y in zip(H, Hs['graphold'])); res['ctl_block'] = dict(base=max(rel(ky, kx)), base_drag=float(m(Hs['graphnew'][:4])), blocks=[])
    for e in pick: u = slice(Q.bp[e], Q.bp[e + 1]); k = Q.bv[u].copy(); Q.bv[u] *= 1 + 1e-6; z = max(rel(Q.cycle(kr), kx)); _, h3 = gloop(Q, dQ, 3); Q.bv[u] = k; res['ctl_block']['blocks'].append([int(e), z, float(m(h3))])
    res['ctl_level'] = {}
    for u in Q.lev[:-1]:
        if u.K in (a.L, 1, 0): k = u.sv; u.sv = 0 * k; r, _ = gloop(Q, dQ); u.sv = k; res['ctl_level'][str(u.K)] = [r['count8'], r['floor']]
    print(res['ctl_block'], res['ctl_level'])
save('done')
