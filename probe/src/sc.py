"""sc.py CASE L: scoring runs, numbers only. --mode both: the unchanged solver and the slot form (patches turned in 80 bits) side by side: one cycle, stored numbers block by block, bytes, work, loops, reference, reads, controls.
--mode old, new: memory of one form alone in its process."""
import sys, os, json, time, gc, resource, argparse, tracemalloc, numpy as np, scipy.sparse as sp
import cas, mg, light, sysb, mot, loc, lp, truth
nr = np.linalg.norm; ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('L', type=int); A('--mode', default='both'); A('--ctl', type=int, default=0); A('--ref', type=int, default=1); A('--reads', type=int, default=1); A('--turn', default='ext'); A('--jit', type=int, default=0); a = ap.parse_args()
t0 = time.time(); c = cas.case(a.case); L = a.L; os.makedirs('out', exist_ok=True); res = dict(case=a.case, L=L, mode=a.mode, turn=a.turn, room=c['inside'], stage='start')
def save(st): res['stage'] = st; res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open('out/%s_L%d_%s%s.json' % (a.case, L, a.mode, ('' if a.turn == 'ext' else '_' + a.turn) + ('j' if a.jit else '')), 'w'), default=lambda o: o.item()); print(st, '%.0f s %.2f' % (res['wall'], res['rss_gib']), flush=True)
def vm():
    s = dict(l.split(':') for l in open('/proc/self/status') if l.startswith('Vm')); return int(s['VmRSS'].split()[0]) * 1024, int(s['VmHWM'].split()[0]) * 1024
def reset(): open('/proc/self/clear_refs', 'w').write('5')
light.build = lambda pose, L_, m, r, h, e: (light.Light(3, 7, c['ecc'], c['off'], c['d'], h, [(c['nest'], m * h / 2**k) for k in range(1, L_ + 1)], [h] * (L_ + 1), r), None, c['d'])
mg.KEEP = False; Y = sysb.Sys(0, L, 3., 1., c['ecc'], mgon=False); S, Lf = Y.S, Y.Lf; F, G, D0, net = mot.six(S, Lf); n = Lf.n; B, Bt = Lf.B, Lf.Bt; Y.aB = None; gc.collect(); pj = lambda p: p - np.outer(S.one, S.one @ p); d = lp.Data(F, G, D0, B, Bt, pj)
lv = np.array([k for k, x in S.leaf]); res.update(n=n, leaves=len(lv), least_piece=float((S.piv[:, 0] / (S.h0 / 2.**lv)**3).min())); save('system')
class Walk:
    """bytes of arrays, and of other python objects, reachable and not seen before"""
    def __init__(s, skip): s.seen = set(map(id, skip)); s.keep = []
    def __call__(s, root):
        st = [root]; ar = ob = 0
        while st:
            o = st.pop()
            if isinstance(o, np.ndarray):
                while isinstance(o.base, np.ndarray): o = o.base
                if id(o) not in s.seen: s.seen.add(id(o)); s.keep.append(o); ar += o.nbytes
                continue
            if o is None or isinstance(o, (bool, int, float, str, type, np.generic)) or type(o).__name__ in ('module', 'function', 'method', 'builtin_function_or_method') or id(o) in s.seen: continue
            s.seen.add(id(o)); s.keep.append(o); ob += sys.getsizeof(o)
            if isinstance(o, dict): st += list(o.values())
            elif isinstance(o, (list, tuple, set)): st += list(o)
            elif hasattr(o, '__dict__'): st.append(vars(o))
        return ar, ob
class Old:
    def __init__(s, M): s.M = M; s.R = M.lev[0].D; s.pm = M.perm
    def D(s, x): return s.R @ x[s.pm]
    def Dt(s, y): z = s.R.T @ y; u = np.empty_like(z); u[s.pm] = z; return u
    def cycle(s, r): return mg.cyclec(s.M, r)
    def tree(s, g): return s.M.tree(g, y=False)[0]
    def treeT(s, f): return s.M.treeT(f)
class Spy(loc.Loc):
    """keeps, at each level, which slot and which stored cell block stands for what"""
    maps = None
    def patches(s, l, q): s.maps = (s.maps or []) + [(s.fs.copy(), s.cv.copy())]; super().patches(l, q)
if a.mode == 'both': loc.Loc = Spy
loc.MGL.opt = dict(turn=a.turn); loc.MGL.make = a.mode != 'old'; loc.MGL.strip = a.mode == 'new'
def trim(M):
    for l in M.lev:
        if hasattr(l, 'pack'): l.E = []; l.Y = []; l.pack = l.pack[:7] + (None, l.pack[8])
if a.mode != 'both':
    reset(); r0 = vm(); tracemalloc.start(); b0 = tracemalloc.get_traced_memory()[0]; M = loc.MGL(S, Lf, tol=1e-10, null='drop'); x = tracemalloc.get_traced_memory(); r1 = vm(); trim(M); gc.collect(); o = Old(M) if a.mode == 'old' else M.loc
    if a.mode == 'new': del M
    Lf.D = Lf.Dt = Lf.gather = None; gc.collect(); y = tracemalloc.get_traced_memory()[0]; tracemalloc.reset_peak(); reset(); r2 = vm(); R, H = lp.loop(o, d); z = tracemalloc.get_traced_memory()[1]; r3 = vm(); w = Walk([S, Lf, B, Bt])
    res.update(run=R, traced=dict(base=b0, setup_peak=x[1] - b0, setup_left=y - b0, loop_peak=z - b0), rss=dict(before=r0[0], setup_peak=r1[1], after=r2[0], loop_peak=r3[1]), walk=w(o), walk_system=Walk([o])([Lf, S]), rows=Walk([])([B, Bt])); save('done'); print(res); sys.exit()
D_ = Lf.D.tocsr()[:Lf.nk]; M = loc.MGL(S, Lf, tol=1e-10, null='drop'); q = M.loc; Q = q; maps = Q.maps; Q.maps = None; O = Old(M); save('built')
# stored numbers, block by block: every cell of every level, every patch: X'X and Y Y' against the stored triangles
wk = wy = 0.; bad = 0; nb = 0
for i, l in enumerate(M.lev):
    fs, cv = maps[i]; X = l.D.tocsr(); o = np.argsort(l.drow, kind='stable'); lo = np.searchsorted(l.drow[o], np.arange(l.M.nc + 1))
    for e in range(l.M.nc):
        Z = X[o[lo[e]:lo[e + 1]]].tocoo(); v = cv[e]; ix = Q.vi[Q.vp[v]:Q.vp[v + 1]]; b = Q.vc[v]; r = Q.br[b]; at = {int(s): j for j, s in enumerate(ix)}; cols = fs[Z.col]; miss = [s for s in np.unique(cols) if int(s) not in at]; bad += len(miss); T = np.zeros((r, len(ix))); h = np.minimum(np.arange(len(ix)) + 1, r); T[np.concatenate([np.arange(k) for k in h]), np.repeat(np.arange(len(ix)), h)] = Q.bv[Q.bp[b]:Q.bp[b + 1]]
        if miss: continue
        W = np.zeros((lo[e + 1] - lo[e], len(ix))); W[Z.row, [at[int(s)] for s in cols]] = Z.data; K0 = W.T @ W; wk = max(wk, nr(T.T @ T - K0) / nr(K0)); nb += 1
    p = l.pack; u = Q.lev[i]
    for k, pl in enumerate(l.pl):
        m = len(pl); y = p[3][p[2][k]:p[2][k + 1]].reshape(m, p[8][k]); bad += int((fs[pl] != u.pi[u.pp[k]:u.pp[k + 1]]).sum()); w = abs(int(u.sn[k])); T = np.zeros((w, m)); h = np.minimum(np.arange(m) + 1, w); T[np.concatenate([np.arange(j) for j in h]), np.repeat(np.arange(m), h)] = u.sv[u.sq[k]:u.sq[k + 1]]; K0 = y @ y.T; wy = max(wy, nr(T.T @ T - K0) / nr(K0))
res['stored'] = dict(cells=nb, cell_worst=wk, patch_worst=wy, wrong_places=bad); trim(M); Lf.gather = None; save('stored'); print(res['stored'])
# one cycle, three random residuals of two kinds, beside the unchanged code against itself with its input off in the last bit
g = np.random.default_rng(77); kd = np.sqrt(Lf.kdiag)[:, None]; en = lambda x: nr(O.D(x), axis=0); rel = lambda x, y: (en(x - y) / en(y)).tolist(); z = O.Dt(O.D(g.standard_normal((n, 3)) / kd)); res['cycle'] = {}
for nm, r in (('white', kd * g.standard_normal((n, 3))), ('loop', z - Bt @ pj(O.treeT(z)))): x = O.cycle(r); y = Q.cycle(r); u = O.cycle(r * (1 + 2.2e-16 * g.choice([-1., 1.], r.shape))); res['cycle'][nm] = dict(diff=rel(y, x), floor=rel(u, x)); keepr, keepx, keepy = r, x, y
r = kd * g.standard_normal((n, 3)); s_ = pj(g.standard_normal((len(S.one), 3))); res['cycle'].update(tree=rel(Q.tree(s_), O.tree(s_)), treeT=(nr(Q.treeT(r) - O.treeT(r), axis=0) / nr(O.treeT(r), axis=0)).tolist()); save('cycle'); print(res['cycle'])
# bytes on live objects; baseline also without its second index copy and with only what its cycle and tree read
w = Walk([S, Lf, B, Bt, F, G, M.loc]); parts = {}
for l in M.lev:
    for k, v in vars(l).items(): t = w(v); parts[k] = parts.get(k, 0) + t[0]; parts['objects'] = parts.get('objects', 0) + t[1]
t = w({k: v for k, v in vars(M).items() if k not in ('S', 'Lf', 'loc')}); parts['other'], parts['objects'] = t[0], parts['objects'] + t[1]; w = Walk([S, Lf, M, B, Bt]); t = w(Q); rb = sum(Walk([])([B, Bt])); per = [sum(Walk([])(l)) for l in Q.lev]
res['bytes'] = dict(old=sum(parts.values()), old_parts=parts, new=sum(t), new_parts={k: sum(Walk([])(v)) for k, v in vars(Q).items()}, new_lev=per, rows=rb, blocks=5 * 6 * 8 * n)
nz = lambda X: int(X.nnz); ow = 8 * nz(M.lev[0].D) + nz(B); hh = np.minimum
for i, l in enumerate(M.lev): la = i == len(M.lev) - 1; cl = np.diff(l.D.indptr); ow += (1 if la else 2) * (2 * int(cl[l.pack[1]].sum()) + 2 * int(l.pack[3].size)) + (int(l.T0.size) if la else 2 * nz(l.D) + 2 * nz(l.P) + 2 * nz(l.Tt) + nz(l.R) + nz(l.G) + nz(l.P))
h = np.diff(Q.bp)[Q.vc]; nw = 8 * int(h[Q.leafv].sum()) + nz(B) + int(Q.T0.size)                       # my own count of the slot form
for i, u in enumerate(Q.lev):
    la = i == len(Q.lev) - 1; t = 0
    for k in range(len(u.pp) - 1):
        I = np.zeros(Q.nf, bool) if k == 0 else I; J = u.pi[u.pp[k]:u.pp[k + 1]]; I[J] = True
        for v in u.ci[u.cp[k]:u.cp[k + 1]]: ix = Q.vi[Q.vp[v]:Q.vp[v + 1]]; t += int(hh(np.flatnonzero(I[ix]) + 1, Q.br[Q.vc[v]]).sum())
        I[J] = False
    nw += (1 if la else 2) * (2 * t + 2 * len(u.sv)) + (0 if la else 2 * int(h[u.ch].sum()) + 3 * (len(u.iv) + len(u.uf)) + len(u.T) + len(u.W))
res['work'] = dict(old=ow, new=nw, new_builder=Q.work(nz(B))[0]['step']); save('bytes'); print(res['bytes'], res['work'])
# reference
T = None
if a.ref:
    import corr; T = truth.Truth(D_, B, F, G, D0, S.one); C = corr.Corr(T.D, T.B, corr.level(T.D, np.repeat(np.arange(Lf.nk // 81), 81), n), True, 1e-9); res['ref'] = T.refine(C); res['ref_rounds'] = len(T.log); res['drag'] = np.asarray(T.Es, float).tolist(); C.free(); del C; gc.collect(); save('reference'); print(res['ref'])
if a.ref and a.reads: Ro, Ho, res['reads'] = lp.reads(O, d, T)
else: Ro, Ho = lp.loop(O, d)
save('old loop'); Rn, Hn = lp.loop(Q, d); res['old'], res['new'] = Ro, Rn; sz = nr(Ho[-1]['E']); res['drag_diff'] = [float(nr(x['E'] - y['E']) / sz) for x, y in zip(Ho, Hn)]
if T is not None: e = lambda H: [float(nr(np.asarray(x['E'] - T.Es, float)) / T.size) for x in H]; res['err_old'], res['err_new'] = e(Ho), e(Hn)
if a.jit:                                                   # true rows (80 bits) and true field error by step; the same rig with its loads off in the last bit
    Uf = np.asarray(T.U, float); uk = nr(O.D(Uf), axis=0); tr = lambda U: [float((nr(np.asarray(T.rows(U), float), axis=0) / d.ng).max()), float((nr(O.D(U - Uf), axis=0) / uk).max())]; res['jit'] = {}
    for nm, o in (('old', O), ('new', Q)):
        z = []; lp.loop(o, d, keep=lambda k, U, p, m, E, w: z.append(tr(U))); res['true_' + nm] = z; j = []
        for i in range(a.jit): h = np.random.default_rng(500 + i); r = lp.loop(o, lp.Data(F * (1 + 2.2e-16 * h.choice([-1., 1.], F.shape)), pj(G * (1 + 2.2e-16 * h.choice([-1., 1.], G.shape))), D0, B, Bt, pj))[0]; j.append([r['count8'], r['floor']])
        res['jit'][nm] = j
    print(res['jit'])
save('loops'); print(a.case, L, 'n', n, 'steps', Ro['count8'], Rn['count8'], Ro['count10'], Rn['count10'], 'floor %.1e %.1e' % (Ro['floor'], Rn['floor']), 'drag', res['drag_diff'][-1])
if a.ctl:
    use = np.zeros(len(Q.br), int)
    for u in Q.lev: use[np.unique(Q.vc[u.ci])] += 1
    pick = g.choice(np.flatnonzero(use > 1), 12, replace=False); b0 = max(rel(keepy, keepx)); dr = max(res['drag_diff'][:4]); res['ctl_block'] = dict(base=b0, base_drag=dr, blocks=[])
    x1 = g.standard_normal((n, 1)) / kd
    for e in pick:
        u = slice(Q.bp[e], Q.bp[e + 1]); k = Q.bv[u].copy(); Q.bv[u] *= 1 + 1e-6; z = max(rel(Q.cycle(keepr), keepx)); _, h3 = lp.loop(Q, d, 3); Q.bv[u] = k; res['ctl_block']['blocks'].append([int(e), z, float(max(nr(x['E'] - y['E']) / sz for x, y in zip(h3, Ho)))])
    res['ctl_level'] = {}
    for u in Q.lev[:-1]:
        if u.K in (L, 1, 0): k = u.sv; u.sv = 0 * k; r, h_ = lp.loop(Q, d); u.sv = k; res['ctl_level'][str(u.K)] = [r['count8'], r['floor']]
    print(res['ctl_block'], res['ctl_level'])
save('done')
