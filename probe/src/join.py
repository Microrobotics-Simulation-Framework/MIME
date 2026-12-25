"""join.py CASE [--arms ...]: solvers on one system, every step compared with a reference refined by double-double residuals of the system with its volume rows kept a face part.
old: the unchanged loop. G: graph start and put-back, rows a cell. J: the same loop with data, rows and multiplier a face part, carriers on a forest. K: J on the compact store made cell by cell. L: J with line patches at cut leaves. KL: both. D: J with an unrouted datum (a control). Numbers only."""
import sys, os, json, time, argparse, gc, types, resource, numpy as np, scipy.sparse as sp, scipy.linalg as sla
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--arms', default='old,G,J,K'); A('--steps', type=int, default=80); A('--ref', type=int, default=1); A('--out', default=''); A('--mem', default=''); A('--cut', type=float, default=1e-14); A('--lines', default='stripE'); A('--mass', type=float, default=-1.)
a = ap.parse_args(); os.makedirs('out', exist_ok=True); out = a.out or 'out/%s.json' % a.case.replace(':', '_')
import mg, light, scenes, bx, lf, fd, mot, gs, more, maps, faces, jmap, fref, mem, lines
lines.KIND = a.lines; mem.settle(); nr = np.linalg.norm; t0 = time.time(); c = scenes.case(a.case); c = dict(c, mass=a.mass) if a.mass >= 0 else c; mg.KEEP = False; res = dict(case=a.case, kind=c.get('kind'), gap=c.get('gap'), L=c['L'], depth=c.get('depth'), width=c.get('width'), mass=c.get('mass', 0.), throat=c.get('throat'), forced=c.get('forced'), arms={}); peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = peak(); json.dump(res, open(out, 'w'))
mass = c.get('mass', 0.); X = {}
if 'throat' in c: import thr; six_plain = mot.six; thr.patch(c['throat']); mot.six = six_plain
def rig():
    """a fresh lattice with its leaves"""
    if 'throat' in c: return light.build(None, c['L'], 3., 100., 1., c['ecc'])[0], np.array([1., 0, 0])
    if 'scene' in c and not c.get('dcase'): return scenes.Room(**c['scene']), np.array([0., 0., 1.])
    if 'sphere' in c: o, d, ecc, L = c['sphere']; mid = o + (ecc + 3 + (4 - ecc) / 2) * d; return light.Light(3, 7, ecc, o, d, 1., [(mid, 3. / 2**k) for k in range(1, L + 1)], [1.] * (L + 1), 100.), d
    return light.Light(c['a'], c['b'], c['ecc'], c['off'], c['d'], c['h'], [(c['nest'], w) for w in c['hw']], [c['h']] * (c['L'] + 1), 100.), np.asarray(c['d'])
if mass:                                                                   # mass times the velocity's square in the leaves' energy (as in the comparison run)
    from mass1 import points
    root0 = fd.strain_root
    def root(Rx):
        o = root0(Rx); f = sys._getframe(1).f_locals; s = f.get('s')
        if not isinstance(s, bx.BLeaf) or not hasattr(s, 'arg'): return o
        Z, hk, org, C, R, lk, gx, gw, hx, hw, qx, qw, ownp, ee, a_, l_, z, deg, N, refd, rows, phi = s.arg; V = np.eye(6); V[3:] /= R[0]; P, W = np.empty((60000, 3)), np.empty(60000); ids = f['q'] if len(o) != len(hk) or s.__class__.__name__ == 'CLeaf' else np.arange(len(hk)); mf = X.setdefault('mf', np.zeros((len(hk), 81, 6))); X['m0'] = X.get('m0', np.zeros((len(hk), 6, 6)))
        for t, i in enumerate(ids):
            u, Y = points(org + hk[i] * Z[i], hk[i], C, R, lk, gx, gw, hx, hw, ownp[i], ee[i], a_[i], l_[i], z[i], deg[i], N[i], phi, V, P, W); r = np.linalg.qr(np.concatenate([u, Y[:, :, 0], Y[:, :, 1], Y[:, :, 2]], 1), mode='r'); k = len(r); D, L = np.zeros((3 * k, 81)), np.zeros((3 * k, 6))
            for d in range(3): D[d * k:(d + 1) * k, d::3] = r[:, :27]; L[d * k:(d + 1) * k] = r[:, 27 + 6 * d:33 + 6 * d]
            o[t] = np.linalg.qr(np.vstack([o[t], np.sqrt(mass) * D]), mode='r'); mf[i] = mass * D.T @ L; X['m0'][i] = mass * L.T @ L
        return o
    fd.strain_root = root
def loads(S, Lf, sy, cap):
    """F, flows a part, rows 1 to 3, G (rows a cell), constant energy"""
    n, nl = Lf.n, len(S.leaf); one = S.one[::4]
    res['routed'] = list(range(6))
    if c.get('channel') or 'throat' in c:                                  # made-up data: a unit flux through (two ways), two fields' own data, two body loads without data
        x = np.array([(S.org + S.h0 / 2.**k * (np.array(q) + .5))[0] for k, q in S.leaf]); v = S.piv[:, 0]; lft = x < 0; g = np.random.default_rng(77); raw = np.zeros((nl, 6)); F = np.zeros((n, 6)); w = np.sqrt(Lf.kdiag)[:, None]
        if c.get('forced', True):
            raw[lft, 0], raw[~lft, 0] = v[lft] / v[lft].sum(), -v[~lft] / v[~lft].sum(); far = 1. if c.get('channel') else 3.; big = v > .01 * v.max(); i, j = np.flatnonzero((x < -far) & big)[0], np.flatnonzero((x > far) & big)[-1]; raw[i, 1], raw[j, 1] = 1., -1.
        psi, left, sets = jmap.routed(sy, cap, raw); u = g.standard_normal((n, 4)) / w; gm = np.zeros((3 * nl, 6)); psi[:, 2:4] = sy.F @ u[:, :2]; gm[:, 2:4] = sy.Bm @ u[:, :2]; F[:, 4:] = g.standard_normal((n, 2)) * w
        if not c.get('forced', True): psi[:, :2] = sy.F @ u[:, 2:]; gm[:, :2] = sy.Bm @ u[:, 2:]
        F, D0 = F / nr(F, axis=0).clip(1e-300), np.zeros((6, 6)); res['routed'] = [0, 1] if c.get('forced', True) else []
    else:
        F, G, D0, net = mot.six(S, Lf)
        if mass: F = F - Lf.Gact.T @ X['mf'].reshape(-1, 6); D0 = D0 + X['m0'].sum(0)
        psi, left, sets = jmap.routed(sy, cap, G[::4] / sy.m00[:, None]); gm = G[sy.rm]
    G = np.zeros((4 * nl, 6)); G[::4] = sy.m00[:, None] * (sy.W @ psi); G[sy.rm] = gm; res.update(net_left=left, sets=sets); return F, psi, gm, S.proj1(G), D0
def proj1(S): S.proj1 = lambda G: np.column_stack([S.proj(q) for q in G.T]); return S
class Rows:
    def __init__(s, D, pm): s.D, s.pm, s.Dt = D, pm, D.T.tocsr()
    def dx(s, x): return s.D @ x[s.pm]
    def dt(s, y): z = s.Dt @ y; u = np.empty_like(z); u[s.pm] = z; return u
def nb(M): return int(12 * M.nnz + 4 * M.shape[0])
def count(M, B):
    """numbers read a step and bytes kept (as in the comparison run)"""
    ct = dict(sweep=0, mesh=0, kept_patch=0, kept_mesh=0, kept_tree=0, tree=0); nz = lambda Y: int(Y.nnz)
    for i, l in enumerate(M.lev):
        last = i == len(M.lev) - 1; pp, pi, yp, yv = l.pack[:4]; kk = l.pack[8]; t = int(np.diff(l.D.indptr)[pi].sum()); ct['sweep'] += (1 if last else 2) * (2 * t + 2 * yv.size); ct['mesh'] += 0 if last else 2 * nz(l.D) + 2 * nz(l.P); ct['kept_patch'] += yv.nbytes + pi.nbytes + pp.nbytes + yp.nbytes + kk.nbytes; ct['kept_mesh'] += nb(l.D) + (0 if last else nb(l.P)); ct['kept_tree'] += int(l.T0.nbytes) if last else nb(l.Tt) + nb(l.R) + (nb(l.G) if i else 0); ct['tree'] += int(l.T0.size) if last else 2 * nz(l.Tt) + nz(l.R) + nz(l.G) + nz(l.P)
    ct['loop'] = 8 * nz(M.lev[0].D) + nz(B); return {k: int(v) for k, v in ct.items()}
def score(H, D0):
    """H: dicts with whole, rows, E, M and more. Errors of the energy matrix, each entry over the root of its two diagonals"""
    o = dict(hist=[{k: v for k, v in h.items() if k not in ('E', 'M', 'R', 'norm')} for h in H]); ok = 'D' in X
    if ok:
        Dr = X['D']; sc = np.sqrt(np.outer(abs(np.diag(Dr)), abs(np.diag(Dr)))); w = lambda e: float((abs(np.array(e) - Dr) / sc).max()) if np.isfinite(e).all() else None
        for x, h in zip(o['hist'], H): x['err'], x['errL'] = w(h['E']), w(h['M'])
    f = lambda t: next((i for i, h in enumerate(H) if t(h)), None); o['A'] = f(lambda h: h['whole'] < 1e-8); o['B'] = f(lambda h: h['whole'] < 1e-8 and h['rows'] is not None and h['rows'] < 1e-10); o['E'] = f(jmap.stop) if 'est' in H[0] else None; o['floor'] = float(np.nanmin([h['whole'] for h in H])); return o
def say(k):
    q = res['arms'][k]; s = [a.case, k]
    if q.get('fail'): print(*s, 'FAIL', q['fail'], flush=True); return
    e = lambda z: '-' if z is None else '%d(%s,%s)' % (z, *['%.0e' % q['hist'][z][v] if q['hist'][z].get(v) is not None else '-' for v in ('err', 'field')])
    print(*s, 'A', e(q['A']), 'B', e(q['B']), 'E', e(q['E']), 'floor %.0e' % q['floor'], 'first err', '%.0e' % (q['hist'][0].get('field') or np.nan), {k_: q[k_] for k_ in ('uses', 'most') if k_ in q}, '%.0f s %.1f GiB' % (time.time() - t0, peak()), flush=True)
def attempt(k, f):
    t = time.process_time()
    try: res['arms'][k] = f()
    except Exception as e:
        import traceback
        res['arms'][k] = dict(fail=[type(e).__name__, str(e)[:200], traceback.format_exc()[-500:]])
    res['arms'][k]['cpu'] = time.process_time() - t; save(); say(k)
arms = a.arms.split(',')
def system(S, Lf, line):
    if line: mg.KCUT = a.cut
    """the levels: unchanged, with line patches (True), or with chains of small functions and slivers grouped with the cell across their largest wet face ('X')"""
    if line == 'X': import mg3; mg3.KEEP = False; mg3.KCUT = a.cut; M = mg3.MG(S, Lf, tol=1e-10, null='drop', home=mg3.homes(S), chains='chain'); res['chains'] = [{k: v for k, v in q.items() if k != 'dropped'} for q in M.chinfo]; return M
    mg.MG.extra = tuple(lines.sets(S)) if line is True else (); return mg.MG(S, Lf, tol=1e-10, null='drop')
def plain(line=False):
    """the unchanged set-up, the reference, and every arm that uses it"""
    S, d = rig(); proj1(S); Lf = bx.BLeaf(S, d, lf.Leaf(S, d), 'box', 'parts', 'block'); Lf.Braw = Lf.rawB = None; res.update(n=int(Lf.n), leaves=len(S.leaf), by_level=S.nleaf, piece_min=float((S.piv[:, 0] / (S.h0 / 2.**Lf.lv)**3).min())); K = Lf.D[:Lf.nk].tocsr(); t = time.process_time()
    sy = faces.Faces(S, Lf, *faces.from_sparse(K, len(S.leaf))); cap = maps.Map.capacity(sy); res.update(parts=sy.m, rows_differ=sy.differ, junk=sy.junk, t_faces=time.process_time() - t); F, psi, gm, G, D0 = loads(S, Lf, sy, cap); print(a.case, 'n', Lf.n, 'leaves', len(S.leaf), 'parts', sy.m, 'rows differ %.0e' % sy.differ, 'sets', res['sets'], 'piece %.0e' % res['piece_min'], '%.0f s' % (time.time() - t0), flush=True)
    V = X.get('V'); tag = {False: '', True: 'L'}.get(line, line)
    if a.ref and V is None:
        try:
            X['U'], V, E, i, C = fref.answer(sy, K, F, psi, gm, D0, bool(c.get('channel') or 'throat' in c), np.where(sy.own, 0., sy.di), cap); C.free(); del C; res['ref'] = i; X['D'] = E; res['D'] = E.tolist(); X['V'] = V; print('reference', {k: i[k] for k in ('ru', 'rp', 'last', 'its')}, '%.0f s' % (time.time() - t0), flush=True)
        except Exception as e: res['ref'] = dict(fail=str(e)[:200]); print('reference failed', e, flush=True)
        gc.collect()
    X['data'] = (F, psi, gm, D0); save(); t = time.process_time(); M = system(S, Lf, line); res['t_mg' + tag] = time.process_time() - t
    for l in M.lev:
        l.E = []; l.Y = []; l.pack = l.pack[:7] + (None, l.pack[8])
    Lf.D = Lf.Dt = None; R = Rows(M.lev[0].D, M.perm); B, Bt = Lf.B, Lf.Bt; pj = lambda p: p - np.multiply.outer(S.one, S.one @ p); cyc = lambda r: sys.modules[type(M).__module__].cyclec(M, r); W = res['work' + tag] = count(M, B); inv = np.empty(len(M.rowd), np.int64); inv[M.rowd] = np.arange(len(M.rowd)); Vp = None if V is None else V[M.rowd]
    def fld(U): return None if V is None else float((nr(R.dx(U) - Vp, axis=0) / nr(Vp, axis=0).clip(1e-300)).max())
    def old():
        f_ = F + 100. * (Bt @ G); den = np.sqrt((f_**2).sum(0) + (G**2).sum(0)); nG = nr(G, axis=0); nG[nG == 0] = 1.; tree = lambda g: M.tree(g, y=False)[0]; u = tree(G); U = u + tree(G - pj(B @ u)); Q = None; H = []; k = 0
        while True:
            DU = R.dx(U); KU = R.dt(DU); rr = F - KU; p = pj(M.treeT(rr)); rr = rr - Bt @ p; v = pj(B @ U) - G; q = rr + 100. * (Bt @ (G - B @ U)); E = D0 - F.T @ U - U.T @ F + DU.T @ DU; z = p.T @ v; H.append(dict(whole=float((np.sqrt((q**2).sum(0) + (v**2).sum(0)) / den).max()), rows=float((nr(v, axis=0) / nG).max()), E=E, M=E + z + z.T, field=fld(U))); w = [h['whole'] for h in H]; j = next((i for i, x in enumerate(w) if x < 1e-8), None)
            if k >= a.steps or not np.isfinite(w[-1]) or w[-1] < 1e-10 or (j is not None and k >= j + 8): break
            Z = cyc(rr)
            if Q is not None:
                for _ in (0, 1): Z = Z - Q @ (Q.T @ R.dt(R.dx(Z)))
            Z = Z / nr(R.dx(Z), axis=0); r = np.linalg.qr(R.dx(Z), mode='r'); Q = sla.solve_triangular(r, Z.T, trans='T').T; U = U + Q @ (Q.T @ rr); k += 1
        return dict(score(H, D0), kept=W['kept_patch'] + W['kept_mesh'] + W['kept_tree'])
    def cellgraph():
        g = gs.Graph(Lf, S, M.lev[0].D, M.perm, M.rowd, sy.ends); assert g.F is not None, g.fail
        class O: pass
        s = O(); s.pj, s.B, s.BT = pj, B, Bt; s.sv, s.l = O(), O(); s.sv.cycle = cyc; s.l.Dx, s.l.Dty = R.dx, R.dt; fl = []
        def norms(F, G): s.fn = np.sqrt(((F + 100. * (Bt @ G))**2).sum(0) + (G**2).sum(0))
        def resid(U, p, KU): BU = B @ U; q = F - KU - Bt @ pj(p) + 100. * (Bt @ (G - BU)); w = G - pj(BU); fl.append(fld(U)); return float((np.sqrt((q**2).sum(0) + (w**2).sum(0)) / s.fn).max()), float('nan'), float((nr(w, axis=0) / np.where(nr(G, axis=0) > 0, nr(G, axis=0), 1.)).max())
        s.norms, s.resid = norms, resid; uses = [0]; m = O(); m.start = m.read = None
        def T(b): uses[0] += 1; return g.T(b)
        def Tt(b): uses[0] += 1; return g.Tt(b)
        m.T, m.Tt = T, Tt; _, _, H = more.graph_cg(s, F, G, m, 'back', a.steps, None, True); H = [dict(whole=h['whole'], rows=h['rows'], E=h['E'] + D0, M=h['M'] + D0, field=x) for h, x in zip(H, fl)]; b = g.bytes(); return dict(score(H, D0), uses=uses[0], map_bytes=int(b['factor'] + b['Q'] + 12 * g.C.nnz), kept=W['kept_patch'] + W['kept_mesh'] + int(b['factor'] + b['Q'] + 12 * g.C.nnz), cond=g.F.cond, badpivot=g.F.bad)
    def face(kind='tree', psi_=None, cycle=cyc, even=4):
        jm = X['jm'] = jmap.JMap(sy, kind); jm.even = even; _, H = jmap.loop(sy, jm, R.dx, R.dt, cycle, F, psi if psi_ is None else psi_, gm, D0, a.steps, Vp); b = jm.bytes(); return dict(score(H, D0), uses=jm.uses, most=jm.most, map_bytes=b, map_reads=jm.reads(), info=jm.info, kept=W['kept_patch'] + W['kept_mesh'] + sum(b.values()))
    if line and line != 'J': return dict(face(), patches=[len(l.pack[0]) - 1 for l in M.lev], longest=max(len(t) for t in M.lev[0].starcells))
    if line == 'J':
        if 'J' in arms: attempt('J', face)
        if 'P' in arms: attempt('P', lambda: face(even=0))
        if 'D' in arms:                                                        # control: the same balances sent along a forest that does not look at the capacities
            y = psi.copy(); raw = np.asarray(sy.W @ psi); o = np.random.default_rng(5).permutation(sy.m).astype(float); z = jmap.routed(sy, o + 1, raw)[0]; y[:, res['routed']] = z[:, res['routed']]; attempt('D', lambda: face(psi_=y))
        if 'C' in arms: attempt('C', lambda: face('cut'))
        return
    if 'old' in arms: attempt('old', old)
    if 'G' in arms: attempt('G', cellgraph)
def compact(line=False):
    """the store made cell by cell; the map reads the leaves' roots from it"""
    import cset
    class JSet(cset.CSet):
        def graph_factor(s, gs_):
            l, Lf = s.l, s.Lf; at = np.empty(l.M.nc, np.int64); at[s.leaf_of] = np.arange(l.M.nc); cols = [s.perm[l.lc[at[i]]].astype(np.int64) for i in range(l.M.nc)]; s.sy = faces.Faces(s.S, Lf, cols, lambda i: s.root(s.cv[at[i]])); s.jm = jmap.JMap(s.sy); s.sy.D = None
    t = time.process_time(); S, d = rig(); proj1(S); mg.KCUT = a.cut; JSet.extra = tuple(lines.sets(S)) if line else (); o = JSet(S, d, graph=True); Lf = o.Lf; F, psi, gm, G, D0 = loads(S, Lf, o.sy, o.jm.mp.cap); setup = time.process_time() - t; ref = o.D(X['U']) if 'U' in X else None
    _, H = jmap.loop(o.sy, o.jm, o.D, o.Dt, o.cycle, F, psi, gm, D0, a.steps, ref); b = o.jm.bytes(); z = lambda q: sum(v.nbytes for v in vars(q).values() if isinstance(v, np.ndarray)); lev = sum(z(q) for q in o.lev); g = dict(levels=int(lev), roots=int(sum(x.nbytes for x in o.g)), rows=int(12 * Lf.B.nnz), last=int(o.T0.nbytes)); dF = [float(abs(p - q).max() / max(abs(q).max(), 1e-300)) for p, q in zip((F, psi, gm), X['data'][:3])] if 'data' in X else None
    return dict(score(H, D0), uses=o.jm.uses, most=o.jm.most, map_bytes=b, store=g, kept=int(lev + g['roots'] + sum(b.values())), t_setup=setup, data_moved=dF)
def both():
    if any(k in arms for k in ('old', 'G')): plain(); gc.collect()
    if any(k in arms for k in 'JCPD') or a.ref and 'V' not in X: plain('J'); gc.collect()
    if 'K' in arms: attempt('K', compact)
    gc.collect()
    if 'X' in arms: attempt('X', lambda: plain('X'))
    gc.collect()
    if 'L' in arms: attempt('L', lambda: plain(True))
    gc.collect()
    if 'KL' in arms: attempt('KL', lambda: compact(True))
if a.mem:                                                                  # one form alone, after a small run that compiles everything: resident peak over the interpreter's own
    c1, n1 = c, a.case; c = scenes.case(a.mem); mass = 0.; a.case = a.mem; both(); c, a.case = c1, n1; mass = c.get('mass', 0.); X.clear(); mem.trim(); b0 = mem.status()['RSS']; mem.reset(); both(); m = mem.status(); save(); res['mem'] = dict(base=b0, peak=m['HWM'] - b0, now=m['RSS'] - b0); print('peak over base %.3e, base %.2e' % (res['mem']['peak'], b0))
else: both()
res['stage'] = 'done'; save()
