"""duelb.py CASE: duel.py, and then the multiplier loop's first stopped field put back into the rows by the graph map, energy read again.  three solvers on one system, compared at every step with a reference refined by double-double residuals.
old: the unchanged in-rows block loop. mult: conjugate gradients on K + r B'B inside a multiplier iteration (both by aug.py, run as it is, with --rule max). graph: start, read and put-back by the scalar graph map, repeated to rounding (graph_cg of more.py, as it is, on the same matrices and cycle).
Reads kept a step: whole residual, rows, energy matrix, energy with the multiplier term. Numbers only."""
import sys, json, os, time, argparse, numpy as np, scipy.sparse as sp
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--r', default='1e5'); A('--steps', type=int, default=60); A('--lim', type=int, default=135); A('--out', default='')
a = ap.parse_args(); os.makedirs('out', exist_ok=True); out = a.out or 'out/%s.json' % a.case
import sysb, poses, acases, dcases, fd, light, mot, mg, direct, refs, bx, whole, gs, ref, corr, more
nr = np.linalg.norm; c = dcases.case(a.case); mass = c['mass']; X = {}; t0 = time.time()
acases.case = lambda k: c
refs.drag = lambda *z, **k: float('nan')
Lt = light.Light
if 'throat' in c:
    import thr
    thr.patch(c['throat']); tb = light.build; light.Light = lambda *z: tb(None, c['L'], 3., 100., 1., c['ecc'])[0]; six_t = mot.six
    def six0(S, Lf):
        F, G, D0, net = six_t(S, Lf); F = 0 * F
        if not c['forced']:
            g = np.random.default_rng(78); nl = len(S.leaf); x = np.array([(S.org + S.h0 / 2.**k * (np.array(x) + .5))[0] for k, x in S.leaf]); one = S.one[::4]
            for q in range(4):
                y = g.standard_normal(4 * nl)
                for s in (x < 0, x >= 0): i = 4 * np.flatnonzero(s); y[i] -= one[s] * (one[s] @ y[i]) / (one[s] @ one[s])
                G[:, q] = S.proj(y / nr(y))
        return F, G, D0, net
    mot.six = six0
elif 'scene' in c:
    import c1, rigs
    light.Light = lambda *z: c1.Rig1(rigs.scene(**rigs.parse(c['scene'])), np.array([0., 0., 1.]))
else: light.Light = lambda a_, b_, *z: Lt(c['a'], c['b'], *z)
if mass:
    from mass1 import points
    root0 = fd.strain_root
    def local(s):
        Z, hk, org, C, R, lk, gx, gw, hx, hw, qx, qw, ownp, ee, a_, l_, z, deg, N, refd, rows, phi = s.arg; V = np.eye(6); V[3:] /= R[0]; P, W = np.empty((60000, 3)), np.empty(60000)
        for i in range(len(hk)):
            f, Y = points(org + hk[i] * Z[i], hk[i], C, R, lk, gx, gw, hx, hw, ownp[i], ee[i], a_[i], l_[i], z[i], deg[i], N[i], phi, V, P, W); r = np.linalg.qr(np.concatenate([f, Y[:, :, 0], Y[:, :, 1], Y[:, :, 2]], 1), mode='r'); k = len(r); D, L = np.zeros((3 * k, 81)), np.zeros((3 * k, 6))
            for d in range(3): D[d * k:(d + 1) * k, d::3] = r[:, :27]; L[d * k:(d + 1) * k] = r[:, 27 + 6 * d:33 + 6 * d]
            yield i, D, L
    def root(Rx):
        """the leaf roots of the energy with mass times the velocity's square added"""
        o = root0(Rx); s = sys._getframe(1).f_locals.get('s')
        if isinstance(s, bx.BLeaf):
            X['mf'] = np.zeros((len(o), 81, 6)); X['m0'] = np.zeros((6, 6)); X['ratio'] = []
            for i, D, L in local(s): X['ratio'].append(float(mass * (D**2).sum() / (o[i]**2).sum())); o[i] = np.linalg.qr(np.vstack([o[i], np.sqrt(mass) * D]), mode='r'); X['mf'][i] = mass * D.T @ L; X['m0'] += mass * L.T @ L
        return o
    fd.strain_root = root; six1 = mot.six
    def six2(S, Lf): F, G, D0, net = six1(S, Lf); return F - Lf.Gact.T @ X['mf'].reshape(-1, 6), G, D0 + X['m0'], net
    mot.six = six2
six3 = mot.six
def six4(S, Lf): r = six3(S, Lf); X['D0'] = r[2]; X['edge'] = mg.wet(S); return r
mot.six = six4
lu0 = direct.lu
def lu(S, Lf, F, G, shift=1e-7):
    D = Lf.D.tocsr()[:Lf.nk]; B = Lf.B.tocsr(); C = corr.Corr(D, B, corr.level(D, np.repeat(np.arange(Lf.nk // 81), 81), Lf.n), True, 1e-9); Y = ref.System(D, B, F, G, X['D0'], S.one); U, P, h = Y.refine(C, 25); u = U.f(); p = Y.pj(P).f()
    z = Y.resid(U, P)[0].f(); i = dict(ru=float((nr(z, axis=0) / nr(D.T @ (D @ u), axis=0)).max()), rp=h[-1]['rp'], dE=h[-1]['dE'], its=len(h), D=h[-1]['D'])
    try:                                                                   # how far the answer moves when the stored rows change in their last digit
        B2 = B.copy(); B2.data = B2.data * (1 + 2.**-53 * np.random.default_rng(5).choice([-1., 1.], len(B2.data))); C.Z = []; Y2 = ref.System(D, B2, F, G, X['D0'], S.one); _, _, h2 = Y2.refine(C, 25); i.update(moved=h2[-1]['D'], moved_res=[h2[-1]['ru'], h2[-1]['rp']])
    except Exception as e: i['moved_fail'] = str(e)[:80]
    C.free(); return (u, p), i
direct.lu = lu
src = open('aug.py').read(); assert src.count("del rec['E'], rec['Lg']; ") == 1; src = src.replace("del rec['E'], rec['Lg']; ", ''); b_ = 'rec[\'hist\'].append(q)'; assert src.count(b_) == 1; src = src.replace(b_, b_ + '; (q[0] < 1e-8 and rec.get(\'r\') is not None) and KEEP.setdefault(rec[\'r\'], U.copy())')     # the matrices of every step are kept for the reading
sys.argv = ['aug.py', a.case, '--only', 'both', '--rule', 'max', '--r', a.r, '--eta', '1e-3', '--steps', str(a.steps), '--lim', str(a.lim), '--out', out]
KEEP = {}; g = dict(__name__='aug', __file__='aug.py', KEEP=KEEP); exec(compile(src, 'aug.py', 'exec'), g)
res, S, Lf, M, F, G, D0, B, Bt, Dk, Dkt, K, pj, nG, LU = (g[k] for k in ('res', 'S', 'Lf', 'M', 'F', 'G', 'D0', 'B', 'Bt', 'Dk', 'Dkt', 'K', 'pj', 'nG', 'LU'))
res.update(mass=mass, a=c['a'], room=c['room'], kind=c.get('kind'), depth=c.get('depth'), forced=c.get('forced'), scene=c.get('scene'), throat=c.get('throat'))
if mass: res['mass_share'] = [float(np.median(X['ratio'])), float(max(X['ratio']))]
Dr = np.array(res['lu']['D']) if LU else np.full((6, 6), np.nan); sc = np.sqrt(np.outer(abs(np.diag(Dr)), abs(np.diag(Dr)))); worst = lambda e: float((abs(np.array(e) - Dr) / sc).max()) if np.isfinite(e).all() else None
if LU and 'moved' in res['lu']: res['data_moves'] = worst(res['lu']['moved'])
res['ref_scale'] = np.diag(Dr).tolist()
def reads(E, L, h):
    o = dict(hist=h, err=[worst(e) for e in E], errL=[worst(e) for e in L]); w = [x[0] for x in h]; f = lambda t: next((i for i, x in enumerate(h) if t(x)), None)
    o['stopA'] = f(lambda x: x[0] < 1e-8); o['stopB'] = f(lambda x: x[0] < 1e-8 and x[1] < 1e-10); o['floor'] = float(np.nanmin(w)) if len(w) else None; o['best'] = float(np.nanmin([x if x is not None else np.nan for x in o['errL']])) if len(w) else None; return o
R = {}
for k, v in res['runs'].items(): R[k] = reads(v.get('E', []), v.get('Lg', []), v.get('hist', [])); R[k].update(work=v.get('work'), outer=v.get('outer_at'), fail=v.get('fail'))
class O: pass
s = O(); s.pj, s.B, s.BT = pj, B, Bt; s.sv, s.l = O(), O(); s.sv.cycle = lambda r: mg.cyclec(M, r); s.l.Dx = lambda x: Dk @ x; s.l.Dty = lambda y: Dkt @ y
def norms(F, G): s.fn = np.sqrt(((F + 100. * (Bt @ G))**2).sum(0) + (G**2).sum(0))
def resid(U, p, KU): BU = B @ U; q = F - KU - Bt @ pj(p) + 100. * (Bt @ (G - BU)); w = G - pj(BU); return float((np.sqrt((q**2).sum(0) + (w**2).sum(0)) / s.fn).max()), float('nan'), float((nr(w, axis=0) / nG).max())
s.norms, s.resid = norms, resid; lines = []
try:
    GR = gs.Graph(Lf, S, M.lev[0].D, M.perm, M.rowd, X['edge']); assert GR.F is not None, GR.fail
    uses = [0]; m = O(); m.T = lambda b: (uses.__setitem__(0, uses[0] + 1), GR.T(b))[1]; m.Tt = lambda f: (uses.__setitem__(0, uses[0] + 1), GR.Tt(f))[1]; m.start, m.read = None, None
    res['graph'] = dict(sets=int(GR.nset), bad=GR.F.bad, least_pivot=GR.F.least, cond=GR.F.cond, bytes=GR.bytes(), read=int(2 * GR.F.nnz + GR.C.nnz + GR.Q.nnz + 2 * B.nnz))
    H = []
    try: _, _, H = more.graph_cg(s, F, G, m, 'back', a.steps, lambda t: lines.append(t), True); why = None
    except Exception as e: why = [type(e).__name__, str(e)[:160], lines[-3:]]
    R['graph'] = reads([D0 + h['E'] for h in H], [D0 + h['M'] for h in H], [[h['whole'], h['rows']] for h in H]); R['graph'].update(fail=why, uses=uses[0], steps=len(H) - 1, passes=H[0]['passes'] if H else None); w = dict(R['old']['work'] or {})
    if w: R['graph']['work'] = dict(w, tree=int(res['graph']['read'] * uses[0] / max(1, len(H))), kept_tree=int(sum(GR.bytes()[k] for k in ('factor', 'Q')) + 12 * GR.C.nnz))
except Exception as e: R['graph'] = dict(hist=[], fail=[type(e).__name__, str(e)[:160]])
res['back'] = {}
for r_, U in KEEP.items():
    q = []
    for t in range(4):
        V = Dk @ U; e = D0 - F.T @ U - U.T @ F + V.T @ V; q.append([worst((e + e.T) / 2), float((nr(pj(B @ U) - G, axis=0) / nG).max())]); U = U + GR.T(pj(G - B @ U))
    res['back']['%g' % r_] = q
print('put back', res['back'])
res['runs'] = R; res['stage'] = 'done'; res['wall'] = time.time() - t0; res['rss_gib'] = g['peak'](); json.dump(res, open(out, 'w'))
print(a.case, 'n', res['n'], 'piece %.0e' % res['piece_min'], 'ref', {k: res.get('lu', {}).get(k) for k in ('ru', 'rp', 'dE')}, 'data moves', res.get('data_moves'), 'room %.3f' % c['room'])
at = lambda q, k: None if q.get(k) is None else (q[k], '%.0e' % (q['err'][q[k]] or np.nan), '%.0e' % (q['errL'][q[k]] or np.nan))
for k, q in R.items(): print('  ', k, 'A', at(q, 'stopA'), 'B', at(q, 'stopB'), 'floor', q.get('floor'), 'best', q.get('best'), 'fail', q.get('fail'), 'uses', q.get('uses'), {x: y for x, y in (q.get('work') or {}).items() if x in ('sweep', 'mesh', 'tree', 'loop', 'kept_patch', 'kept_mesh', 'kept_tree')})
print('rss %.2f, %.0f s' % (res['rss_gib'], res['wall']))
