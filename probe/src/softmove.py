"""BUILD25: soft bodies in finite motion.  The lattice field runs through them; material points carry the deformation gradient F and the mass beyond the fluid's; markers carry the face, rebuilt as a closed curve every step, so levels and ridge follow by the same rules.
W(F) = G/2 (|F|^2 - 2 - 2 ln J) + lam/2 (ln J)^2 per reference area.  Backward Euler, stationary point of the step's energy by the line-searched iteration of seats/move24/fsi3.py (newton_step), rewritten for this space."""
import numpy as np, scipy.sparse as sp, time, gc, json
import geo as G, space as Sp, model as M, motion as Mo
from solve import System
OPT = dict(Mo.OPT, ridge=1, kinks=1, mp=6, ds=.4, nit=200, ntol=1e-5)
det = lambda A: A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
def ti(A): return np.stack([np.stack([A[:, 1, 1], -A[:, 1, 0]], 1), np.stack([-A[:, 0, 1], A[:, 0, 0]], 1)], 1) / det(A)[:, None, None]
class Points:
    """the space at the material points (sorted by leaf cell): sparse values, gradients, the solid's rows"""
    def __init__(p, s, tr, g, x, w, b):
        o = p.o = s.ops(tr, g, x, np.ones(len(x)), mat=b); p.od = o.order; p.w = w[p.od]; o.W = p.w; p.V, p.G = Mo.sparse(o); _, p.m = o.rows(o.mat); q, inv, r, nr = o.r; k = np.arange(len(q)); p.P = sp.csr_matrix((np.concatenate([p.w[q] * r[j] for j in range(3)]), (np.concatenate([3 * inv + j for j in range(3)]), np.tile(q, 3))), (3 * nr, len(x)))
    def val(p, a): return np.stack([v @ a for v in p.V], 1)
    def grad(p, a): return np.stack([np.stack([p.G[i][d] @ a for d in (0, 1)], 1) for i in (0, 1)], 1)
    def tgrad(p, f): return sum(p.G[i][d].T @ (p.w * f[:, i, d]) for i in (0, 1) for d in (0, 1))
    def back(p, v): r = np.empty_like(v); r[p.od] = v; return r
def newton(A0, g0, q, F, lj, Gs, lam, dt, Bf, mf, fr, a00, opt):
    """minimise 1/2 a A0 a - g0 a + sum w G/2 (|(I + H) F|^2 - 2 ln det(I + H)) / dt + 1/2 c' C^-1 c, H = dt grad a, c = int row ln J' / dt, under the fluid's volume rows"""
    I2 = np.eye(2); n = len(g0); w = q.w; FF = F @ F.transpose(0, 2, 1); Cs = q.o.rcomp(1 / (lam * dt)); nf = len(mf); nr = len(q.m) // 3; sc = np.where(q.m > 0, 1 / np.sqrt(np.where(q.m > 0, q.m, 1)), 0); T = np.zeros((nr, 3, 3)); c_ = Cs.tocoo(); T[c_.row // 3, c_.row % 3, c_.col % 3] += c_.data; T = T * sc.reshape(-1, 3)[:, :, None] * sc.reshape(-1, 3)[:, None]; ev, V = np.linalg.eigh(T); iv = np.where(ev > 1e-13 * ev.max(), 1 / np.sqrt(np.where(ev > 0, ev, 1)), 0)
    Ci = lambda z: iv * np.einsum('gji,gj->gi', V, (sc * z).reshape(-1, 3)); C = sp.block_diag([sp.csr_matrix((nf, nf)), Cs], format='csr')
    def en(a, H):
        A = I2 + H; d = det(A)
        if not d.min() > 0: return np.inf
        c = Ci(q.P @ (lj + np.log(d))) / dt; return .5 * a @ (A0 @ a) - g0 @ a + (w * Gs / 2 * (((A @ F) ** 2).sum((1, 2)) - 2 * np.log(d))).sum() / dt + .5 * (c * c).sum()
    a = a00.copy(); H = dt * q.grad(a); e = en(a, H)
    if not np.isfinite(e): raise FloatingPointError('start of the step')
    res = 0.
    for k in range(int(opt['nit'])):
        A = I2 + H; d = det(A); Fi = ti(A); Me = FF + Fi.transpose(0, 2, 1) @ Fi; L = np.linalg.cholesky(Me); K = sp.csr_matrix((n, n))
        for i in (0, 1):
            for z in (0, 1): Z = sp.diags(np.sqrt(w * Gs * dt) * L[:, 0, z]) @ q.G[i][0] + sp.diags(np.sqrt(w * Gs * dt) * L[:, 1, z]) @ q.G[i][1]; K = K + Z.T @ Z
        Bs = q.P @ sum(sp.diags(Fi[:, i, z]) @ q.G[i][z] for i in (0, 1) for z in (0, 1)); S = System(A0 + K, sp.vstack([Bf, Bs]).tocsr(), np.r_[mf, q.m], C, free=fr); gg = Gs[:, None, None]
        f = g0 - q.tgrad(gg * (A @ FF - Fi) - gg * (H @ Me)); b = np.r_[np.zeros(nf), -(q.P @ (lj + np.log(d) - (Fi * H).sum((1, 2)))) / dt]; a1, p = S.direct(f, b, a00); S.free(); res = max(res, S.res); da = a1 - a; dH = dt * q.grad(da); dl = np.abs(dH).max(); t = 1.; dec = da @ ((A0 + K) @ da) + float((Ci(Bs @ da) ** 2).sum())
        while t > 1e-6:
            e1 = en(a + t * da, H + t * dH)
            if e1 <= e - 1e-4 * t * dec + 1e-10 * abs(e): break
            t /= 2
        a, H, e = a + t * da, H + t * dH, e1
        if t == 1 and (dec < 1e-8 * abs(e) or dl < opt['ntol'] * max(np.abs(H).max(), 1e-12)): break
    return a, H, dict(its=k + 1, step=t, dl=float(dl), dec=float(dec / max(abs(e), 1e-300)), res=float(res), n=len(S.i), Ci=Ci)
def run(case, pose, **kw):
    opt = {**OPT, **kw}; Mo.threads(int(opt['threads'])); t0 = time.time(); dt = float(opt['dt'] or case['dt']); steps = int(opt['steps'] or round(case['T'] / dt)); s = Mo.Moving(case, pose, opt); f = s.f; rho = float(case.get('rho', 1.)); mu = opt['mu']; nU = 3 * s.nr + 1
    if s.nr: raise NotImplementedError('soft and rigid pieces in one motion case')
    Vb = f.v(case.get('drift', (0., 0.))) if case.get('box_moves') else np.zeros(2); T = dt * steps; lo = np.minimum(s.lo, s.lo + Vb * T); hi = np.maximum(s.hi, s.hi + Vb * T); box0, open0 = s.box, s.open; laws = [__import__('soft').laws(case, B) for B in case['bodies']]
    # material points: Gauss points of a cut lattice under the body at rest; markers along each curve
    g = s.geom(); C0 = s.cells(); t_ = Sp.Tree(C0[:1], opt['h']); Z = Sp.quadrature(t_, g, 1., int(opt['mp'])); m = Z[3] >= 0; xq, wr, bq = Z[0][m], Z[1][m], Z[3][m]; mk = []
    for b, B in enumerate(s.body):
        for q in B['curves']:
            x = []
            for p in q:
                L = np.hypot(p[4] - p[2], p[5] - p[3]) if p[0] == 0 else p[4] * abs(p[6] - p[5]); n = max(2, int(np.ceil(L / opt['ds']))); z = np.arange(n) / n
                if p[0] == 0: x.append(p[2:4] + z[:, None] * (p[4:6] - p[2:4]))
                else: th = p[5] + z * (p[6] - p[5]) if p[7] > 0 else p[6] + z * (p[5] - p[6]); x.append(p[2:4] + p[4] * np.stack([np.cos(th), np.sin(th)], 1))
            mk.append((b, np.concatenate(x)))
    pts = f.X(np.asarray(case['points'], float)) if 'points' in case else np.zeros((0, 2)); Gs = np.array([l[1] for l in laws])[bq]; lam = np.array([l[2] for l in laws])[bq]; rs = np.array([l[0] for l in laws])[bq]; F = np.tile(np.eye(2), (len(xq), 1, 1))
    curves = lambda mk: [np.asarray(G.from_points(x)) for _, x in mk]
    def space(cv, t, gold=None, told=None):
        d = Vb * t; s.box = [(np.concatenate([G.move(q[k:k + 1], np.zeros(2), d, 0.) for k in range(len(q))]), v) for q, v in box0]; s.body = [dict(B, curves=[c for (i, _), c in zip(mk, cv) if i == b]) for b, B in enumerate(s.body)]
        g = s.geom(); tr = Sp.Tree(s.cells(ext=(lo, hi)), opt['h'])
        if opt['ridge']: tr.add_ridge(__import__('soft').soft_sd(cv))
        both = tr if told is None else Sp.union(tr, told); K_ = tuple(__import__('soft').Kinks(z) for z in (tr, told) if z is not None and z.nr and opt['kinks']); Z = Sp.quadrature(both, g, opt['qtol'], int(opt['ng']), extra=(() if gold is None else (gold,)) + K_, inside=True); return g, tr, s.ops(tr, g, Z[0], Z[1], mat=Z[3], F=Z[4])
    def ends(tr, g):
        out = []
        for n, p, q in s.open:
            t, w = np.polynomial.legendre.leggauss(6); L = np.hypot(*(q - p)); z = np.linspace(0, 1, 8 * int(np.ceil(L)) + 1); y = (z[:-1, None] + np.diff(z)[:, None] * (t + 1) / 2).ravel(); u = (q - p) / L; e = s.ops(tr, g, p + y[:, None] * (q - p), (np.diff(z)[:, None] * w / 2).ravel() * L, mat=np.full(len(y), -1)); out.append((e, np.array([-u[1], u[0]])))
        return out
    def parts(o): fl = o.mat == -1; Bf, mf = o.rows(np.where(fl, 0, -1)); return fl, Bf, mf
    cv = [q for B in s.body for q in B['curves']]; g, tr, o = space(cv, 0.); qn = Points(s, tr, g, xq, wr, bq); n = 2 * tr.n + nU; a = np.zeros(n); a[-1] = 1.; fr = np.ones(n, bool); fr[-1] = False; J = det(F); uq = np.zeros_like(xq); ex = wr * (rs - rho * J)
    if 'V0' in case and not opt['load']:
        import cases25; fl, Bf, mf = parts(o); Bs, ms = o.rows(np.where(fl, -1, o.mat)); A = o.matrix(np.full(len(o.W), rho), np.zeros((len(o.W), 4, 4))); S = System(A, sp.vstack([Bf, Bs]).tocsr(), np.r_[mf, ms], None, free=fr); a, p = S.direct(o.tval(rho * f.v(cases25.start_velocity(case, f.x(o.X)))), np.zeros(len(mf) + len(ms)), a); S.free()
    uq = qn.back(qn.val(a)); info = {}; Mk = lambda o, a, ex, uq: float(rho / 2 * (o.W @ (o.val(a) ** 2).sum(1)) + .5 * (ex * (uq ** 2).sum(1)).sum()); E, W, mass, Js, c, X, Fs, Ts, its, lev, nun = [Mk(o, a, ex, uq)], [], [float(ex.sum() + rho * o.W[o.mat >= 0].sum())], [], [], [], [], [], [], [tr.K], []; res = dec = 0.; tot = (wr * rs).sum(); k0 = 0; L_ = ('E', 'W', 'mass', 'Js', 'c', 'X', 'Fs', 'Ts', 'its', 'lev', 'nun', 'res', 'dec', 'info'); last = int(opt.get('upto') or steps); steps = min(steps, last); jm = lambda mk: np.concatenate([x for _, x in mk]); cut = np.cumsum([len(x) for _, x in mk])[:-1]; back = lambda y: [(b, x) for (b, _), x in zip(mk, np.split(y, cut))]
    if opt['load']:                                                                 # go on from a saved state: the two last geometries are built again from their markers
        z = np.load(opt['load']); m = json.loads(str(z['meta'])); assert m['dt'] == dt and m['pose'] == list(map(float, pose)), 'another run'; k0 = m['n']; E, W, mass, Js, c, X, Fs, Ts, its, lev, nun, res, dec, info = (m['v'][q] for q in L_); xq, uq, F, a, pts = (z[q] for q in ('xq', 'uq', 'F', 'a', 'pts')); J = det(F); go, tro, _ = space(curves(back(z['mko'])), m['t'] - dt); mk = back(z['mk']); g, tr, o = space(curves(mk), m['t'], go, tro)
        n = 2 * tr.n + nU
    for k in range(k0, steps):
        gc.collect(); mko = mk; t = (k + 1) * dt; ap = Mo.transport(s, tr, g, o, a, rho, dt, np.array([n - 1]), opt, info, ends(tr, g) if s.open else ()); xo, uo = xq, uq; at = lambda x: s.at(tr, g, x, a, mat=None); xq = xq + dt * uq; mk = [(b, x + dt * s.at(tr, g, x, a)) for b, x in mk]; pts = pts + dt * s.at(tr, g, pts, a) if len(pts) else pts
        go, tro, bo, xo_ = g, tr, s.body, s.box; cv = curves(mk); g, tr, on = space(cv, t, go, tro); mt = go.mat(on.X); mt[mt == -2] = -9; o_ = s.ops(tro, go, on.X, mat=mt); up = np.empty((len(on.X), 2)); up[o_.order] = o_.val(ap)
        n = 2 * tr.n + nU; q = Points(s, tr, g, xq, wr, bq); od = q.od; fr = np.ones(n, bool); fr[-1] = False; a0 = np.zeros(n); a0[-1] = 1.; fl, Bf, mf = parts(on); ex = wr * (rs - rho * J); A0 = on.matrix(np.full(len(on.W), rho / dt), M.dev(np.where(fl, mu, 0.))) + sum(v.T @ sp.diags(ex[od] / dt) @ v for v in q.V); g0 = on.tval(rho / dt * up) + sum(q.V[i].T @ (ex[od] / dt * uq[od, i]) for i in (0, 1)); w_ = 0.; el = s.endload(tr, g); P = {}
        for name, v in el.items(): pv = case.get('P_' + name, 0.); P[name] = pv(t) if callable(pv) else pv; g0 = g0 - P[name] * v
        a, H, z = newton(A0, g0, q, F[od], np.log(J)[od], Gs[od], lam[od], dt, Bf, mf, fr, a0, opt); F[od] = (np.eye(2) + H) @ F[od]; J = det(F); uq = q.back(q.val(a)); o = on; res = max(res, z['res']); dec = max(dec, z['dec']); its.append(z['its']); nun.append(z['n']); lev.append(tr.K)
        cc = z['Ci'](q.P @ np.log(J)[od]); vol = .5 * float((cc ** 2).sum()) / dt; El = float((wr * Gs / 2 * ((F ** 2).sum((1, 2)) - 2 - 2 * np.log(J))).sum()); E.append(Mk(o, a, ex, uq) + El + vol); W.append(float(-dt * sum(P[name] * (v @ a) for name, v in el.items()))); mass.append(float(ex.sum() + rho * on.W[on.mat >= 0].sum())); Js.append([float(J.min()), float(J.max())])
        cm = (wr * rs) @ xq / tot; c.append(f.x(cm).tolist()); X.append(f.x(pts).tolist()); du = (uq - uo) / dt * (wr * rs)[:, None]; Fs.append(f.w(du.sum(0)).tolist()); r = xq - cm; Ts.append(float((r[:, 0] * du[:, 1] - r[:, 1] * du[:, 0]).sum()))
        if opt.get('log') and k % int(opt['log']) == 0: print(k, 'E', E[-1], 'W', W[-1], 'J', np.round(Js[-1], 3), 'its', its[-1], 'step', z['step'], 'dec %.0e res %.0e' % (z['dec'], res), 'lev', tr.K, 'n', nun[-1], 'F', np.round(Fs[-1], 9), 'mass', round(mass[-1], 3), info, round(time.time() - t0), flush=True)
        if opt['budget'] and time.time() - t0 > opt['budget']: steps = k + 1; break
    if opt['save']: v = dict(zip(L_, (E, W, mass, Js, c, X, Fs, Ts, its, lev, nun, res, dec, info))); np.savez_compressed(opt['save'], xq=xq, uq=uq, F=F, a=a, pts=pts, mk=jm(mk), mko=jm(mko), meta=json.dumps(dict(n=steps, dt=dt, t=t, pose=list(map(float, pose)), v=v), default=float))
    import resource
    r = dict(motion='-', h=opt['h'], dt=dt, pose=list(map(float, pose)), K_max=int(opt['K_max']), levels=int(max(lev)), levels_least=int(min(lev)), unknowns=int(max(nun)), capped=int(s.stop['cells']), capped_at=[], spd=False, iters=int(max(its)), iters_mean=float(np.mean(its)), stop_reached=bool(max(its) < opt['nit']), residual=res, newton_decrement=dec, transport_residual=info.get('tres', 0), steps=steps, seconds=round(time.time() - t0, 1), peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), t=[(i + 1) * dt for i in range(steps)], E=E, W=W, mass=mass, J=Js, c=c, points=len(xq))
    if 'drift' in case: r.update(F_steps=Fs, T_steps=Ts, F=Fs, T=Ts)
    if len(pts): r['x'] = X
    return [r]
