"""Bodies with a law of their own, small movements about a frozen geometry (eq 'linear'): one lattice field through fluid and solids, ridge functions at the faces between materials, displacement in the same space.
Backward Euler: rho (u - u_n)/dt = div s, d = d_n + dt u;  solid s = 2 G D(d) + lam div d I, fluid s = 2 mu D(u) - p I.  The multiplier y of the volume rows is lam div d in the solid (compliance 1/(lam dt)) and -p in the fluid."""
import numpy as np, scipy.sparse as sp, time
import geo as G, space as Sp, model as M
from solve import System
from front import cell_elements, cell_centres
OPT = dict(M.OPT, dt=.5, ridge=1, data=1, kinks=1, stop=1e-9, r=1e6)
def laws(case, B):
    """rho, G, lam of a soft body: from the body, else from the case"""
    z = {**case, **B}; nu = z.get('nu'); g = z.get('G'); lam = z.get('lam', None if nu is None else 2 * g * nu / (1 - 2 * nu)); return float(z.get('rho_s', z.get('rho', 1.))), float(g), float(lam)
def soft_sd(curves):
    """signed distance to the faces between two materials (all soft bodies' curves)"""
    P = np.concatenate(curves); st = np.cumsum([0] + [len(c) for c in curves]); return lambda X: G.sdist(P, st, np.ascontiguousarray(X))
class Kinks:
    """segments along the zero of the INTERPOLATED distance in every cut leaf cell, where the ridge has its kink: more edges for the quadrature to cut on"""
    def __init__(k, tr, m=8):
        c = np.flatnonzero(tr.leaf & (tr.ridge >= 0).any(1)); H = tr.h / 2. ** tr.lev[c]; o = tr.ij[c] * H[:, None]; t = np.arange(m + 1) / m; L = np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1); I = np.einsum('ia,jb,cab->cij', L, L, tr.sdn[c].reshape(-1, 3, 3)); P = []
        co = [(0, 0), (1, 0), (1, 1), (0, 1)]; V = np.stack([I[:, a:m + a, b:m + b] for a, b in co]); X = np.stack([np.stack(np.broadcast_arrays((np.arange(m)[:, None] + a) / m, (np.arange(m)[None] + b) / m), -1) for a, b in co])
        hit = np.full((4,) + V.shape[1:] + (2,), np.nan)
        for e in range(4):
            u, v = V[e], V[(e + 1) % 4]; x = (u > 0) != (v > 0)
            with np.errstate(all='ignore'): z = u / (u - v)
            hit[e][x] = (X[e][None] + z[..., None] * (X[(e + 1) % 4] - X[e])[None])[x]
        ok = ~np.isnan(hit[..., 0])
        for a in range(4):
            for b in range(a + 1, 4): q = np.argwhere(ok[a] & ok[b]); i = tuple(q.T); p, r = o[q[:, 0]] + hit[a][i] * H[q[:, 0], None], o[q[:, 0]] + hit[b][i] * H[q[:, 0], None]; l = np.hypot(*(r - p).T) > 1e-9 * H[q[:, 0]]; P.append(np.concatenate([np.zeros((int(l.sum()), 2)), p[l], r[l], np.zeros((int(l.sum()), 2))], 1))
        k.P = np.concatenate(P); k.bb = Sp.bbox(k.P)
def setup(case, pose, opt):
    s = M.Scene(case, pose, opt); g = s.geom(); C = s.cells(); tr = Sp.Tree(C, opt['h'])
    if opt['ridge'] and s.soft: tr.add_ridge(soft_sd([q for b in s.soft for q in s.body[b]['curves']]))
    Z = Sp.quadrature(tr, g, opt['qtol'], int(opt['ng']), extra=(Kinks(tr),) if tr.nr and opt['kinks'] else ()); return s, g, tr, s.ops(tr, g, *Z)
def cell_rows(o, cm, C):
    """front.cell_elements with the Q factors kept: -> elements, centres, project(strain data (N, 2, 2, L), mass data (N, 2, L)) = the data of every element's rows.
    The old state enters as DATA of the rows, not as a load on the coefficients: a load is divided by the pivots twice, and with pivots of 1e-10 its rounding grows from step to step"""
    from front import root
    L = root(C) * np.sqrt(o.W)[:, None, None]; c = np.sqrt(cm * o.W); E, Q = [], []; U = 2 * o.n + np.arange(o.nU)
    for g in range(len(o.gl)):
        s = slice(o.gp[g], o.gp[g + 1]); N = s.stop - s.start; b = slice(o.bp[g], o.bp[g + 1]); m = o.dp[g + 1] - o.dp[g]; v, x, y = (z[b].reshape(N, m) for z in (o.V, o.Gx, o.Gy)); z = np.zeros((N, m)); G_ = np.stack([np.hstack([x, z]), np.hstack([y, z]), np.hstack([z, x]), np.hstack([z, y])], 1); G_ = np.concatenate([G_, o.dT[s].reshape(N, 4, -1)], 2); A = np.concatenate([L[s] @ G_, c[s][:, None, None] * np.concatenate([np.stack([np.hstack([v, z]), np.hstack([z, v])], 1), o.T[s]], 2)], 1).reshape(6 * N, -1); q, r = np.linalg.qr(A); D = o.D[o.dp[g]:o.dp[g + 1]]; E.append((np.r_[D, D + o.n, U], r)); Q.append(q)
    def project(e, u): e = np.einsum('qrs,qsl->qrl', L, e.reshape(len(e), 4, -1)); z = np.concatenate([e, c[:, None, None] * u], 1); return [Q[g].T @ z[o.gp[g]:o.gp[g + 1]].reshape(len(Q[g]), -1) for g in range(len(Q))]
    return E, cell_centres(o.t, o.gl), project
def points(case, k='points'): return np.asarray(case[k], float)
def run(case, pose, mod=None, **kw):
    """one record a load case; all load cases of a pose are stepped together with one factor"""
    opt = {**OPT, **{'dt': case.get('dt', OPT['dt'])}, **kw}; t0 = time.time(); dt = opt['dt']; s, g, tr, o = setup(case, pose, opt); o.open = s.open; f = s.f; W, mat = o.W, o.mat; N = len(W); n2 = 2 * tr.n; n = n2 + o.nU; rho = np.full(N, float(case.get('rho', 1.))); mu = np.full(N, float(opt['mu'])); Gs, ci = np.zeros(N), np.zeros(N); names = list(case['motions']); L = len(names)
    for b in s.soft: m = mat == b; rho[m], Gs[m], l = laws(case, case['bodies'][b]); mu[m] = 0; ci[m] = 1 / l
    lab = np.where(mat < 0, 0, mat + 1); byrow = not opt['direct'] and opt['data']; el = cell_rows(o, rho / dt, M.dev(mu + Gs * dt)) if byrow else cell_elements(o, rho / dt, M.dev(mu + Gs * dt)); project = el[2] if byrow else None; el = el[:2]; B, mm = o.rows(lab); C = o.rcomp(ci / dt); fr = np.ones(n, bool); fr[n2:] = False; S = System(o.matrix(rho / dt, M.dev(mu + Gs * dt)) if opt['direct'] else None, B, mm, C, free=fr, rows=el); S.xr = cell_centres(tr, o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[o.r[0]]][np.unique(o.r[1], return_index=True)[1]])
    Mr = o.matrix(rho / dt, M.dev(0 * W)); Ks = o.matrix(0 * W, M.dev(Gs)); solid = o.rmat >= 1; Bs = sp.diags(np.repeat(solid, 3) * 1. / dt) @ B; dvb = [(sp.diags(np.repeat(o.rmat == b + 1, 3) * 1.) @ B)[::3].sum(0) for b in s.soft]                    # int div d over each solid: the sum of its rows '1'
    P = np.asarray(case['points'], float); op = s.ops(tr, g, f.X(P)); inv = np.argsort(op.order); x = f.x(o.X); beta = getattr(mod, 'BETA', 1.); times = np.asarray(case['times'], float); nt = int(round(times[-1] / dt)); a, d = np.zeros((n, L)), np.zeros((n, L)); p = p1 = None; R = [dict(motion=k, d=[], v=[], dA=[], times=times.tolist()) for k in names]; its = []; ok = True; res = 0.; end = s.endload(tr, g); fe = np.zeros(n)
    for k, v in end.items(): fe -= case.get('P_' + k, 0.) * v
    def load(k, t):
        F = np.zeros((N, 2))
        for b in s.soft:
            m = mat == b; i, q = mod.s4_load(case, k, x[m] - case['bodies'][b]['c'], t)
            if i == b: F[m] = f.v(np.asarray(q) / beta)
        return F
    tm = mod.T_LOAD / 2; pat = np.stack([o.tval(load(k, tm)) for k in names], 1); X0 = np.array([[.3, .4]]); amp = lambda k, t: (lambda u, v: float(np.linalg.norm(u) / np.linalg.norm(v)))(mod.s4_load(case, k, X0, t)[1], mod.s4_load(case, k, X0, tm)[1])                   # the loads are one pattern times a pulse
    for j in range(nt):
        t = (j + 1) * dt; q = fe[:, None] + pat * np.array([amp(k, t) for k in names]) + (0 if byrow else Mr @ a - Ks @ d); p2 = None if p is None else p if p1 is None else 2 * p - p1; p1 = p; 
        if opt['direct']: a, p = S.direct(q, -(Bs @ d)); S.iters, S.ok, S.least = 0, True, 0.; res = max(res, S.res)
        else: a, p = S.spd(-(Bs @ d), f=q, p0=p2, r=opt['r'], stop=opt['stop'], rows=(*el, project(np.stack([-(Gs / (mu + Gs * dt))[:, None, None] * o.grad(d[:, i]) for i in range(L)], 3), np.stack([o.val(a[:, i]) for i in range(L)], 2))) if byrow else el)
        d = d + dt * a; its.append(S.iters); ok &= S.ok
        if np.abs(times - t).min() < 1e-9 * max(1, t) + 1e-9:
            for i, r in enumerate(R): r['d'].append(f.w(op.val(d[:, i])[inv]).tolist()); r['v'].append(f.w(op.val(a[:, i])[inv]).tolist()); r['dA'].append([float((z @ d[:, i:i + 1])[0, 0]) for z in dvb])
    import resource
    for r in R: r.update(h=opt['h'], dt=dt, pose=list(map(float, pose)), levels=int(tr.K), K_max=int(opt['K_max']), unknowns=len(S.i), ridge_functions=int(tr.nr), rows=len(S.k), zeroed=o.zeroed, tiny=o.tiny, capped=s.stop['cells'], spd=not opt['direct'], residual=res, least_pivot=float(S.least), iters=int(max(its)), iters_mean=float(np.mean(its)), stop_reached=bool(ok), seconds=round(time.time() - t0, 1), solid_area=float(W[np.isin(mat, s.soft)].sum()), peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
    return R
