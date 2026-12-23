"""Bodies with a law of their own, small movements about a frozen geometry (eq 'linear'): one lattice field through fluid and solids, ridge functions at the faces between materials, displacement in the same space.
Backward Euler: rho (u - u_n)/dt = div s, d = d_n + dt u;  solid s = 2 G D(d) + lam div d I, fluid s = 2 mu D(u) - p I.  The multiplier y of the volume rows is lam div d in the solid (compliance 1/(lam dt)) and -p in the fluid."""
import numpy as np, scipy.sparse as sp, time
import geo as G, space as Sp, model as M
from solve import System
from front import cell_elements, cell_centres
OPT = dict(M.OPT, dt=.5, ridge=1, stop=1e-9, r=1e6)
def laws(case, B):
    """rho, G, lam of a soft body: from the body, else from the case"""
    z = {**case, **B}; nu = z.get('nu'); g = z.get('G'); lam = z.get('lam', None if nu is None else 2 * g * nu / (1 - 2 * nu)); return float(z.get('rho_s', z.get('rho', 1.))), float(g), float(lam)
def soft_sd(curves):
    """signed distance to the faces between two materials (all soft bodies' curves)"""
    P = np.concatenate(curves); st = np.cumsum([0] + [len(c) for c in curves]); return lambda X: G.sdist(P, st, np.ascontiguousarray(X))
def setup(case, pose, opt):
    s = M.Scene(case, pose, opt); g = s.geom(); C = s.cells(); tr = Sp.Tree(C, opt['h'])
    if opt['ridge'] and s.soft: tr.add_ridge(soft_sd([q for b in s.soft for q in s.body[b]['curves']]))
    Z = Sp.quadrature(tr, g, opt['qtol'], int(opt['ng'])); return s, g, tr, s.ops(tr, g, *Z)
def points(case, k='points'): return np.asarray(case[k], float)
def run(case, pose, mod=None, **kw):
    """one record a load case; all load cases of a pose are stepped together with one factor"""
    opt = {**OPT, **{'dt': case.get('dt', OPT['dt'])}, **kw}; t0 = time.time(); dt = opt['dt']; s, g, tr, o = setup(case, pose, opt); f = s.f; W, mat = o.W, o.mat; N = len(W); n2 = 2 * tr.n; n = n2 + o.nU; rho = np.full(N, float(case.get('rho', 1.))); mu = np.full(N, float(opt['mu'])); Gs, ci = np.zeros(N), np.zeros(N); names = list(case['motions']); L = len(names)
    for b in s.soft: m = mat == b; rho[m], Gs[m], l = laws(case, case['bodies'][b]); mu[m] = 0; ci[m] = 1 / l
    lab = np.where(mat < 0, 0, mat + 1); el = cell_elements(o, rho / dt, M.dev(mu + Gs * dt)); B, mm = o.rows(lab); C = o.rcomp(ci / dt); fr = np.ones(n, bool); fr[n2:] = False; S = System(o.matrix(rho / dt, M.dev(mu + Gs * dt)) if opt['direct'] else None, B, mm, C, free=fr, rows=el); S.xr = cell_centres(tr, o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[o.r[0]]][np.unique(o.r[1], return_index=True)[1]])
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
        t = (j + 1) * dt; q = fe[:, None] + pat * np.array([amp(k, t) for k in names]) + Mr @ a - Ks @ d; p2 = None if p is None else p if p1 is None else 2 * p - p1; p1 = p; 
        if opt['direct']: a, p = S.direct(q, -(Bs @ d)); S.iters, S.ok, S.least = 0, True, 0.; res = max(res, S.res)
        else: a, p = S.spd(-(Bs @ d), f=q, p0=p2, r=opt['r'], stop=opt['stop'], rows=el)
        d = d + dt * a; its.append(S.iters); ok &= S.ok
        if np.abs(times - t).min() < 1e-9 * max(1, t) + 1e-9:
            for i, r in enumerate(R): r['d'].append(f.w(op.val(d[:, i])[inv]).tolist()); r['v'].append(f.w(op.val(a[:, i])[inv]).tolist()); r['dA'].append([float((z @ d[:, i:i + 1])[0, 0]) for z in dvb])
    import resource
    for r in R: r.update(h=opt['h'], dt=dt, pose=list(map(float, pose)), levels=int(tr.K), K_max=int(opt['K_max']), unknowns=len(S.i), ridge_functions=int(tr.nr), rows=len(S.k), capped=s.stop['cells'], spd=not opt['direct'], residual=res, least_pivot=float(S.least), iters=int(max(its)), iters_mean=float(np.mean(its)), stop_reached=bool(ok), seconds=round(time.time() - t0, 1), solid_area=float(W[np.isin(mat, s.soft)].sum()), peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
    return R
