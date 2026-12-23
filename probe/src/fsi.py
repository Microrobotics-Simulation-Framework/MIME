"""C6d.soft: a soft disc in finite motion.  One lattice velocity for fluid and solid (plus the ridge at the moving interface); the solid's law is summed over material points that move with it.
Step (as motion.py): skew transport on the old space; geometry moved by the old velocity; one implicit step on the new space.
Solid law per reference area: G/2 (|F|^2 - 2 - 2 ln J) + lam/2 (ln J)^2, F' = (I + H) F, H = dt grad u.  ln J enters through the volume rows with compliance 1/lam (state from F, exact).
The non-quadratic parts (-G ln det(I+H), and ln det in the rows) are taken by a fixed-matrix iteration on the exact minimum: every matrix is SPD.
The solid's mass beyond the uniform density, rho_s - J a reference area, sits on the material points and carries their own old velocity."""
import json, sys, time
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from motion import *
from soft import enrich


class Blob:
    """closed curve through material markers, as a periodic spline r(angle) about their mean; phi = r - r(angle) serves as the interface's level function"""
    def __init__(s, P):
        s.P = P; s.c = P.mean(0); d = P - s.c; t = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); r = np.hypot(*d.T); s.f = CubicSpline(np.r_[t, t[0] + 2 * np.pi], np.r_[r, r[0]], bc_type='periodic'); s.t0 = t[0]; s.sw = False; z = np.linspace(0, 2 * np.pi, 1441); s.z = z; s.Z = s.pt(z)
    def pt(s, z): r = s.f(s.t0 + (z - s.t0) % (2 * np.pi)); return s.c + r[:, None] * np.stack([np.cos(z), np.sin(z)], 1)
    def dist(s, x): d = x - s.c; r = np.hypot(*d.T); return r - s.f(s.t0 + (np.arctan2(d[:, 1], d[:, 0]) - s.t0) % (2 * np.pi)), None
    def roots(s, ax, v):
        """points where coordinate ax equals each v: list of (index of v, other coordinate)"""
        A = s.Z[:, ax][None] - v[:, None]; I, K = np.nonzero(A[:, :-1] * A[:, 1:] < 0); a, b = s.z[K], s.z[K + 1]; fa = A[I, K]
        for _ in range(45): m = .5 * (a + b); fm = s.pt(m)[:, ax] - v[I]; k = fm * fa > 0; a = np.where(k, m, a); b = np.where(k, b, m)
        return I, s.pt(.5 * (a + b))[:, 1 - ax]
    def swapped(s): q = object.__new__(type(s)); q.__dict__.update(s.__dict__); q.sw = True; return q
    def vcut(s, x):
        I, y = s.roots(1 if s.sw else 0, x); o = np.argsort(I, kind='stable'); I, y = I[o], y[o]; n = np.bincount(I, minlength=len(x)); C_ = np.full((len(x), max(2, n.max() if len(n) else 2)), np.nan); C_[I, np.arange(len(I)) - np.r_[0, np.cumsum(n)][I]] = y; return tuple(C_.T)
    def xbreaks(s, ys): X = s.Z[:, 0]; i = np.flatnonzero(np.diff(np.sign(np.diff(np.r_[X[-2], X]))) != 0); return np.concatenate([s.roots(1, ys)[1], X[i]])


class Curve(Blob):
    """diagnosis: any closed curve, a periodic spline of the markers in their own label; signed distance by nearest point"""
    def __init__(s, P):
        s.P = P; s.c = P.mean(0); s.g = CubicSpline(2 * np.pi * np.arange(len(P) + 1) / len(P), np.r_[P, P[:1]], bc_type='periodic'); s.sw = False; s.z = z = np.linspace(0, 2 * np.pi, 2881); s.Z = s.g(z); s.tree = cKDTree(s.Z[:-1])
    def pt(s, z): return s.g(z)
    def dist(s, x):
        z = s.z[s.tree.query(x)[1]]
        for _ in range(3): d = x - s.g(z); t = s.g(z, 1); z = z + np.clip((d * t).sum(1) / (t * t).sum(1), -.01, .01)
        d = x - s.g(z); t = s.g(z, 1); return np.hypot(*d.T) * np.sign(d[:, 0] * t[:, 1] - d[:, 1] * t[:, 0]), None


def polar(R, nr, nt):
    g, w = GL[nr]; r = R * (g + 1) / 2; t = 2 * np.pi * (np.arange(nt) + .5) / nt; return (r[:, None, None] * np.stack([np.cos(t), np.sin(t)], 1)[None]).reshape(-1, 2), np.repeat(R / 2 * w * r * 2 * np.pi / nt, nt)


def run_soft(cid, off=0, dt=None, nr=16, nt=128, nm=96, nit=60, ntol=1e-5, ridge=1, log=False, dump=None, steps=None, curve='any', stiff=1., newton=1, **kw):
    opt = {**OPT, **kw}; opt.pop('adv'); c = C.CASES[cid]; dt = dt or c['dt']; box = c['box'].b; rho = c['rho']; G, lam = stiff * c['G'], stiff * c['lam']; N = steps or round(2 / dt); t0 = time.time(); cen = np.array([-1, -.5]); xq, wr = polar(C.R, nr, nt); xq = xq + cen; z = 2 * np.pi * np.arange(nm) / nm; mk = cen + C.R * np.stack([np.cos(z), np.sin(z)], 1); F = np.tile(np.eye(2), (len(xq), 1, 1))
    def space(xq, mk, extra=()):
        L = Lattice(*box, opt['h'], *C.OFFSETS[off]); S = Space(L, box, SIDES, [], ell=opt['ell']); B = (Curve if curve == 'any' else Blob)(mk); x, w = quad(L, box, [B, *extra], opt['nq'], opt['nc']); 
        if ridge: enrich(S, L, B, x)
        o = S.ops(x, w); q = S.ops(xq, wr); m = S.ops(mk)
        o.fl = B.dist(x)[0] >= 0; return S, L, B, o, q, m
    def rows(o, q): return (*frows(o)[:2], *q.rows(None, opt['rows'])[:2])
    def frows(o):
        i = np.flatnonzero(o.fl); s = object.__new__(Ops); s.S = o.S; s.x, s.w, s.mat, s.nf, s.T, s.dT, s.wv, s.dwv, s.cell, s.loc = [getattr(o, k)[i] for k in ('x', 'w', 'mat', 'nf', 'T', 'dT', 'wv', 'dwv', 'cell', 'loc')]; s.X0, s.Xx, s.Xy = o.X0[i], o.Xx[i], o.Xy[i]; return s.rows(None, opt['rows'])
    det = lambda A: A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]; ti = lambda A: np.stack([np.stack([A[:, 1, 1], -A[:, 1, 0]], 1), np.stack([-A[:, 0, 1], A[:, 0, 0]], 1)], 1) / det(A)[:, None, None]      # inverse transpose
    vol = lambda q, Cs, g: float(.5 * g @ np.linalg.lstsq(Cs, g, rcond=1e-13)[0])
    S, L, B, o, q, m = space(xq, mk); M = o.mass(rho); Bf, mf, Bs, ms = rows(o, q); s0 = SPD(M, sp.vstack([Bf, Bs]).tocsr(), np.r_[mf, ms], r=opt['r'], eps=opt['eps']); a = s0.solve(o.tval(rho * C.start_velocity(c, o.x)), np.zeros(len(mf) + len(ms)), tol=opt['tol']); uq = q.val(a)
    E, its, nits, spd, piv, Ek, Jr = [float(.5 * a @ (M @ a))], [], [], s0.spd, [s0.minpiv], [], []; grs, nsteps_, mass = [], [], []
    for n in range(N):
        ap = transport(o, a, rho, dt, opt, curves=[B]); xq = xq + dt * q.val(a); mk = mk + dt * m.val(a); Sn, Ln, Bn, on, qn, mn = space(xq, mk, (B,)); up = S.ops(on.x).val(ap)
        J = det(F); ex = wr * (c['rho_s'] - J); M = on.mass(rho); wq = qn.w; qn.w = ex; Mx = qn.mass(1.); qn.w = wq; muf = np.where(on.fl, C.MU, 0.); A = (M + Mx) / dt + on.visc(muf)
        g0 = on.tval(rho / dt * up) + np.concatenate([Z.T @ (ex / dt * uq[:, k]) for k, Z in ((0, qn.X0), (1, qn.X0))]); qn.w = wq
        FF = F @ F.transpose(0, 2, 1) + np.eye(2); r2 = [np.sqrt(wr * G * dt)[:, None] * v for v in np.linalg.cholesky(FF).transpose(2, 0, 1)]                       # |H F|^2 + |H|^2 = sum of squares
        Kc = sum((lambda D_: D_.T @ D_)(sp.diags(v[:, 0]) @ qn.Xx + sp.diags(v[:, 1]) @ qn.Xy) for v in r2); A = A + sp.block_diag([Kc, Kc], format='csr')
        Bf, mf, Bs, ms = rows(on, qn); Cs = qn.comp(np.full(len(wr), 1 / (lam * dt))); Pv = qn.Pv @ sp.diags(wr); lj = np.log(J); nf_ = len(mf); q_ = SPD(A, sp.vstack([Bf, Bs]).tocsr(), np.r_[mf, ms], sp.block_diag([sp.csr_matrix((nf_, nf_)), Cs], format='csr'), opt['r'], opt['eps']); an, p = np.zeros(Sn.n), None; H = np.zeros_like(F); si = 0
        if newton: an, q_, si, k, dl, gn = newton_step(on, qn, (M + Mx) / dt + on.visc(muf), g0, F, lj, wr, G, dt, Bf, mf, ms, Cs, opt, nit, ntol); H = dt * qn.grad(an); grs.append(gn); nsteps_.append(k + 1)
        for k in (range(nit) if not newton else [k]):                         # exact stationarity: P(F') and ln det(I+H); matrix fixed
            if newton: break
            Fi = ti(np.eye(2) + H); pq = np.zeros(len(wr)) if p is None else -qn.Pv.T @ (q_.sr * p)[nf_:]                       # solid pressure multiplier, + in tension
            R1 = G * ((np.eye(2) + H) @ F @ F.transpose(0, 2, 1) - Fi) - G * (H @ FF); R1 += pq[:, None, None] * -(Fi - np.eye(2))*1.; f = g0 - tg(qn, R1, wr)
            res = np.log(det(np.eye(2) + H)) - np.trace(H, axis1=1, axis2=2); a1 = q_.solve(f, np.r_[np.zeros(nf_), -(Pv @ (lj + res)) / dt], p=p, tol=opt['tol']); p = q_.p; si += q_.sweeps; H1 = dt * qn.grad(a1); dl = np.abs(H1 - H).max(); H = H1; an = a1
            if dl < ntol * max(np.abs(H).max(), 1e-12): break
        F = (np.eye(2) + H) @ F; J = det(F); S, L, B, o, q, m = Sn, Ln, Bn, on, qn, mn; a = an; uq = q.val(a); M_ = .5 * a @ (M @ a) + .5 * (ex * (uq ** 2).sum(1)).sum(); sc = q_.sr[nf_:]; g_ = sc * (Pv @ np.log(J)); C_ = (sp.diags(sc) @ Cs @ sp.diags(sc)).toarray() * dt
        E.append(float(M_ + (wr * G / 2 * ((F ** 2).sum((1, 2)) - 2 - 2 * np.log(J))).sum() + vol(q, C_, g_))); its.append(si); nits.append(k + 1); spd &= q_.spd; piv.append(q_.minpiv); Ek.append(float(M_)); mass.append(float(ex.sum() + rho * on.w[~on.fl].sum())); Jr.append([float(J.min()), float(J.max())])
        if dump is not None: dump.append(dict(x=xq.copy(), F=F.copy(), H=H.copy(), mk=mk.copy(), u=uq.copy(), um=m.val(a), mat=q.mat.copy(), cell=q.cell.copy(), sd=B.dist(xq)[0]))
        if log: print(n, 'E/E0 %.6f' % (E[-1] / E[0]), 'kin %.4f' % (M_ / E[0]), 'J', J.min().round(4), J.max().round(4), 'fixed-matrix its', k + 1, 'dl %.0e' % dl, 'solves', si, 'res %.0e' % q_.res[0], q_.spd, round(time.time() - t0), flush=True)
    return dict(case=cid, h=opt['h'], offset=off, dt=dt, E=E, W=[0.] * N, kinetic=Ek, J=Jr, step_residual=grs, solid_mass=mass, weights=float(wr.sum()), Jsum=float((wr * J).sum()), curve_area=float(on.w[~on.fl].sum()), spd=bool(spd), iters=int(max(its)), iters_mean=float(np.mean(its)), fixed_matrix_its=int(max(nits)), minpiv=float(min(piv)), unknowns=len(q_.i), end=xq.mean(0).tolist(), wall=time.time() - t0, opt=dict(opt, nr=nr, nt=nt, nm=nm, ridge=ridge, curve=curve, newton=newton))


def newton_step(on, qn, A0, g0, F, lj, wr, G, dt, Bf, mf, ms, Cs, opt, nit, ntol):
    """minimise the step's energy  1/2 a A0 a - g0 a + sum w G/2 (|(I+H)F|^2 - 2 ln det(I+H)) / dt + 1/2 g' C^-1 g,  g = int q ln J' / dt,  H = dt grad a,  subject to the fluid's volume rows.
    Every model is convex with the exact gradient (rows at the current H; metric FF' + AA' >= the true second derivative); halving until the energy falls with every det > 0."""
    I2 = np.eye(2); FF = F @ F.transpose(0, 2, 1); Pv = qn.Pv @ sp.diags(wr); P = Pv; nf_ = len(mf); s_ = np.where(ms > 0, 1 / np.sqrt(np.where(ms > 0, ms, 1)), 0); ev, V = np.linalg.eigh((sp.diags(s_) @ Cs @ sp.diags(s_)).toarray()); keep = ev > 1e-13 * ev.max(); Ci = (V[:, keep] / np.sqrt(ev[keep])).T * s_
    det = lambda A: A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    def phi(a, H):
        A = I2 + H; d = det(A)
        if not d.min() > 0: return np.inf
        g = Ci @ (Pv @ (lj + np.log(d))) / dt; AF = A @ F; return .5 * a @ (A0 @ a) - g0 @ a + (wr * G / 2 * ((AF ** 2).sum((1, 2)) - 2 * np.log(d))).sum() / dt + .5 * g @ g
    a = np.zeros(A0.shape[0]); H = np.zeros_like(F); e = phi(a, H); si = 0; p = None; C_ = sp.block_diag([sp.csr_matrix((nf_, nf_)), Cs], format='csr'); D = lambda v, X: sp.diags(v) @ X
    for k in range(nit):
        A = I2 + H; d = det(A); Fi = np.stack([np.stack([A[:, 1, 1], -A[:, 1, 0]], 1), np.stack([-A[:, 0, 1], A[:, 0, 0]], 1)], 1) / d[:, None, None]; Me = FF + Fi.transpose(0, 2, 1) @ Fi                      # A^-1 A^-T, on the derivative index
        r2 = [np.sqrt(wr * G * dt)[:, None] * v for v in np.linalg.cholesky(Me).transpose(2, 0, 1)]; Kc = sum((lambda Z: Z.T @ Z)(D(v[:, 0], qn.Xx) + D(v[:, 1], qn.Xy)) for v in r2); Bs = sp.hstack([P @ (D(Fi[:, i, 0], qn.Xx) + D(Fi[:, i, 1], qn.Xy)) for i in (0, 1)] + [sp.csr_matrix((len(ms), on.S.nU))], format='csr')
        q = SPD(A0 + sp.block_diag([Kc, Kc] + ([sp.csr_matrix((on.S.nU,) * 2)] if on.S.nU else []), format='csr'), sp.vstack([Bf, Bs]).tocsr(), np.r_[mf, ms], C_, opt['r'], opt['eps'])
        f = g0 - tg(qn, G * (A @ FF - Fi) - G * (H @ Me), wr); b = np.r_[np.zeros(nf_), -(Pv @ (lj + np.log(d) - (Fi * H).sum((1, 2)))) / dt]; a1 = q.solve(f, b, p=p, tol=opt['tol']); p = q.p; si += q.sweeps; da = a1 - a; dH = dt * qn.grad(da); dl = np.abs(dH).max(); t = 1.
        g_ = q.i; dec = da @ (q.A @ da) + float(((Ci @ (Bs @ da)) ** 2).sum())                                            # squared energy length of the full step: minus the slope along it
        while t > 1e-6:
            H1 = H + t * dH; e1 = phi(a + t * da, H1)
            if e1 <= e - 1e-4 * t * dec + 1e-10 * abs(e): break
            t /= 2
        a, H, e = a + t * da, H1, e1; TR.append((k, t, float(dl), float(dec), float(e), float(det(I2 + H).min())))
        if t == 1 and (dec < 1e-8 * abs(e) or dl < ntol * max(np.abs(H).max(), 1e-12)): break
    return a, q, si, k, dl, [float(dec / abs(e)), float(t), float(dl)]


TR = []


def tg(q, f, w): W = q.w; q.w = w; r = q.tgrad(f); q.w = W; return r


if __name__ == "__main__":
    r = run_soft(sys.argv[2], log=True, **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})); open(sys.argv[1], 'a').write(json.dumps(r) + "\n"); E = np.array(r['E']); print('E end/E0', E[-1] / E[0], 'E0', E[0], 'max rise/E0', np.diff(E).max() / E[0], {k: v for k, v in r.items() if k not in ('E', 'W', 'J', 'kinetic')})
