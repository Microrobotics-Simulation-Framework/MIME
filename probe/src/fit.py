"""Second method for soft bodies in a plane fluid: one tensor grid of biquadratic quadrilaterals fitted to the bodies (cells carry a tag: fluid or body number), bilinear pressure in the fluid,
displacement-only solid on its rest shape, fluid grid moved with the faces by a weighted Laplace map. Time: two-stage diagonally implicit rule (stiffly accurate, second order), all unknowns
in one solve a stage, geometry taken at the stage itself. python fit.py OUT level=.. dt=.. cases=.."""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from pypardiso import PyPardisoSolver
import cas
g3 = np.sqrt(.6); GP = np.array([-g3, 0, g3]); GW = np.array([5, 8, 5]) / 9
def l2(x): return np.stack([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2], -1), np.stack([x - .5, -2 * x, x + .5], -1)
def tab(x, y): a, da = l2(x); b, db = l2(y); return np.einsum('qi,qj->qij', a, b).reshape(len(x), 9), np.stack([np.einsum('qi,qj->qij', da, b).reshape(len(x), 9), np.einsum('qi,qj->qij', a, db).reshape(len(x), 9)], 2)
QX, QY = np.repeat(GP, 3), np.tile(GP, 3); WQ = np.repeat(GW, 3) * np.tile(GW, 3); N, D = tab(QX, QY); L1 = np.stack([(1 - QX) * (1 - QY), (1 - QX) * (1 + QY), (1 + QX) * (1 - QY), (1 + QX) * (1 + QY)], 1) / 4; CO = np.array([0, 2, 6, 8])
def geom(x):
    J = np.einsum('qar,eac->eqcr', D, x); d = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    if not d.min() > 0: raise RuntimeError('grid folded')
    I = np.empty_like(J); I[..., 0, 0], I[..., 0, 1], I[..., 1, 0], I[..., 1, 1] = J[..., 1, 1] / d, -J[..., 0, 1] / d, -J[..., 1, 0] / d, J[..., 0, 0] / d; return np.einsum('qar,eqrc->eqac', D, I), d * WQ
def line(marks, lo, hi, d0, grow, cap, inner):
    """grid lines: marks (sorted) are kept; cells grow from d0 at every mark, both ways; inner: least number of cells between marks"""
    P = [lo, *marks, hi]; out = [lo]
    for i, (a, b) in enumerate(zip(P[:-1], P[1:])):
        A, B = i > 0, i < len(P) - 2; m = 2000; t = (np.arange(m) + .5) / m * (b - a); u = np.minimum(t if A else 1e9, b - a - t if B else 1e9); size = np.minimum(d0 + (grow - 1) * u, cap); c = np.r_[0, np.cumsum(1 / size)] * (b - a) / m; n = max(inner if A and B else 2, int(np.ceil(c[-1] - .05))); out += list(a + np.interp(np.arange(1, n + 1) / n * c[-1], c, np.linspace(0, b - a, m + 1)))
    return np.array(out)
class Fit:
    def __init__(s, C, level):
        s.C = C; q = level; d0, grow, cap, inner = C['d0'] * q, 1 + .45 * q ** .7, C['cap'] * q, int(round(4 / q)); xm, ym = C['marks']; lo, hi = -C['c'], C['L'] - C['c']; xs = line(xm, lo[0], hi[0], d0, grow, cap, inner); ys = line(ym, lo[1], hi[1], d0, grow, cap, inner); nx, ny = len(xs) - 1, len(ys) - 1; f = lambda z: np.sort(np.r_[z, (z[1:] + z[:-1]) / 2]); X, Y = np.meshgrid(f(xs), f(ys), indexing='ij'); s.S0 = np.stack([X.ravel(), Y.ravel()], 1); s.X = cas.place(C, s.S0); n = s.n = len(s.X); my = 2 * ny + 1
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'); o = (2 * i * my + 2 * j).ravel(); s.E = o[:, None] + (np.arange(3)[:, None] * my + np.arange(3)).ravel(); mid = np.stack([((xs[1:] + xs[:-1]) / 2)[i.ravel()], ((ys[1:] + ys[:-1]) / 2)[j.ravel()]], 1); tag = cas.tag(C, mid); s.tag = tag; F = s.F = s.E[tag < 0]; s.mid = mid
        gx, gy = np.arange(n) // my, np.arange(n) % my; wall = (gx == 0) | (gx == 2 * nx) | (gy == 0) | (gy == 2 * ny); s.free = np.flatnonzero(~wall); s.wall = wall; pc = F[:, CO]; u, k = np.unique(pc, return_inverse=True); s.P = k.reshape(pc.shape); s.np = len(u); s.So = [s.E[tag == b] for b in range(len(C['bodies']))]; s.all = np.concatenate(s.So); s.bn = np.unique(s.all)
        s.g0, s.w0 = geom(s.X[s.all]); bt = np.concatenate([np.full(len(q_), b) for b, q_ in enumerate(s.So)]); s.bt = bt; m0 = np.concatenate([mid[tag == b] for b in range(len(s.So))]); s.m0 = m0; mod = [cas.moduli(C, b, m0) for b in range(len(s.So))]; s.rho = np.array([b['rho'] for b in C['bodies']])[bt]; s.G = np.choose(bt, [q_[0] for q_ in mod]); s.lam = np.choose(bt, [q_[1] for q_ in mod]); T = s.all; m = np.einsum('e,eq,qa,qb->eab', s.rho, s.w0, N, N); s.Mb = s.mat(T, T, m, (n, n))
        s.fl = []                                       # loads at unit time factor: nodal, by body
        for b, B in enumerate(C['bodies']): e = bt == b; a = cas.load(C, b, np.einsum('qa,eac->eqc', N, s.S0[T[e]]).reshape(-1, 2)).reshape(e.sum(), 9, 2); f_ = np.zeros((n, 2)); np.add.at(f_, T[e], np.einsum('eq,qa,eqc->eac', s.rho[e][:, None] * s.w0[e], N, a)); s.fl.append(f_)
        s.v = cas.start(C)(s.X); s.v[wall] = 0; s.d = np.zeros((n, 2)); s.t = 0.
        gF, wF = geom(s.X[F]); ar = wF.sum(1); K = np.einsum('eq,eqac,eqbc->eab', wF / ar[:, None], gF, gF); K = s.mat(F, F, K, (n, n)); isb = np.zeros(n, bool); isb[s.bn] = True; s.fi = np.setdiff1d(np.unique(F), np.flatnonzero(isb | wall)); s.fb = np.intersect1d(np.unique(F), s.bn); s.lu = spl.splu(K[s.fi][:, s.fi].tocsc()); s.KB = K[s.fi][:, s.fb]
        s.parts = [cas.ends(C, b, m0) & (bt == b)[:, None] for b in range(len(s.So))]; s.log = [s.read()]
    def mat(s, A, B, K, sh): return sp.csr_matrix((K.ravel(), (np.repeat(A, B.shape[1], 1).ravel(), np.tile(B, A.shape[1]).ravel())), sh)
    def follow(s, d): d = d.copy(); d[s.fi] = s.lu.solve(-(s.KB @ d[s.fb])); return d
    def stage(s, vh, dh, h, t, v):
        """v = vh + h k, d = dh + h v on solids; dh also holds the grid's history; returns v, d, k"""
        n, F, fr = s.n, s.F, s.free; C = s.C; mu, rf = C['mu'], C['rhof']; p = getattr(s, 'p', np.zeros(s.np)); amp = [cas.beat(B, t) for B in C['bodies']]; fl = sum(a * f for a, f in zip(amp, s.fl)); idx = np.r_[fr, fr + n]; hist = []; AH = []
        for it in range(25):
            d = np.zeros((n, 2)); d[s.bn] = (dh + h * v)[s.bn]; d = s.follow(d); w = (d - dh) / h; x = s.X + d; g, q = geom(x[F]); a = np.einsum('qa,eac->eqc', N, (v - w)[F]); M = rf * np.einsum('eq,qa,qb->eab', q, N, N); Cc = rf * np.einsum('eqc,eqbc,eq,qa->eab', a, g, q, N, optimize=True); G = np.einsum('eq,eqac,eqbd->eacbd', q, g, g, optimize=True); Lp = G[:, :, 0, :, 0] + G[:, :, 1, :, 1]; A = M / h + Cc + mu * Lp; Ms = s.mat(F, F, M / h, (n, n)); As = s.mat(F, F, A, (n, n)); X = [[s.mat(F, F, mu * G[:, :, j, :, i], (n, n)) for j in (0, 1)] for i in (0, 1)]
            Bd = [s.mat(s.P, F, np.einsum('eq,qa,eqb->eab', q, L1, g[..., c]), (s.np, n)) for c in (0, 1)]; B = sp.hstack(Bd).tocsr(); fs, Ks = s.solid(d); Af = sp.bmat([[As + X[0][0], X[0][1]], [X[1][0], As + X[1][1]]]).tocsr(); mb = sp.block_diag([s.Mb, s.Mb]) / h; V = v.T.ravel(); r = fl.T.ravel() - fs - Af @ V - mb @ V + (Ms @ vh).T.ravel() + mb @ vh.T.ravel() + B.T @ p; rp = -(B @ V); K = (Af + mb + h * Ks).tocsr()[idx][:, idx]; Bi = B[:, idx]; S = sp.bmat([[K, -Bi.T], [Bi, sp.csr_matrix((s.np, s.np))]]).tocsr(); S = S + sp.diags(np.r_[np.zeros(len(idx)), np.full(s.np, 1e-300)]); S.sort_indices(); b = np.r_[r[idx], rp]; P = PyPardisoSolver(mtype=11); z = P.solve(S, b); z = z + P.solve(S, b - S @ z); P.free_memory(everything=True); dv = np.zeros(2 * n); dv[idx] = z[:len(idx)]; dv = dv.reshape(2, n).T; e = abs(dv).max() / max(abs(v).max(), 1e-12); hist.append(e); p = p + z[len(idx):]; new = v + dv
            AH.append((new, dv)); AH = AH[-4:]
            if len(AH) > 2: R = np.array([(AH[-1][1] - q_[1]).ravel() for q_ in AH[:-1]]).T; Z = np.array([(AH[-1][0] - q_[0]).ravel() for q_ in AH[:-1]]).T; new = new - (Z @ np.linalg.lstsq(R, dv.ravel(), rcond=1e-8)[0]).reshape(n, 2)
            v = new
            if e < 2e-8: break
        else: raise RuntimeError('stage not settled %.1e' % hist[-1])
        s.p = p; s.its = getattr(s, 'its', 0) + it + 1; d = np.zeros((n, 2)); d[s.bn] = (dh + h * v)[s.bn]; d = s.follow(d); return v, d
    def solid(s, d):
        T = s.all; g, w = s.g0, s.w0; Fd = np.eye(2) + np.einsum('eqac,ead->eqdc', g, d[T]); J = Fd[..., 0, 0] * Fd[..., 1, 1] - Fd[..., 0, 1] * Fd[..., 1, 0]
        if not J.min() > 0: raise RuntimeError('solid folded')
        H = np.empty_like(Fd); H[..., 0, 0], H[..., 0, 1], H[..., 1, 0], H[..., 1, 1] = Fd[..., 1, 1] / J, -Fd[..., 1, 0] / J, -Fd[..., 0, 1] / J, Fd[..., 0, 0] / J; G = s.G[:, None]; K1 = .1 * G; L = s.lam[:, None] - K1; a = -G + K1 * (J - 1) + L * np.log(J); P = G[..., None, None] * Fd + a[..., None, None] * H; f = np.zeros((2, s.n)); fe = np.einsum('eq,eqdc,eqac->ead', w, P, g, optimize=True); [np.add.at(f[c], T, fe[..., c]) for c in (0, 1)]
        h = np.einsum('eqac,eqdc->eqad', g, H); K = np.einsum('eq,eqad,eqbk->eadbk', w * (K1 * J + L), h, h, optimize=True) - np.einsum('eq,eqak,eqbd->eadbk', w * a, h, h, optimize=True); gg = np.einsum('eq,eqac,eqbc->eab', w * G, g, g, optimize=True); K[:, :, 0, :, 0] += gg; K[:, :, 1, :, 1] += gg; n = s.n; return f.ravel(), sp.bmat([[s.mat(T, T, K[:, :, i, :, j], (n, n)) for j in (0, 1)] for i in (0, 1)]).tocsr()
    def step(s, dt):
        c = 1 - np.sqrt(.5); v, d = s.v, s.d; h = c * dt; v1, d1 = s.stage(v, d, h, s.t + h, v); k1, w1 = (v1 - v) / h, (d1 - d) / h; vh, dh = v + dt * (1 - c) * k1, d + dt * (1 - c) * w1; s.v, s.d = s.stage(vh, dh, h, s.t + dt, v1); s.t += dt; s.log.append(s.read())
    def read(s):
        """a row: time; for each body centre, velocity, spin = angular momentum / inertia, turn of the far end less the near end (mass-weighted fits)"""
        o = [s.t]; T = s.all; at = lambda f: np.einsum('qa,eac->eqc', N, f[T]); x0, x, v = at(s.X), at(s.X + s.d), at(s.v); W = s.rho[:, None] * s.w0
        for b in range(len(s.So)):
            e = s.bt == b; w = W[e]; m = w.sum(); c = np.einsum('eq,eqc->c', w, x[e]) / m; V = np.einsum('eq,eqc->c', w, v[e]) / m; r, u = x[e] - c, v[e] - V; Lm = (w * (r[..., 0] * u[..., 1] - r[..., 1] * u[..., 0])).sum(); I = (w * (r ** 2).sum(-1)).sum(); an = []
            for k in (0, 1): e = s.parts[b][:, k]; w = W[e]; m = w.sum(); y0 = x0[e] - np.einsum('eq,eqc->c', w, x0[e]) / m; y = x[e] - np.einsum('eq,eqc->c', w, x[e]) / m; an.append(np.arctan2((w * (y0[..., 0] * y[..., 1] - y0[..., 1] * y[..., 0])).sum(), (w * (y0 * y).sum(-1)).sum()))
            o += [*c, *V, Lm / I, an[1] - an[0]]
        return [float(z) for z in o]
def run(name, level, dt, budget=2700.):
    t0 = time.time(); C = cas.case(name); s = Fit(C, level); stop = 'end'; n = int(round(C['T'] / dt)); s.its = 0
    for d in [dt / 8] * 8 + [dt] * (n - 1):              # the first step in eight parts: loads begin at once
        try: s.step(d)
        except RuntimeError as e: stop = repr(e)[:80]; break
        if time.time() - t0 > budget: stop = 'budget'; break
    return dict(case=name, level=level, dt=dt, stop=stop, log=s.log, nodes=s.n, passes=s.its / max(1, 2 * len(s.log) - 2), seconds=time.time() - t0)
if __name__ == '__main__':
    res = []
    for a in sys.argv[2:]:
        nm, lv, dt = a.split(':'); o = run(nm, float(lv), float(dt)); res.append(o); json.dump(res, open(sys.argv[1], 'w')); print(nm, lv, dt, o['stop'], 'nodes', o['nodes'], 'passes %.1f' % o['passes'], '%.0fs' % o['seconds'], np.round(o['log'][-1], 5).tolist(), flush=True)
