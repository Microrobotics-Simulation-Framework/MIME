"""flows with a known answer on tetrahedra alone: error, order, force, condition, solver steps"""
import numpy as np, sys, time, scipy.sparse as sp, scipy.sparse.linalg as sla
from wf import *

class Stokeslet:
    """slow flow of point forces F at places Y (outside the fluid)"""
    def __init__(s, F, Y): s.F, s.Y = np.atleast_2d(F).astype(float), np.atleast_2d(Y).astype(float)
    def _r(s, x, y): r = x - y; return r, 1 / np.linalg.norm(r, axis=-1)
    def A(s, x):
        o = 0
        for F, y in zip(s.F, s.Y): r, q = s._r(x, y); o = o + np.cross(F, r) * q[..., None] / 8 / np.pi
        return o
    def dA(s, x):
        o = 0
        for F, y in zip(s.F, s.Y):
            r, q = s._r(x, y); c = np.cross(F, r); X = np.einsum('kab,a->kb', EPS, F)
            o = o + (X * q[..., None, None] - c[..., :, None] * r[..., None, :] * q[..., None, None] ** 3) / 8 / np.pi
        return o
    def u(s, x):
        o = 0
        for F, y in zip(s.F, s.Y): r, q = s._r(x, y); o = o + (F * q[..., None] + (r @ F * q ** 3)[..., None] * r) / 8 / np.pi
        return o
    def gu(s, x):
        o = 0; I = np.eye(3)
        for F, y in zip(s.F, s.Y):
            r, q = s._r(x, y); f = r @ F; e = lambda a: a[..., None, None]
            o = o + (-F[:, None] * r[..., None, :] * e(q ** 3) + r[..., :, None] * F * e(q ** 3) + I * e(f * q ** 3) - 3 * e(f * q ** 5) * r[..., :, None] * r[..., None, :]) / 8 / np.pi
        return o
class Waves:
    """potential = real part of sum c exp(kappa.x)"""
    def __init__(s, c, k): s.c, s.k = np.atleast_2d(c).astype(complex), np.atleast_2d(k).astype(complex)
    def _s(s, x, f): return sum((np.exp(x @ k)[(...,) + (None,) * f(c, k).ndim] * f(c, k)).real for c, k in zip(s.c, s.k))
    def A(s, x): return s._s(x, lambda c, k: c)
    def dA(s, x): return s._s(x, lambda c, k: np.outer(c, k))
    def u(s, x): return s._s(x, lambda c, k: np.cross(k, c))
    def gu(s, x): return s._s(x, lambda c, k: np.outer(np.cross(k, c), k))
class Edge:
    """slow plane flow round a right-angled edge along z (body fills x>0, y<0), speeds zero on it"""
    def __init__(s):
        s.l = .5444837367824639; s.w = 1.5 * np.pi
    def f(s, th, d=0):
        l, w = s.l, s.w; a, b = 1 + l, 1 - l; c = np.cos(l * w)
        S = lambda k, d: k ** d * np.sin(k * th + d * np.pi / 2); C = lambda k, d: k ** d * np.cos(k * th + d * np.pi / 2)
        return S(a, d) * c / a - C(a, d) - S(b, d) * c / b + C(b, d)
    def D(s, x, order):
        """psi and its slopes by polar chain rule"""
        X, Y = x[..., 0], x[..., 1]; r = np.hypot(X, Y); r = np.maximum(r, 1e-300); th = np.arctan2(Y, X); th = np.where(th < -1e-9, th + 2 * np.pi, np.maximum(th, 0))
        m = s.l + 1; f = [s.f(th, d) for d in range(3)]; co, si = np.cos(th), np.sin(th)
        if order == 0: return r ** m * f[0]
        pr, pt = m * r ** (m - 1) * f[0], r ** (m - 1) * f[1]
        if order == 1: return np.stack([co * pr - si * pt, si * pr + co * pt, 0 * r], -1)
        q = r ** (m - 2); rr = m * (m - 1) * q * f[0]; rt = (m - 1) * q * f[1]; tt = q * (f[2] + m * f[0])
        xx = co * co * rr - 2 * co * si * rt + si * si * tt; yy = si * si * rr + 2 * co * si * rt + co * co * tt; xy = co * si * (rr - tt) + (co * co - si * si) * rt
        return xx, xy, yy
    def A(s, x): o = np.zeros(x.shape); o[..., 2] = s.D(x, 0); return o
    def dA(s, x): o = np.zeros(x.shape + (3,)); o[..., 2, :] = s.D(x, 1); return o
    def u(s, x): g = s.D(x, 1); return np.stack([g[..., 1], -g[..., 0], 0 * g[..., 0]], -1)
    def gu(s, x):
        xx, xy, yy = s.D(x, 2); o = np.zeros(x.shape + (3,)); o[..., 0, 0] = xy; o[..., 0, 1] = yy; o[..., 1, 0] = -xx; o[..., 1, 1] = -xy; return o

class Skin:
    """plane flow with a kink of the speed at z = 0: psi = z exp(-k|z|) sin(k x), turned about z by angle t"""
    def __init__(s, k=4., t=.4): s.k, s.d = k, np.array([np.cos(t), np.sin(t), 0]); s.e = np.array([-np.sin(t), np.cos(t), 0]); s.R = np.stack([s.d, np.array([0, 0, 1.])])
    def f(s, x):
        k, X, z = s.k, x @ s.d, x[..., 2]; E = np.exp(-k * abs(z)); g = z * E; g1 = (1 - k * abs(z)) * E; g2 = (-2 * k * np.sign(z) + k * k * z) * E; S, C = np.sin(k * X), np.cos(k * X)
        return g * S, np.stack([k * g * C, g1 * S], -1), np.stack([np.stack([-k * k * g * S, k * g1 * C], -1), np.stack([k * g1 * C, g2 * S], -1)], -1)
    def A(s, x): return s.f(x)[0][..., None] * s.e
    def dA(s, x): return s.e[:, None] * (s.f(x)[1] @ s.R)[..., None, :]
    def u(s, x): return np.einsum('ijk,...kj->...i', EPS, s.dA(x))
    def gu(s, x): h = s.R.T @ s.f(x)[2] @ s.R; return np.einsum('ijk,k,...jl->...il', EPS, s.e, h)
def rhs(M, fl, mass=0., n=4, batch=400):
    lam, w = tetrule(n); b = np.zeros(M.ndof())
    for a in range(0, M.nt, batch):
        sel = slice(a, min(a + batch, M.nt)); X, N, G, H = M.shape(sel, lam); W = M.svol[sel][:, :, None] * w
        g = fl.gu(X); D = g + np.swapaxes(g, -1, -2); e = np.einsum('nsq,nsqil,ijk,nsqflj->nkf', W * getattr(M, 'visc', np.ones(M.nt))[sel][:, None, None], D, EPS, H, optimize=True)
        if mass: e += mass * np.einsum('nsq,nsqi,ijk,nsqfj->nkf', W, fl.u(X), EPS, G, optimize=True)
        np.add.at(b, M.dofs(sel), e)
    return b

def blockpre(K, fr, nv):
    """inverse of the diagonal blocks: one a corner (12) and one an edge (6)"""
    I, J, V = [], [], []; K = K.tocsr(); lab = np.where(fr < 12 * nv, fr // 12, nv + (fr - 12 * nv) // 6)
    st = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]]); en = np.r_[st[1:], len(fr)]
    for a, b in zip(st, en):
        B = np.linalg.inv(K[a:b, a:b].toarray()); i = np.arange(a, b); I.append(np.repeat(i, b - a)); J.append(np.tile(i, b - a)); V.append(B.ravel())
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=K.shape)
def cg(K, b, P, tol=1e-10, cap=20000):
    x = np.zeros(len(b)); r = b.copy(); z = P(r); p = z.copy(); rz = r @ z; r0 = rz
    for i in range(1, cap + 1):
        q = K @ p; a = rz / (p @ q); x += a * p; r -= a * q; z = P(r); n = r @ z
        if n < tol ** 2 * r0: return x, i
        p = z + (n / rz) * p; rz = n
    return x, -cap
class Fac:
    def __init__(s, K):
        import pypardiso
        s.K = sp.triu(K, format='csr'); s.K.sort_indices(); s.p = pypardiso.PyPardisoSolver(mtype=-2); s.p.factorize(s.K)
    def __call__(s, b): return s.p.solve(s.K, np.asarray(b, float).reshape(-1)).ravel()
    def free(s): s.p.free_memory(everything=True)
def solve(K, told, xt, b=None, nv=None, cond=True, its=True, block=True):
    n = K.shape[0]; fr = np.setdiff1d(np.arange(n), told); x = np.zeros(n); x[told] = xt[told]
    r = -(K @ x) if b is None else b - K @ x; Kf = K[fr][:, fr].tocsr(); d = Kf.diagonal(); o = {'free': len(fr), 'nnz': Kf.nnz}
    keep = d > 0; s = 1 / np.sqrt(np.where(keep, d, 1)); Ks = (sp.diags(s) @ Kf @ sp.diags(s)).tocsr(); rs = s * r[fr]
    F = Fac(Ks); y = F(rs); y += F(rs - Ks @ y); x[fr] = s * y; o['resid'] = np.linalg.norm(rs - Ks @ y) / np.linalg.norm(rs)
    if cond:
        op = sla.LinearOperator(Ks.shape, matvec=F, dtype=float)
        lo = 1 / sla.eigsh(op, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0]; hi = sla.eigsh(Ks, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0]
        o['lmin'], o['cond'] = lo, hi / lo
    if its:
        y1, o['it'] = cg(Ks, rs, lambda v: v); o['cgerr'] = np.sqrt(abs((y1 - y) @ (Ks @ (y1 - y))) / abs(y @ (Ks @ y)))
        if block: B = blockpre(Ks, fr, nv); _, o['itb'] = cg(Ks, rs, lambda v: B @ v)
    F.free(); return x, o
def rigid(U, W=(0, 0, 0)):
    """potential of a rigid motion U + W x r: A = U x r / 2 + (W.r r - |r|^2 W) / 3 ... checked by its curl"""
    U, W = np.array(U, float), np.array(W, float)
    A = lambda x: .5 * np.cross(U, x) - .5 * W * (x ** 2).sum(-1, keepdims=True)
    dA = lambda x: np.broadcast_to(.5 * np.einsum('kab,a->kb', EPS, U), x.shape + (3,)) - W[:, None] * x[..., None, :]
    return A, dA      # curl(-|r|^2 W/2) = -(r x W) = W x r
def fmt(o): return ' '.join(f"{k} {v:.2e}" if isinstance(v, (float, np.floating)) else f"{k} {v}" for k, v in o.items())
def rate(a, b, h1, h2): return np.log(a / b) / np.log(h1 / h2)

def setgauge(h):
    import os
    g = float(os.environ.get('GAM', 0)) * h ** float(os.environ.get('GAMP', 0)); GAUGE[0] = g; return g
def box(n, am, mass=0., seed=1, cond=True):
    a = np.linspace(0, 1, n + 1); X, T = lattice([a, a, a]); M = Mesh(jitter(X, am, 1 / n, ((X > 1e-9) & (X < 1 - 1e-9)).all(1), seed), T)
    return M, 1 / n
FL = Stokeslet([[1, 2, -1.], [-2, 1, 1]], [[-.4, .3, .6], [.7, 1.45, .2]])
def shell(n, am, out=1.5, half=.5, seed=1):
    """box of half width out round a cube of half width half, n cells a cube side"""
    h = 2 * half / n; m = round(2 * out / h); a = np.linspace(-out, out, m + 1); X, T = lattice([a] * 3, lambda c: (abs(c) > half).any(1))
    free = (abs(X).max(1) < out - 1e-9) & (abs(X).max(1) > half + 1e-9)
    return Mesh(jitter(X, am, h, free, seed), T), h
on = lambda half: (lambda P: abs(abs(P).max(-1) - half) < 1e-9)
def report(tag, M, x, fl, o, t0, extra=''):
    e, dv = evalerr(M, x, fl.u, fl.gu); print(f"{tag} T {M.nt} speed {e[0]/e[2]:.3e} strain {e[1]/e[3]:.3e} div {dv:.0e} {extra} share {M.flam[~M.bf].min():.3f} | {fmt(o)} | {time.time()-t0:.0f} s", flush=True); return e[0] / e[2], e[1] / e[3]
if __name__ == "__main__":
    import resource
    what, ns, am = sys.argv[1], [int(v) for v in sys.argv[2].split(',')], float(sys.argv[3]) if len(sys.argv) > 3 else 0.
    for n in ns:
        t0 = time.time()
        if what == 'box':
            M, h = box(n, am); g = setgauge(h); K = assemble(M); told = M.skin(lambda P: np.ones(P.shape[:-1], bool)); x, o = solve(K, told, M.interp(FL.A, FL.dA), nv=M.nv); report(f"box n {n} jit {am} gauge {g:.1e}", M, x, FL, o, t0)
        if what in ('cube', 'drag'):
            M, h = shell(n, am); g = setgauge(h); K = assemble(M); sk, wl = M.skin(on(.5)), M.skin(on(1.5)); told = np.union1d(sk, wl); F = np.array([1., .5, -.7]); fl = Stokeslet(F, [.1, .05, -.08])
            xt = np.zeros(M.ndof())
            if what == 'cube': xt = M.interp(fl.A, fl.dA)
            else: xt[sk] = M.interp(*rigid((1, 0, 0)))[sk]
            x, o = solve(K, told, xt, nv=M.nv); r = K @ x; f = []
            for i in range(3): y = M.interp(*rigid(np.eye(3)[i])); f.append(r[sk] @ y[sk])
            f = np.array(f)
            if what == 'cube': report(f"cube n {n} jit {am} gauge {g:.1e}", M, x, fl, o, t0, f"force err {np.linalg.norm(f-F)/np.linalg.norm(F):.3e}")
            else: print(f"drag n {n} jit {am} gauge {g:.1e} T {M.nt} force {f[0]:.6f} {f[1]:.1e} {f[2]:.1e} energy {x@r:.6f} | {fmt(o)} | {time.time()-t0:.0f} s", flush=True)
        if what == 'edge':      # am = grading power (1: equal cells)
            fl = Edge(); s = np.linspace(-1, 1, 2 * n + 1); s = np.sign(s) * abs(s) ** am; z = np.linspace(0, 1, max(1, n // 2) + 1)
            X, T = lattice([s, s, z], lambda c: ~((c[:, 0] > 0) & (c[:, 1] < 0))); M = Mesh(X, T); g = setgauge(1 / n); K = assemble(M); told = M.skin(lambda P: np.ones(P.shape[:-1], bool))
            x, o = solve(K, told, M.interp(fl.A, fl.dA), nv=M.nv); report(f"edge n {n} grade {am} gauge {g:.1e} smallest/largest cell {np.diff(s).min():.1e} {np.diff(z)[0]:.2f}", M, x, fl, o, t0)
        if what == 'thin':      # am = thickness of the layer; n cells along and across a sheet 1 x 1 x 4 am
            jt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.; a = np.linspace(0, 1, n + 1); X, T = lattice([a, a, a]); inn = ((X > 1e-9) & (X < 1 - 1e-9)).all(1)
            X = jitter(X, jt, 1 / n, inn) * [1, 1, 4 * am]; M = Mesh(X, T); fl = Waves([[1, .5j, .3 * am], [.4j, 1, -.2 * am]], [[2j, 1.5j, -1 / am], [1j, -2.5j, -.7 / am]])
            for mass in (0., 1 / am ** 2):
                t0 = time.time(); K = assemble(M, mass); told = M.skin(lambda P: np.ones(P.shape[:-1], bool)); x, o = solve(K, told, M.interp(fl.A, fl.dA), rhs(M, fl, mass), nv=M.nv)
                report(f"thin n {n} layer {am} cells 1:{1/(4*am):.0f} jit {jt} inertia {mass:.0e}", M, x, fl, o, t0)
        if what == 'skin':      # soft body below z = 0 (am times as stiff), its skin on the faces; 4th word: share of the shaking applied across the skin (planted)
            jt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.; a = np.linspace(-.5, .5, 2 * n + 1); X, T = lattice([a[::1]] * 3); h = 1 / (2 * n); J = np.random.default_rng(1).uniform(-1, 1, X.shape) * .2 * h * (abs(X) < .5 - 1e-9)
            J[abs(X[:, 2]) < 1e-9, 2] *= jt; M = Mesh(X + J, T); M.visc = np.where(M.P[:, :, 2].mean(1) < 0, am, 1.); fl = Skin(); g = setgauge(h); K = assemble(M); told = M.skin(lambda P: np.ones(P.shape[:-1], bool))
            x, o = solve(K, told, M.interp(fl.A, fl.dA), rhs(M, fl), nv=M.nv); report(f"skin n {2*n} stiff {am:.0e} off-face {jt} gauge {g:.1e}", M, x, fl, o, t0)
    print("peak GiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
