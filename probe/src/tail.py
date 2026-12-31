"""do the nearly flow-free motions hurt the solve? steps until the FLOW's energy error is 1e-2, 1e-3, 1e-4, 1e-6 (relative, in strain), for: unit diagonal, blocks,
and conjugate gradients on the unchanged energy with (energy + squared slope of div A) as helper only (here solved exactly)"""
import sys, os, numpy as np, time
from flow import *
import fade as fd
def cond(A, F):
    op = sla.LinearOperator(A.shape, matvec=F, dtype=float); return sla.eigsh(A, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0] * sla.eigsh(op, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0]
what, ns, am = sys.argv[1], [int(v) for v in sys.argv[2].split(',')], float(sys.argv[3])
def hist(K, b, P, ys, cap=6000, lev=(1e-2, 1e-3, 1e-4, 1e-6)):
    x = 0 * b; r = b.copy(); z = P(r); p = z.copy(); rz = r @ z; e0 = ys @ (K @ ys); out = []; best = 1
    for i in range(1, cap + 1):
        q = K @ p; a = rz / (p @ q); x += a * p; r -= a * q; z = P(r); n = r @ z; p = z + (n / rz) * p; rz = n
        d = x - ys; e = float(np.sqrt(abs(d @ (K @ d)) / e0)); best = min(best, e)
        while len(out) < len(lev) and e < lev[len(out)]: out.append(i)
        if len(out) == len(lev): break
    return out, best
for n in ns:
    t0 = time.time()
    if what == 'box': M, h = box(n, am); fl = FL
    if what == 'edge':
        fl = Edge(); s = np.linspace(-1, 1, 2 * n + 1); s = np.sign(s) * abs(s) ** am; z = np.linspace(0, 1, max(1, n // 2) + 1); M = Mesh(*lattice([s, s, z], lambda c: ~((c[:, 0] > 0) & (c[:, 1] < 0))))
    if what == 'fade':
        am = .15; os.environ['GAM'] = '0'; S, xt, f, _, K, told = fd.run(n, am, b=1., c=.5, cond=False, its=False, err=False); M, mk, nd = S.M, S.matrix, S.n; xt = np.where(np.isin(np.arange(nd), told), xt, 0)
    else: mk, nd = (lambda: assemble(M)), M.ndof()
    GAUGE[0] = 0; K = mk() if what != 'fade' else K
    if what != 'fade': told = M.skin(lambda P: np.ones(P.shape[:-1], bool)); xt = np.zeros(nd); xt[told] = M.interp(fl.A, fl.dA)[told]
    fr = np.setdiff1d(np.arange(nd), told)
    b = -(K @ xt)[fr]; Kf = K[fr][:, fr].tocsr(); s = 1 / np.sqrt(Kf.diagonal()); D = sp.diags(s); Ks = (D @ Kf @ D).tocsr(); bs = s * b; F = Fac(Ks); ys = F(bs); ys += F(bs - Ks @ ys); c = [cond(Ks, F)]; F.free()
    o = [hist(Ks, bs, lambda v: v, ys)]
    if what == 'fade': o.append('-')
    else: B = blockpre(Ks, fr, M.nv); o.append(hist(Ks, bs, lambda v: B @ v, ys))
    for g in (1., .01):
        GAUGE[0] = g; G = mk()[fr][:, fr]; dg = sp.diags(1 / np.sqrt(G.diagonal())); Gs = (dg @ G @ dg).tocsr(); Fh = Fac(Gs); c.append(cond(Gs, Fh)); R = (dg @ sp.diags(1 / s)).tocsr(); Fg = lambda v: R @ Fh(R @ v); o.append(hist(Ks, bs, Fg, ys, 2000)); Fh.free()
    print(f"{what} n {n} {am} free {len(fr)}: steps to 1e-2/-3/-4/-6: unit diagonal {o[0]}, blocks {o[1]}, helper with gauge 1 {o[2]}, gauge .01 {o[3]}; cond of the energy {c[0]:.1e}, of the helpers {c[1]:.1e} {c[2]:.1e} | {time.time()-t0:.0f} s", flush=True)
import resource; print("peak GiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
