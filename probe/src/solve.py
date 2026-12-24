"""Two routes for min s K s/2 + f s, C s = c. saddle: one indefinite solve (a check). prox: SPD solves only, to convergence.
prox: matrix H = K + eps I + r C'C, Cholesky (fails if not SPD). Multiplier updates y += r (C x - c), plain or with conjugate gradients on the multipliers
(accel: one H solve an iteration either way); an outer pass repeats it on the residual so that eps leaves no trace."""
import numpy as np
import scipy.sparse as sp
from pypardiso import PyPardisoSolver
def tri(A): A = sp.csr_matrix(sp.triu(A)); A.sort_indices(); return A
def factor(A, mtype):
    P = PyPardisoSolver(mtype=mtype); P.set_iparm(1, 1); P.set_iparm(2, 2); P.set_iparm(8, 2)
    if mtype == -2: P.set_iparm(10, 13); P.set_iparm(11, 1); P.set_iparm(13, 1); P.set_iparm(21, 1); P.set_iparm(24, 0)
    A = tri(A); P.factorize(A); return P, A, lambda b: P.solve(A, np.asfortranarray(b))
def system(p, U): f, c = p.rhs(U); K, C = p.reduce(); return K, C, -p.sc[:, None] * f[p.kS], p.rs[:, None] * c[p.kC]
nrm = lambda a: np.linalg.norm(a, axis=0)
def info(K, C, b, c, x, y): return dict(res=float((nrm(b - K @ x - C.T @ y) / np.maximum(np.maximum(nrm(b), nrm(K @ x)), 1e-300)).max()), row=float((nrm(c - C @ x) / np.maximum(nrm(c), 1e-300)).max()) if abs(c).max() > 0 else float(nrm(C @ x).max() / nrm(x).max()))
def saddle(p, U, eps=1e-10, delta=1e-12, ref=3):
    K, C, b, c = system(p, U); n, m = C.shape[1], C.shape[0]; P, A, sol = factor(sp.bmat([[K + eps * sp.eye(n), C.T], [C, -delta * sp.eye(m)]]), -2); x, y = np.zeros_like(b), np.zeros_like(c)
    B = sp.bmat([[K + eps * sp.eye(n), C.T], [C, -delta * sp.eye(m)]]).tocsr(); R = np.r_[b, c]; z = sol(R)
    for _ in range(ref): z = z + sol(R - B @ z)
    x, y = z[:n], z[n:]; P.free_memory(everything=True); return *p.back(x, y), info(K, C, b, c, x, y)
def prox(p, U, r=1e6, eps=1e-7, tol=1e-9, nmax=400, gram=True, accel=False, outer=3, watch=None):
    K, C, b, c = system(p, U); n = C.shape[1]; P, A, sol = factor(K + eps * sp.eye(n) + r * (C.T @ C), 2); x, y = np.zeros_like(b), np.zeros_like(c); tot, hist = 0, []; nc = nrm(c)
    if gram and accel:                                                    # metric of the multipliers: r I + (Gram matrix of the rows' own functions)^-1, both SPD
        S = sp.diags(p.rs); G = S @ p.G[p.kC][:, p.kC] @ S; gq = 1 / np.sqrt(G.diagonal()); G = sp.diags(gq) @ G @ sp.diags(gq) + 1e-12 * sp.eye(len(gq)); PG, _, sg = factor(G, 2); pre = lambda g: r * g + 2 * gq[:, None] * sg(gq[:, None] * g)
    else: PG = None; pre = lambda g: g
    for o in range(outer):
        rb, rc = b - K @ x - C.T @ y, c - C @ x; dx = sol(rb + r * (C.T @ rc)); nc = np.where(nrm(c) > 0, nc, nrm(dx) if o == 0 else nc); dy = np.zeros_like(y); g = C @ dx - rc; z = pre(g); d = z.copy(); gg = (g * z).sum(0)       # gradient of the dual
        for k in range(nmax):
            tot += 1; e = nrm(g) / nc; hist.append(float(e.max()))
            if watch: watch(tot, e, *p.back(x + dx, y + dy))
            if (e < tol).all(): break
            if accel:
                q = sol(C.T @ d); Sd = C @ q; al = np.where(gg > 0, gg / np.maximum((d * Sd).sum(0), 1e-300), 0); al = np.where(e < .1 * tol, 0, al); dy += al * d; dx -= al * q; g = g - al * Sd; z = pre(g); g2 = (g * z).sum(0); d = z + np.where(gg > 0, g2 / np.maximum(gg, 1e-300), 0) * d; gg = g2
            else: dy += r * g; dx -= sol(C.T @ (r * g)); g = C @ dx - rc; gg = (g * g).sum(0)
        x, y = x + dx, y + dy; i = info(K, C, b, c, x, y)
        if i['res'] < 1e-9 and i['row'] < 10 * tol: break
    if PG: PG.free_memory(everything=True)
    P.free_memory(everything=True); i.update(iters=tot, spd=True, hist=hist[:: max(1, len(hist) // 12)]); return *p.back(x, y), i
