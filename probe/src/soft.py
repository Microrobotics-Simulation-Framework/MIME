import json, sys, time
import numpy as np
from core import *
import cases as C


def enrich(S, L, B, x):
    """the ridge (F0's yes, 02:25): functions w_hat k psi_j, psi_j the bilinear hat of a vertex and k = I|sd| - |I sd|, I the lattice's own Q2 interpolant of the interface's distance.
    k is continuous, kinks on the (interpolated) face, fades as a cut fades and is EXACTLY zero in every cell whose nodes lie on one side; only functions that are exactly zero on x are dropped"""
    X = np.stack([a.ravel() for a in np.meshgrid(L.X0 + L.h / 2 * np.arange(2 * L.nx + 1), L.Y0 + L.h / 2 * np.arange(2 * L.ny + 1), indexing='ij')], 1); q = B.dist(X)[0]
    def cols(x, wh, dwh):
        idx, p, px, py, cell, loc = L.basis(x); Q = q[idx]; sg = np.sign((p * Q).sum(1)); one = (Q >= 0).all(1) | (Q <= 0).all(1); A = np.abs(Q); z = lambda b: np.where(one, 0., (b * A).sum(1) - sg * (b * Q).sum(1)); k, kx, ky = z(p), z(px), z(py); i, j = np.divmod(cell, L.ny); V = []
        for a in (0, 1):
            for b in (0, 1):
                fa, fb = .5 + (2 * a - 1) * loc[:, 0], .5 + (2 * b - 1) * loc[:, 1]; h_, hx, hy = fa * fb, (2 * a - 1) / L.h * fb, fa * (2 * b - 1) / L.h; f, fx, fy = wh * k, dwh[:, 0] * k + wh * kx, dwh[:, 1] * k + wh * ky
                V.append(((i + a) * (L.ny + 1) + j + b, f * h_, fx * h_ + f * hx, fy * h_ + f * hy))
        r = np.tile(np.arange(len(x)), 4); c = np.concatenate([v[0] for v in V]); return [sp.csr_matrix((np.concatenate([v[m] for v in V]), (r, c)), (len(x), (L.nx + 1) * (L.ny + 1))) for m in (1, 2, 3)]
    _, wh, dwh, *_ = S.fields(x); keep = np.flatnonzero(np.asarray(abs(cols(x, wh, dwh)[0]).sum(0)).ravel() > 0); S.ridge = lambda *a: [z[:, keep] for z in cols(*a)]; L.nn = S.nn0 + len(keep); S.n = 2 * L.nn + S.nU; return len(keep)


def run(cid, off=0, h=1.0, dt=0.5, nq=7, nc=10, ell=1.0, r=1e10, eps=1e-13, tol=1e-7, rows='m', ridge=1, same=False):
    """C4: one lattice field through fluid and solid; the material at a point only chooses the law.  Implicit midpoint; displacement lives in the same space (frozen geometry)."""
    c = C.CASES[cid]; box = c['box'].b; ox, oy = C.OFFSETS[off] if isinstance(off, int) else off; L = Lattice(*box, h, ox, oy); B0 = Seg(0, C.R, (0, 0)); t0 = time.time(); S = Space(L, box, [k for k, v in c['box'].sides.items() if v == 'v'], [], ell=ell)
    x, w = quad(L, box, [B0], nq, nc); k_ = enrich(S, L, B0, x) if ridge else 0; o = S.ops(x, w); P = S.ops(C.C4_POINTS)
    sol = B0.dist(x)[0] < 0; lab = sol.astype(int); load = sol | same; sol = sol & (not same); M = o.mass(np.where(sol, c['rho_s'], c['rho'])); Kf = o.visc(np.where(sol, 0, C.MU)); Ks = o.visc(np.where(sol, c['G'], 0))
    B, m, _ = o.rows(lab, rows); k = 2 / dt; A = k * M + Kf + Ks / k; Bs = o.P @ sp.diags(sol * 1.); q = SPD(A, B, m, o.comp(sol * k / c['lam']), r, eps); div = lambda a: np.trace(o.grad(a), axis1=1, axis2=2)
    pat = o.tval(np.where(load[:, None], C.c4_load(x, C.T_LOAD / 2, 1.0), 0)); u = np.zeros(S.n); d = u.copy(); p = None; rec = dict(case=cid, h=h, offset=off, dt=dt, d=[], v=[], dA=[], pA=[]); its = []
    dv = lambda a: (w * sol) @ np.trace(o.grad(a), axis1=1, axis2=2)
    for n in range(round(C.C4_TIMES[-1] / dt)):
        s = np.sin(np.pi * (n + .5) * dt / C.T_LOAD) ** 2 if (n + .5) * dt < C.T_LOAD else 0.
        um = q.solve(k * (M @ u) - Ks @ d + s * pat, -k * (Bs @ div(d)), p=p, tol=tol); p = q.p; its.append(q.sweeps); d = d + dt * um; u = 2 * um - u; t = (n + 1) * dt
        if min(abs(t - z) for z in C.C4_TIMES) < 1e-9: rec['d'].append(P.val(d).tolist()); rec['v'].append(P.val(u).tolist()); rec['dA'].append(float(dv(d)))
    rec.update(res=q.res[0], rows=rows, spd=q.spd, minpiv=float(q.minpiv), iters=int(max(its)), iters_mean=float(np.mean(its)), unknowns=len(q.i), wall=time.time() - t0, opt=dict(nq=nq, nc=nc, ell=ell, r=r, eps=eps)); return rec


if __name__ == "__main__":
    r = run(sys.argv[2], **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})); open(sys.argv[1], 'a').write(json.dumps(r) + "\n"); print({k: v for k, v in r.items() if k not in 'dvdApA'})
