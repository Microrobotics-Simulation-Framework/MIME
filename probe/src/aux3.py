"""3-D toy: flow = curl(S a), S = sin^2 (a smooth factor that vanishes with its slope on parallel planes),
a = periodic quadratic lattice splines, three components. Energy = integral of |grad u|^2.
Solver: conjugate gradients with an additive helper (2x2x2 patches on every level of nested lattices).
Prints, for several loads, the energy error after every step and the energy found at each Ritz value.
Use: python aux3.py n m1 m2 m3 shift_in_cells [maxit] [hess]
"""
import sys, json, time
import numpy as np
import scipy.sparse as sp

def b1d(t):
    return (np.array([(1 - t) ** 2 / 2, (-2 * t * t + 2 * t + 1) / 2, t * t / 2]),
            np.array([-(1 - t), 1 - 2 * t, t]), np.array([1 + 0 * t, -2 + 0 * t, 1 + 0 * t]))

EPS = np.zeros((3, 3, 3))
for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    EPS[i, j, k] = 1; EPS[i, k, j] = -1

def factor(X, m, c):
    """S, grad S, Hess S at points X (..., 3)."""
    th = np.pi * (X @ m - c)
    S = np.sin(th) ** 2
    g = np.pi * np.sin(2 * th)[..., None] * m
    H = 2 * np.pi ** 2 * np.cos(2 * th)[..., None, None] * np.outer(m, m)
    return S, g, H

def loads(X, m, c, h):
    """Three body forces at points X: smooth, and one living within half a cell of the wall."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    tp = 2 * np.pi
    f = np.stack([np.sin(tp * (y + .13)) * np.cos(tp * (z - .2)) + .5 * np.cos(tp * (2 * z + x + .4)),
                  np.cos(tp * (x + .31)) * np.sin(tp * (z + .07)) + .3 * np.sin(tp * (2 * x - y)),
                  np.sin(tp * (x - y + .22)) + .4 * np.cos(tp * (y + 2 * x + .1)) * np.sin(tp * z)], -1)
    th = np.pi * (X @ m - c)
    d = np.sin(th) / (np.pi * np.linalg.norm(m))          # about the distance to the wall
    near = np.exp(-(d / (0.5 * h)) ** 2)[..., None]
    return {"smooth": f, "nearwall": f * near}

def assemble(n, m, c, nq=4, chunk=512, hess=False):
    h = 1.0 / n
    gx, gw = np.polynomial.legendre.leggauss(nq)
    t = (gx + 1) / 2; w1 = gw / 2
    B0, B1, B2 = b1d(t)                    # (3, nq)
    B1 = B1 / h; B2 = B2 / h ** 2
    def ten(a, b, cc):                     # (27, nq^3)
        return np.einsum('aq,br,cs->abcqrs', a, b, cc).reshape(27, -1)
    N = ten(B0, B0, B0)
    dN = np.stack([ten(B1, B0, B0), ten(B0, B1, B0), ten(B0, B0, B1)])            # (3,27,Q)
    HN = np.empty((3, 3, 27, nq ** 3))
    HN[0, 0] = ten(B2, B0, B0); HN[1, 1] = ten(B0, B2, B0); HN[2, 2] = ten(B0, B0, B2)
    HN[0, 1] = HN[1, 0] = ten(B1, B1, B0); HN[0, 2] = HN[2, 0] = ten(B1, B0, B1); HN[1, 2] = HN[2, 1] = ten(B0, B1, B1)
    T = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3)          # (Q,3)
    wq = np.einsum('q,r,s->qrs', w1, w1, w1).ravel() * h ** 3
    cells = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing='ij'), -1).reshape(-1, 3)
    al = np.stack(np.meshgrid(*(np.arange(3),) * 3, indexing='ij'), -1).reshape(-1, 3)   # (27,3)
    nd = 3 * n ** 3
    K = sp.csr_matrix((nd, nd))
    rhs = None
    for s in range(0, len(cells), chunk):
        ce = cells[s:s + chunk]
        X = (ce[:, None, :] + T[None]) * h                                         # (C,Q,3)
        S, g, H = factor(X, m, c)
        # Hessian of S*N: (C,Q,3,3,27)
        Hs = (H[..., None] * N.T[None, :, None, None, :]
              + g[:, :, :, None, None] * dN.transpose(2, 0, 1)[None, :, None, :, :]
              + g[:, :, None, :, None] * dN.transpose(2, 0, 1)[None, :, :, None, :]
              + S[..., None, None, None] * HN.transpose(3, 0, 1, 2)[None])
        if hess:   # control: every second derivative of every component charged (gradients are no longer free)
            G = np.einsum('ik,cqlja->cqljika', np.eye(3), Hs).reshape(len(ce), len(wq), 9, 3, 3, 27)
            wq_ = wq
        else:
            G = np.einsum('ijk,cqlja->cqlika', EPS, Hs)                            # d_l u_i from (k, a)
        M = (G * np.sqrt(wq)[None, :, None, None, None, None]).reshape(len(ce), -1, 81)
        Ke = np.einsum('cpa,cpb->cab', M, M, optimize=True)
        gl = ((ce[:, None, :] + al[None]) % n) @ np.array([n * n, n, 1])           # (C,27)
        dof = (np.arange(3)[None, :, None] * n ** 3 + gl[:, None, :]).reshape(len(ce), 81)
        K = K + sp.coo_matrix((Ke.ravel(), (np.repeat(dof, 81, 1).ravel(), np.tile(dof, (1, 81)).ravel())),
                              shape=(nd, nd)).tocsr()
        # loads: u_i from (k,a) = eps_ijk d_j (S N)
        dSN = g[..., None] * N.T[None, :, None, :] + S[..., None, None] * dN.transpose(2, 0, 1)[None]   # (C,Q,3,27)
        U = np.einsum('ijk,cqja->cqika', EPS, dSN)
        F = loads(X, m, c, h)
        if rhs is None: rhs = {k: np.zeros(nd) for k in F}
        for k, f in F.items():
            be = np.einsum('cqi,cqika,q->cka', f, U, wq).reshape(len(ce), 81)
            np.add.at(rhs[k], dof.ravel(), be.ravel())
    return K, rhs

def prolong(nc):
    """Quadratic periodic splines, lattice nc -> 2 nc, three components."""
    r = np.arange(nc)
    rows = np.concatenate([2 * r, 2 * r, 2 * r + 1, 2 * r + 1])
    cols = np.concatenate([(r - 1) % nc, r, r, (r + 1) % nc])
    # fine spline 2i   = 1/4 c_{i-1} + 3/4 c_i ; fine 2i+1 = 3/4 c_i + 1/4 c_{i+1}   (index = first cell of support)
    vals = np.concatenate([.25 + 0 * r, .75 + 0 * r, .75 + 0 * r, .25 + 0 * r])
    P1 = sp.coo_matrix((vals, (rows, cols)), shape=(2 * nc, nc)).tocsr()
    P3 = sp.kron(sp.kron(P1, P1), P1)
    return sp.kron(sp.identity(3), P3).tocsr()

class Patches:
    def __init__(s, K, n):
        I = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing='ij'), -1).reshape(-1, 3)
        o = np.stack(np.meshgrid(*(np.arange(2),) * 3, indexing='ij'), -1).reshape(-1, 3)
        gl = ((I[:, None, :] + o[None]) % n) @ np.array([n * n, n, 1])
        s.dof = (np.arange(3)[None, :, None] * n ** 3 + gl[:, None, :]).reshape(len(I), 24)
        blk = np.empty((len(I), 24, 24))
        for a in range(24):
            for b in range(24):
                blk[:, a, b] = np.asarray(K[s.dof[:, a], s.dof[:, b]]).ravel()
        s.inv = np.linalg.pinv(blk, rcond=1e-11, hermitian=True)
        s.nd = K.shape[0]
    def __call__(s, r):
        y = np.einsum('pab,pb->pa', s.inv, r[s.dof])
        return np.bincount(s.dof.ravel(), y.ravel(), s.nd)

class Helper:
    def __init__(s, K, n, nmin=4):
        s.K = [K]; s.P = []; s.S = []; s.n = [n]
        while s.n[-1] > nmin:
            P = prolong(s.n[-1] // 2)
            s.P.append(P); s.K.append((P.T @ s.K[-1] @ P).tocsr()); s.n.append(s.n[-1] // 2)
        for Kl, nl in zip(s.K[:-1], s.n[:-1]): s.S.append(Patches(Kl, nl))
        s.Cinv = np.linalg.pinv(s.K[-1].toarray(), rcond=1e-11, hermitian=True)
    def __call__(s, r):
        rs = [r]
        for P in s.P: rs.append(P.T @ rs[-1])
        z = s.Cinv @ rs[-1]
        for l in range(len(s.P) - 1, -1, -1):
            z = s.P[l] @ z + s.S[l](rs[l])
        return z

def pcg(K, B, b, maxit, tol=1e-28):
    x = np.zeros_like(b); r = b.copy(); z = B(r); p = z.copy(); rz = r @ z; rz0 = rz
    gains = []; al = []; be = []
    for it in range(maxit):
        Kp = K @ p; a = rz / (p @ Kp)
        x += a * p; r -= a * Kp
        gains.append(a * rz); al.append(a)
        z = B(r); rzn = r @ z
        if rzn <= tol * rz0 or not np.isfinite(rzn): break
        be.append(rzn / rz); p = z + be[-1] * p; rz = rzn
    # Lanczos matrix of the helped operator: Ritz values and the share of the starting error's energy at each
    k = len(al); T = np.zeros((k, k))
    for j in range(k):
        T[j, j] = 1 / al[j] + (be[j - 1] / al[j - 1] if j else 0)
        if j + 1 < k and j < len(be): T[j, j + 1] = T[j + 1, j] = np.sqrt(be[j]) / al[j]
    th, V = np.linalg.eigh(T)
    wt = V[0] ** 2 / th
    return x, np.array(gains), th, wt / wt.sum(), rz0

def main():
    n = int(sys.argv[1]); m = np.array([float(v) for v in sys.argv[2:5]]); sh = float(sys.argv[5])
    maxit = int(sys.argv[6]) if len(sys.argv) > 6 else 3000
    c = sh / n * np.abs(m).max()           # wall moved by sh cells along the steepest axis
    t0 = time.time()
    hess = len(sys.argv) > 7 and sys.argv[7] == 'hess'
    K, rhs = assemble(n, m, c, chunk=(512 if n <= 16 else 1024) // (3 if hess else 1), hess=hess)
    t1 = time.time()
    B = Helper(K, n)
    t2 = time.time()
    rng = np.random.default_rng(1)
    rhs["rough"] = K @ rng.standard_normal(K.shape[0])
    base = dict(hess=hess, n=n, m=m.tolist(), shift=sh, nd=K.shape[0], nnz=int(K.nnz), t_asm=round(t1 - t0, 1), t_help=round(t2 - t1, 1),
                work_step=dict(matrix=int(K.nnz), patches=int(sum(24 * 24 * len(S.dof) for S in B.S)),
                               levels=int(sum(Kl.nnz for Kl in B.K[1:]))))
    for name, b in rhs.items():
        x, gains, th, wt, rz0 = pcg(K, B, b, maxit)
        E = gains.sum(); err = (E - np.cumsum(gains)) / E          # energy error after step k+1, relative
        steps = {f"1e-{q}": int(np.argmax(err < 10.0 ** -q)) + 1 if (err < 10.0 ** -q).any() else -1 for q in (2, 3, 4, 5, 6, 8, 10)}
        top = th.max()
        slow = {f"top/{d}": float(wt[th < top / d].sum()) for d in (10, 30, 100, 300, 1000, 10000)}
        print(json.dumps(dict(base, load=name, its=len(gains), energy=float(E), check=float(b @ x), steps=steps,
                              ritz_min=float(th.min()), ritz_max=float(top), n_below={f"top/{d}": int((th < top / d).sum()) for d in (10, 100, 1000)},
                              slow_energy=slow, t=round(time.time() - t2, 1),
                              err_every10=[float(f"{v:.3e}") for v in err[9::10][:60]])), flush=True)

if __name__ == "__main__":
    main()
