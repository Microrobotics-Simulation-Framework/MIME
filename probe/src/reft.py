"""Second method for the tilted cube: speeds quadratic, pressure linear on a brick mesh bent to the tilt. Not a bound. Half by one mirror."""
import sys, time, numpy as np, scipy.sparse as sp, pypardiso
import ref
def run(g, th, n, p):
    t0 = time.time(); h0 = g + np.cos(th) + abs(np.sin(th)); x, y, z = ref.lines(h0 - 1, n, p); x = np.concatenate([-x[:0:-1], x]); L = [x, y, z]; nc = [len(l) - 1 for l in L]; N = [2 * c + 1 for c in nc]; M = [c + 1 for c in nc]
    I = np.stack(np.meshgrid(*[np.arange(c) for c in nc], indexing='ij'), -1).reshape(-1, 3); mid = np.stack([(L[k][I[:, k]] + L[k][I[:, k] + 1]) / 2 for k in range(3)], 1); I = I[~((np.abs(mid[:, 0]) < 1) & (mid[:, 1] < 1) & (np.abs(mid[:, 2] - h0) < 1))]
    G0 = np.stack(np.meshgrid(*L, indexing='ij'), -1).reshape(-1, 3); bl = lambda d, R: np.clip((R - np.abs(d)) / (R - 1), 0, 1); d = G0 - [0, 0, h0]; R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]); dc = np.clip(d, -1, 1); mv = dc @ R.T - dc
    fx, fy = bl(d[:, 0], 3.), bl(d[:, 1], 3.); fz = np.where(d[:, 2] < 0, bl(d[:, 2], h0), bl(d[:, 2], 5 - h0)); G = G0.copy(); up = np.where(d[:, 2] > 0, fz, 1.); G[:, 0] += fx * fy * up * mv[:, 0]; G[:, 2] += fx * fy * fz * mv[:, 2]     # on the floor corners slide along it
    o = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing='ij'), -1).reshape(-1, 3); c = np.stack(np.meshgrid(*[np.arange(2)] * 3, indexing='ij'), -1).reshape(-1, 3)
    iv = ((2 * I[:, None, 0] + o[:, 0]) * N[1] + 2 * I[:, None, 1] + o[:, 1]) * N[2] + 2 * I[:, None, 2] + o[:, 2]; ip = ((I[:, None, 0] + c[:, 0]) * M[1] + I[:, None, 1] + c[:, 1]) * M[2] + I[:, None, 2] + c[:, 2]
    q, w = np.polynomial.legendre.leggauss(4); q = (q + 1) / 2; w = w / 2; Q = np.stack(np.meshgrid(q, q, q, indexing='ij'), -1).reshape(-1, 3); W = np.einsum('i,j,k', w, w, w).ravel()
    q2 = lambda t: np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1); d2 = lambda t: np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1); q1 = lambda t: np.stack([1 - t, t], -1); d1 = lambda t: np.stack([-1 + 0 * t, 1 + 0 * t], -1)
    T = lambda f, m: np.einsum('pi,pj,pk->pijk', f[0](Q[:, 0]), f[1](Q[:, 1]), f[2](Q[:, 2])).reshape(len(Q), -1); D2 = np.stack([T([d2 if k == j else q2 for j in range(3)], 0) for k in range(3)], -1); D1 = np.stack([T([d1 if k == j else q1 for j in range(3)], 0) for k in range(3)], -1); P1 = T([q1] * 3, 0)
    nv, npr = int(np.prod(N)), int(np.prod(M)); co = lambda i, j, K, s: sp.csr_matrix((K.ravel(), (np.repeat(i, j.shape[1], 1).ravel(), np.tile(j, (1, i.shape[1])).ravel())), shape=s); K = sp.csr_matrix((nv, nv)); B = [sp.csr_matrix((npr, nv)) for _ in range(3)]; mp = np.zeros(npr); vol = 0; least = 9
    for z in range(0, len(I), 1000):
        r = slice(z, z + 1000); J = np.einsum('eck,pcj->epkj', G[ip[r]], D1); dt = np.linalg.det(J); least = min(least, (dt.min(1) / dt.max(1)).min()); Ji = np.linalg.inv(J); g2 = np.einsum('pnj,epjk->epnk', D2, Ji); ww = dt * W; vol += ww.sum()
        gg = (g2 * np.sqrt(ww)[:, :, None, None]).transpose(0, 1, 3, 2).reshape(len(dt), -1, 27); K = K + co(iv[r], iv[r], gg.transpose(0, 2, 1) @ gg, (nv, nv)); mp += np.bincount(ip[r].ravel(), np.einsum('ep,pa->ea', ww, P1).ravel(), npr)
        for k in range(3): B[k] = B[k] + co(ip[r], iv[r], np.einsum('ep,pa,epn->ean', ww, P1, g2[..., k], optimize=True), (npr, nv))
    X = [np.interp(np.arange(N[k]) / 2, np.arange(M[k]), L[k]) for k in range(3)]; V = np.stack(np.meshgrid(*X, indexing='ij'), -1).reshape(-1, 3); e = 1e-9; used = np.zeros(nv, bool); used[iv.ravel()] = True; up = mp > 0
    wall = (np.abs(V[:, 0]) > 3 - e) | (V[:, 1] > 3 - e) | (V[:, 2] < e) | (V[:, 2] > 5 - e); skin = (np.abs(V[:, 0]) < 1 + e) & (V[:, 1] < 1 + e) & (np.abs(V[:, 2] - h0) < 1 + e); fac, free = {}, []
    for k in range(3):
        h = wall | skin | ~used | ((k == 1) & (V[:, 1] < e)); f = np.where(~h)[0]; free.append(f)
        if (k == 1) not in fac: A = sp.triu(K[f][:, f], format='csr'); A.sort_indices(); ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(A); fac[k == 1] = (ps, A)
    sv = lambda k, r: fac[k == 1][0].solve(fac[k == 1][1], r); Bf = [B[k][:, free[k]][up] for k in range(3)]; m = mp[up]; S = lambda q: sum(Bf[k] @ sv(k, Bf[k].T @ q) for k in range(3)); Us = []
    for wc in (2, 0):
        U = np.zeros((nv, 3)); U[skin, wc] = 1; b = [-(K[free[k]] @ U[:, k]) for k in range(3)]; r = -(sum(Bf[k] @ sv(k, b[k]) for k in range(3)) + (B[wc] @ U[:, wc])[up]); pr = 0 * m; z = r / m; d = z.copy(); rz = r @ z; r0 = rz
        for it in range(900):
            y = S(d); al = rz / (d @ y); pr += al * d; r = r - al * y; z = r / m; n1 = r @ z
            if n1 < 1e-18 * r0: break
            d = z + n1 / rz * d; rz = n1
        for k in range(3): U[free[k], k] = sv(k, b[k] - Bf[k].T @ pr)
        Us.append(U)
    F = [[2 * sum(a[:, k] @ (K @ b[:, k]) for k in range(3)) for a in Us] for b in Us]
    for f in fac.values(): f[0].free_memory(everything=True)
    print(f'REFT g {g} tilt {th} n {n} pack {p} towards {F[0][0]:.5f} along {F[1][1]:.5f} cross {F[0][1]:.5f} unknowns {3 * nv} volume error {vol - 86:.1e} least shape {least:.2f} steps {it} time {time.time() - t0:.0f}', flush=True)
if __name__ == '__main__':
    for q in sys.argv[1:]: g, th, n, p = q.split(','); run(float(g), float(th), int(n), float(p))
