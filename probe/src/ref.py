"""Second method: speeds quadratic, pressure linear, bricks packed to the cube's edges, one quarter by mirrors. Not a bound.
Force from the work: friction of the solved speeds (told U on the cube, nought on the walls)."""
import sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, pypardiso, json
def lines(g, n, p, R=3., Z=5.):
    """n cells on a half side; packed to 1 from both sides; the gap by itself"""
    t = np.arange(n + 1) / n; a = 1 - (1 - t) ** p; k = int(np.ceil(n * 1.2)); u = np.arange(k + 1) / k; far = lambda L: L * u ** p
    x = np.concatenate([a, 1 + far(R - 1)[1:]]); up = np.concatenate([a, [2 - q for q in a[::-1][1:]]])
    ng = max(int(np.ceil(n * .75)), 2); v = np.arange(ng + 1) / ng; q = np.where(v < .5, .5 * (2 * v) ** p, 1 - .5 * (2 - 2 * v) ** p)
    side = np.concatenate([1 - a[::-1], 1 + a[1:]]); z = np.concatenate([g * q, g + side[1:], g + 2 + far(Z - g - 2)[1:]]); return x, x.copy(), z
def mats(l):
    """one axis: quadratic mass, stiffness, and linear x quadratic: value and slope"""
    n = len(l) - 1; h = np.diff(l); g, w = np.polynomial.legendre.leggauss(4); g = (g + 1) / 2; w = w / 2
    q = np.stack([(1 - g) * (1 - 2 * g), 4 * g * (1 - g), g * (2 * g - 1)]); d = np.stack([4 * g - 3, 4 - 8 * g, 4 * g - 1]); b = np.stack([1 - g, g])
    return h, (q * w) @ q.T, (d * w) @ d.T, (b * w) @ q.T, (b * w) @ d.T
def run(g, way, n, p, a=0.):
    t0 = time.time(); L = lines(g, n, p); nc = [len(l) - 1 for l in L]; N = [2 * c + 1 for c in nc]; M = [c + 1 for c in nc]
    I = np.stack(np.meshgrid(*[np.arange(c) for c in nc], indexing='ij'), -1).reshape(-1, 3); mid = np.stack([(L[k][I[:, k]] + L[k][I[:, k] + 1]) / 2 for k in range(3)], 1)
    body = (mid[:, 0] < 1) & (mid[:, 1] < 1) & (mid[:, 2] > g) & (mid[:, 2] < g + 2); I = I[~body]; A = [mats(l) for l in L]
    H = np.stack([A[k][0][I[:, k]] for k in range(3)], 1); o = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing='ij'), -1).reshape(-1, 3); c = np.stack(np.meshgrid(*[np.arange(2)] * 3, indexing='ij'), -1).reshape(-1, 3)
    iv = ((2 * I[:, None, 0] + o[:, 0]) * N[1] + 2 * I[:, None, 1] + o[:, 1]) * N[2] + 2 * I[:, None, 2] + o[:, 2]; ip = ((I[:, None, 0] + c[:, 0]) * M[1] + I[:, None, 1] + c[:, 1]) * M[2] + I[:, None, 2] + c[:, 2]
    q, st, bq, bd = A[0][1:]; k3 = lambda a, b, c: np.kron(np.kron(a, b), c); V = H.prod(1)
    Ke = sum((V / H[:, k] ** 2)[:, None, None] * k3(*[st if j == k else q for j in range(3)]) for k in range(3)) + a * V[:, None, None] * k3(q, q, q)
    Be = [(V / H[:, k])[:, None, None] * k3(*[bd if j == k else bq for j in range(3)]) for k in range(3)]; Mp = V[:, None] * np.full(8, 1 / 8.)
    nv, npr = int(np.prod(N)), int(np.prod(M)); co = lambda i, j, K, s: sp.csr_matrix((K.ravel(), (np.repeat(i, j.shape[1], 1).ravel(), np.tile(j, (1, i.shape[1])).ravel())), shape=s)
    K = co(iv, iv, Ke, (nv, nv)); B = [co(ip, iv, b, (npr, nv)) for b in Be]; mp = np.bincount(ip.ravel(), Mp.ravel(), npr); up = mp > 0; used = np.zeros(nv, bool); used[iv.ravel()] = True
    X = [np.interp(np.arange(N[k]) / 2, np.arange(M[k]), L[k]) for k in range(3)]; G = np.stack(np.meshgrid(*X, indexing='ij'), -1).reshape(-1, 3); e = 1e-9
    wall = (G[:, 0] > 3 - e) | (G[:, 1] > 3 - e) | (G[:, 2] < e) | (G[:, 2] > 5 - e); skin = (G[:, 0] < 1 + e) & (G[:, 1] < 1 + e) & (G[:, 2] > g - e) & (G[:, 2] < g + 2 + e); wc = 'xyz'.index(way)
    U = np.zeros((nv, 3)); U[skin, wc] = 1; fac = []; free = []
    for k in range(3):
        h = wall | skin | ~used
        if way == 'z': h = h | ((k == 0) & (G[:, 0] < e)) | ((k == 1) & (G[:, 1] < e))
        else: h = h | ((k == 1) & (G[:, 1] < e)) | ((k != 0) & (G[:, 0] < e))
        f = np.where(~h)[0]; free.append(f); T = sp.triu(K[f][:, f], format='csr'); T.sort_indices(); ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(T); fac.append((ps, T))
    Bf = [B[k][:, free[k]][up] for k in range(3)]; sv = lambda k, r: fac[k][0].solve(fac[k][1], r)
    # mirrored-odd pressure for sliding: nought on x = 0
    gp = np.stack(np.meshgrid(*L, indexing='ij'), -1).reshape(-1, 3)[up]; odd = way == 'x'; act = ~(gp[:, 0] < e) if odd else np.ones(len(gp), bool); Bf = [b[act] for b in Bf]; m = mp[up][act]
    b = [-(K[free[k]] @ U[:, k]) for k in range(3)]; w = [sv(k, b[k]) for k in range(3)]; r = sum(Bf[k] @ w[k] for k in range(3)) + (B[wc] @ U[:, wc])[up][act]; r = -r
    # helper for the pressure: its own mass, plus with inertia a pressure's Laplacian
    if a:
        hp = [np.array([[1, -1], [-1, 1.]]), np.array([[2, 1], [1, 2.]]) / 6]; Lp = co(ip, ip, sum((V / H[:, k] ** 2)[:, None, None] * k3(*[hp[0] if j == k else hp[1] for j in range(3)]) for k in range(3)), (npr, npr))[up][:, up][act][:, act]
        Lp = sp.triu(Lp + sp.diags(m) * 1e-10, format='csr'); Lp.sort_indices(); pl = pypardiso.PyPardisoSolver(mtype=2); pl.factorize(Lp); pre = lambda q: q / m + a * pl.solve(Lp, q)
    else: pre = lambda q: q / m
    S = lambda q: sum(Bf[k] @ sv(k, Bf[k].T @ q) for k in range(3)); pr = np.zeros(len(m)); z = pre(r); d = z.copy(); rz = r @ z; r0 = np.sqrt(rz)
    for it in range(600):
        y = S(d); al = rz / (d @ y); pr += al * d; r = r - al * y; z = pre(r); n1 = r @ z; 
        if np.sqrt(n1) < 1e-9 * r0: break
        d = z + n1 / rz * d; rz = n1
    F = 0
    for k in range(3):
        u = U[:, k].copy(); u[free[k]] = sv(k, b[k] - Bf[k].T @ pr); F += u @ (K @ u); fac[k][0].free_memory(everything=True)
    if a: pl.free_memory(everything=True)
    print(f'REF g {g} way {way} n {n} pack {p} a {a} F {4 * F:.5f} unknowns {3 * nv} steps {it} time {time.time() - t0:.0f}', flush=True); return 4 * F
if __name__ == '__main__':
    for q in sys.argv[1:]: g, w, n, p, a = q.split(','); run(float(g), w, int(n), float(p), float(a))
