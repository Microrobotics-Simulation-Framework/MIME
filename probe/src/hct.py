"""Cubic potentials on triangles each split in three (slope continuous on straight triangles). Twelve numbers a triangle: value and slope at each corner, slope along the edge's normal at each edge's middle.
Everything is analytic in the corners' places: a complex step gives the rate of the functions when the corners move."""
import numpy as np
IX = np.array([(3, 0, 0), (0, 3, 0), (0, 0, 3), (2, 1, 0), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (0, 1, 2), (1, 1, 1)]); FC = np.array([1, 1, 2, 6]); MU = 6. / FC[IX].prod(1)
def bez(P, z, o):
    """P (m,3,2) corners, z (m,2) inner points, o (m,3) sign of edge k (corner k to k+1) -> C (m,3,10,12): Bezier numbers of the three cubics (corners k, k+1, z), order IX"""
    m = len(P); D = np.result_type(P, z); e = np.eye(12); f = [e[3 * k][None] for k in range(3)]; g = lambda k, d: d[:, :1] * e[3 * k + 1] + d[:, 1:] * e[3 * k + 2]; C = np.zeros((m, 3, 10, 12), D); A, B, G = P[:, 0], P[:, 1], P[:, 2]; cr = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    T = cr(B - A, G - A); lam = np.stack([cr(B - z, G - z) / T, cr(G - z, A - z) / T, cr(A - z, B - z) / T], 1)
    for k in range(3):
        l = (k + 1) % 3; a, b = P[:, k], P[:, l]; d = b - a; L2 = (d * d).sum(1)[:, None]; L = np.sqrt(L2); c = C[:, k]; c[:, 0], c[:, 1] = f[k], f[l]; c[:, 3], c[:, 4] = f[k] + g(k, d) / 3, f[l] - g(l, d) / 3; c[:, 5], c[:, 7] = f[k] + g(k, z - a) / 3, f[l] + g(l, z - b) / 3
        r = z - (a + b) / 2; n = np.stack([-d[:, 1], d[:, 0]], 1) * o[:, k, None]; along = 1.5 * (f[l] - f[k]) - (g(k, d) + g(l, d)) / 4; S = (r * n).sum(1)[:, None] / L * e[9 + k] + (r * d).sum(1)[:, None] / L2 * along      # slope from the edge's middle towards z
        q1, q2 = c[:, 0] / 4 + c[:, 3] / 2 + c[:, 4] / 4, c[:, 3] / 4 + c[:, 4] / 2 + c[:, 1] / 4; c[:, 9] = 2 * (S / 3 + (q1 + q2) / 2 - c[:, 5] / 4 - c[:, 7] / 4)
    for k in range(3):                                   # one plane through the four numbers round the spoke of corner k; then one plane at z
        l, h = (k + 1) % 3, (k + 2) % 3; v = lam[:, k, None] * C[:, k, 5] + lam[:, l, None] * C[:, k, 9] + lam[:, h, None] * C[:, h, 9]; C[:, k, 6] = v; C[:, h, 8] = v
    C[:, :, 2] = sum(lam[:, k, None] * C[:, k, 6] for k in range(3))[:, None]; return C
def plain(P, z, o):
    """planted fault: ONE cubic on the triangle not split (inner number free: the usual average), slopes only equal at the corners"""
    C = bez(P, z, o); m = len(P); e = np.eye(12); f = [e[3 * k][None] for k in range(3)]; g = lambda k, d: d[:, :1] * e[3 * k + 1] + d[:, 1:] * e[3 * k + 2]; c21 = lambda i, j: f[i] + g(i, P[:, j] - P[:, i]) / 3; mid = sum(c21(i, j) for i in range(3) for j in range(3) if i != j) / 4 - sum(f) / 6
    N = {(3, 0, 0): f[0] + 0 * mid, (0, 3, 0): f[1] + 0 * mid, (0, 0, 3): f[2] + 0 * mid, (2, 1, 0): c21(0, 1), (1, 2, 0): c21(1, 0), (0, 2, 1): c21(1, 2), (0, 1, 2): c21(2, 1), (1, 0, 2): c21(2, 0), (2, 0, 1): c21(0, 2), (1, 1, 1): mid}; T = np.linalg.inv(np.concatenate([P, np.ones((m, 3, 1))], 2)); lam = np.einsum('mi,mij->mj', np.c_[z, np.ones(m)], T)
    for s in range(3):                                   # blossom of the one cubic at the sub-triangle's corners
        V = [np.tile(np.eye(3)[s], (m, 1)), np.tile(np.eye(3)[(s + 1) % 3], (m, 1)), lam]
        for q, ix in enumerate(IX):
            w = [V[i] for i in range(3) for _ in range(ix[i])]; r = 0
            for i in range(3):
                for j in range(3):
                    for k in range(3): r = r + (w[0][:, i] * w[1][:, j] * w[2][:, k])[:, None] * N[tuple(np.bincount([i, j, k], minlength=3))]
            C[:, s, q] = r
    return C
def basis(l):                                            # Bernstein cubics at barycentric l (n,3): values (n,10), first (n,10,3), second (n,10,3,3) derivatives in l
    p = np.stack([np.ones_like(l), l, l * l, l**3], 2); q = np.stack([0 * l, np.ones_like(l), 2 * l, 3 * l * l], 2); r = np.stack([0 * l, 0 * l, 2 + 0 * l, 6 * l], 2); t = lambda a, b, c: MU * a[:, 0, IX[:, 0]] * b[:, 1, IX[:, 1]] * c[:, 2, IX[:, 2]]
    d = np.stack([t(q, p, p), t(p, q, p), t(p, p, q)], 2); a, b, c = t(q, q, p), t(q, p, q), t(p, q, q); return t(p, p, p), d, np.stack([np.stack([t(r, p, p), a, b], 2), np.stack([a, t(p, r, p), c], 2), np.stack([b, c, t(p, p, r)], 2)], 3)
def slopes(P, z):                                        # slopes of the barycentric numbers in the sub-triangles (m,3,3,2), twice their areas (m,3)
    out, J = [], []
    for k in range(3): a, b = P[:, k], P[:, (k + 1) % 3]; u, v = b - a, z - a; j = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]; g2, g3 = np.stack([v[:, 1], -v[:, 0]], 1) / j[:, None], np.stack([-u[:, 1], u[:, 0]], 1) / j[:, None]; out.append(np.stack([-g2 - g3, g2, g3], 1)); J.append(j)
    return np.stack(out, 1), np.stack(J, 1)
def table(C, G, t, k, l, B=None, second=True):
    """functions at points: triangle t, sub-triangle k, barycentric l -> value (n,12), slopes (n,12,2), second slopes (n,12,2,2)"""
    b, d, h = B or basis(l); c, g = C[t, k], G[t, k]; f = np.einsum('nq,nqi->ni', b, c); D = np.einsum('nqa,nqi->nai', d, c); s = np.einsum('nai,nax->nix', D, g)
    if not second: return f, s
    H = np.einsum('nqab,nqi->nabi', h, c); H = np.einsum('nabi,nax->nxbi', H, g); return f, s, np.einsum('nxbi,nby->nixy', H, g)
def conical(n):                                          # n x n points on a triangle, exact to degree 2n - 1: barycentric, weights (sum 1)
    from scipy.special import roots_jacobi; x, w = np.polynomial.legendre.leggauss(n); y, v = roots_jacobi(n, 1, 0); x, y = (x + 1) / 2, (y + 1) / 2; a, b = [q.ravel() for q in np.meshgrid(x, y)]; W = np.outer(v / v.sum(), w / 2).ravel(); return np.stack([b, (1 - b) * a, (1 - b) * (1 - a)], 1), W
