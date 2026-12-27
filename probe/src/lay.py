"""Wall sets: profile d - L(1 - exp(-d/L)) with its slopes, lengths, and quadrature strips that follow the walls."""
import math, numpy as np
def lengths(a, h, ratio=4., least=1 / 16, top=.5):
    """a = density / step. Smallest: sqrt(1/a), never over least x cell; then by ratio while under top x cell. least=0: the step's own only"""
    L = math.sqrt(1 / a) if a else math.inf
    if least: L = min(L, least * h)
    o = []
    while L < top * h * (1 - 1e-9): o.append(L); L *= ratio
    return o
def prof(L):
    """[f, f', f'', f'''] of f(d) = d - L(1 - exp(-d/L)), exact for small d/L"""
    def g(d):
        x = d / L; e = np.exp(-x); q = -np.expm1(-x); s = x < .02; y = np.where(s, x, 0.); f = np.where(s, y * y / 2 * (1 - y / 3 * (1 - y / 4 * (1 - y / 5 * (1 - y / 6)))), x - q); return [L * f, q, e / L, -e / L**2]
    return g
def split(A, K, S, h, L, c=1., k=2., far=0):
    """A: trapezoids [xa, xb, lo(xa), lo(xb), hi(xa), hi(xb)], K labels, S: wall segments (n, 2, 2). A piece is halved, along its way to the wall, while that extent is over max(c x distance, k L) and the piece lies within 1.5 cells"""
    a, b = S[:, 0], S[:, 1]; t = b - a; ln = np.hypot(*t.T); t = t / ln[:, None]; n = np.stack([t[:, 1], -t[:, 0]], 1); R, KK = [], []; Q = 0
    while len(A):
        do = np.zeros(len(A), int)
        for u in range(0, len(A), 4000):
            xa, xb, la, lb, ha, hb = A[u:u + 4000].T; C = np.stack([np.stack([xa, la], 1), np.stack([xb, lb], 1), np.stack([xb, hb], 1), np.stack([xa, ha], 1)], 1)       # corners
            r = C[:, :, None] - a; z = np.einsum('pcsk,sk->pcs', r, n); w = np.einsum('pcsk,sk->pcs', r, t); over = np.maximum(np.maximum(w.min(1) - ln, -w.max(1)), 0); same = (z.min(1) > -1e-12) | (z.max(1) < 1e-12)
            d = np.where(same, np.abs(z).min(1), 0.); d = np.hypot(d, over); e = z.max(1) - z.min(1); ex = np.maximum(abs(z[:, 1] - z[:, 0]), abs(z[:, 2] - z[:, 3])); ey = np.maximum(abs(z[:, 3] - z[:, 0]), abs(z[:, 2] - z[:, 1]))
            bad = (e > np.maximum(c * d, k * L) * (1 + 1e-9)) & (d < 1.5 * h); do[u:u + 4000] = np.where((bad & (ex > ey)).any(1), 1, np.where(bad.any(1), 2, 0))
        R.append(A[do == 0]); KK.append(K[do == 0]); X = A[do == 1]; Y = A[do == 2]; kx, ky = K[do == 1], K[do == 2]
        xa, xb, la, lb, ha, hb = X.T; xm, lm, hm = (xa + xb) / 2, (la + lb) / 2, (ha + hb) / 2; ya, yb, ma, mb, na, nb = Y.T; oa, ob = (ma + na) / 2, (mb + nb) / 2
        A = np.concatenate([np.stack(q, 1) for q in ((xa, xm, la, lm, ha, hm), (xm, xb, lm, lb, hm, hb), (ya, yb, ma, mb, oa, ob), (ya, yb, oa, ob, na, nb))]); K = np.concatenate([kx, kx, ky, ky]); Q += 1
        if Q > 60: raise RuntimeError('split')
    return np.concatenate(R), np.concatenate(KK)
def segs(P): return np.concatenate([np.stack([q, np.roll(q, -1, 0)], 1) for q in P])
