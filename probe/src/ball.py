"""ball.py: a ball in a flat room for the velocity-pressure solver: same lattice, weight, lift and unknowns as for boxes; exact cuts of cells and faces by the sphere."""
import numpy as np
import rimrun, plrun
from geom import G4, G8, W8, GUARD, gauss01, merge

RULE = [len(G4)]


def cut_volume(lo, hi, C, R, n):
    """points of the part of the box lo..hi outside the ball; columns along the axis nearest the normal"""
    g, wg = gauss01(n); near = np.linalg.norm(np.maximum(np.maximum(lo - C, C - hi), 0)); far = np.linalg.norm(np.maximum(abs(lo - C), abs(hi - C)))
    if far <= R: return None
    if near >= R: return (lo + (hi - lo) * np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3), np.prod(hi - lo) * np.einsum('i,j,k->ijk', wg, wg, wg).ravel(), False)
    c = (lo + hi) / 2; k = int(np.argmax(abs(c - C))); a, b = (k + 1) % 3, (k + 2) % 3; k0, k1, a0, a1, b0, b1 = lo[k], hi[k], lo[a], hi[a], lo[b], hi[b]
    ink, ina = k0 < C[k] < k1, a0 < C[a] < a1; rem = [R * R - (z - C[k]) ** 2 - (y - C[a]) ** 2 for z in (k0, k1) for y in (a0, a1)]
    if ina: rem += [R * R - (z - C[k]) ** 2 for z in (k0, k1)]
    if ink: rem += [R * R - (y - C[a]) ** 2 for y in (a0, a1)]
    if ina and ink: rem.append(R * R)
    br = [b0, b1] + [v for q in rem if q > 0 for v in (C[b] - np.sqrt(q), C[b] + np.sqrt(q)) if b0 < v < b1]; br = merge(sorted(br), 1e-12); lb = np.diff(br); bb = (br[:-1, None] + lb[:, None] * g).ravel(); wb = (lb[:, None] * wg).ravel()
    r = R * R - (bb - C[b]) ** 2; cols = [np.full(len(bb), a0), np.full(len(bb), a1)]
    for q in [r - (k0 - C[k]) ** 2, r - (k1 - C[k]) ** 2] + ([r] if ink else []):
        s = np.sqrt(np.maximum(q, 0))
        for v in (C[a] - s, C[a] + s): cols.append(np.where((q > 0) & (v > a0) & (v < a1), v, a0))
    T = np.sort(np.stack(cols, 1), 1); la = np.diff(T, axis=1); i, j = np.nonzero(la > 1e-12); aa = (T[i, j][:, None] + la[i, j][:, None] * g).ravel(); wa = (la[i, j][:, None] * wg * wb[i][:, None]).ravel(); bb = np.repeat(bb[i], n)
    q = R * R - (aa - C[a]) ** 2 - (bb - C[b]) ** 2; s = np.sqrt(np.maximum(q, 0)); cols = [np.full(len(aa), k0), np.full(len(aa), k1)] + [np.where((q > 0) & (v > k0) & (v < k1), v, k0) for v in (C[k] - s, C[k] + s)]
    T = np.sort(np.stack(cols, 1), 1); lk = np.diff(T, axis=1); mid = (T[:, 1:] + T[:, :-1]) / 2; i, j = np.nonzero((lk > 1e-14) & ((mid - C[k]) ** 2 > q[:, None]))
    if len(i) == 0: return None
    P = np.empty((len(i) * n, 3)); P[:, k] = (T[i, j][:, None] + lk[i, j][:, None] * g).ravel(); P[:, a] = np.repeat(aa[i], n); P[:, b] = np.repeat(bb[i], n); return P, (lk[i, j][:, None] * wg * wa[i][:, None]).ravel(), True


def cut_face(lo, hi, d, C, R):
    """square part lo..hi at a plane of direction d: points outside the ball, points inside"""
    E = (np.zeros((0, 3)), np.zeros(0)); u, v = (d + 1) % 3, (d + 2) % 3; pl = lo[d]; q0 = R * R - (pl - C[d]) ** 2; c = (lo + hi) / 2; i, o = (u, v) if abs(c[u] - C[u]) >= abs(c[v] - C[v]) else (v, u); i0, i1, o0, o1 = lo[i], hi[i], lo[o], hi[o]; br = [o0, o1]
    if q0 > 0:
        for r in [q0 - (i0 - C[i]) ** 2, q0 - (i1 - C[i]) ** 2] + ([q0] if i0 < C[i] < i1 else []):
            if r > 0: br += [z for z in (C[o] - np.sqrt(r), C[o] + np.sqrt(r)) if o0 < z < o1]
    br = merge(sorted(br), 1e-12); l = np.diff(br); y = (br[:-1, None] + l[:, None] * (G8 ** 2 * (3 - 2 * G8))).ravel(); wy = (l[:, None] * (W8 * 6 * G8 * (1 - G8))).ravel(); r = q0 - (y - C[o]) ** 2; t = np.sqrt(np.maximum(r, 0)); T = np.sort(np.stack([np.full(len(y), i0), np.full(len(y), i1)] + [np.where((r > 0) & (z > i0) & (z < i1), z, i0) for z in (C[i] - t, C[i] + t)], 1), 1); li = np.diff(T, axis=1); mid = (T[:, 1:] + T[:, :-1]) / 2; inb = (mid - C[i]) ** 2 < r[:, None]; out = []
    for m in (~inb, inb):
        a, j = np.nonzero(m & (li > 1e-14)); P = np.empty((8 * len(a), 3)); P[:, d] = pl; P[:, i] = (T[a, j][:, None] + li[a, j][:, None] * G8).ravel(); P[:, o] = np.repeat(y[a], 8); out.append((P, (li[a, j][:, None] * W8 * wy[a][:, None]).ravel()))
    return out[0], out[1]


class Ball(rimrun.Rim):
    """q.boxes[0] = the ball's lowest point twice: cells are halved near it"""
    def __init__(s, q, c, R, L, beta): s.c, s.R = np.array(c, float), R; p = s.c - [0, 0, R]; q.boxes = [(p, p)]; rimrun.Rim.__init__(s, q, L, beta, L); s.mid = s.c

    def shares(s, X):
        ph, g = np.zeros(len(X)), np.zeros((len(X), 3))
        for d in range(3):
            for t, e in ((X[:, d] - s.lo[d], 1.), (s.hi[d] - X[:, d], -1.)): t = np.maximum(t, GUARD); ph += 1 / t; g[:, d] -= e / t ** 2
        v = X - s.c; r = np.linalg.norm(v, axis=1); t = np.maximum(r - s.R, GUARD); return ph, g, 1 / t, -v / (r * t ** 2)[:, None]

    def vol_quad(s, x0, h):
        a, b = np.maximum(x0, s.lo), np.minimum(x0 + h, s.hi)
        return cut_volume(a, b, s.c, s.R, RULE[0]) if (b > a).all() else None

    def face_quad(s, x0, L, d):
        E = (np.zeros((0, 3)), np.zeros(0)); a, b = np.maximum(x0, s.lo), np.minimum(x0 + L, s.hi); a[d] = b[d] = x0[d]; u, v = (d + 1) % 3, (d + 2) % 3
        if not s.lo[d] < x0[d] < s.hi[d] or b[u] <= a[u] or b[v] <= a[v]: return E, E
        return cut_face(a, b, d, s.c, s.R)
