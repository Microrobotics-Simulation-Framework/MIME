"""Fluid region between a polygon and a box. The body owns a collar mesh: triangles between face nodes Z and a ring O. Lattice cells are intersected with it; on every convex piece all functions are polynomials.
s_k: hat of face node k on the collar (1 on the face at the node, 0 on the ring); s = sum; share of node k = s_k s; weight of the lattice functions = 1 - s^2; the carry map moves the face nodes and keeps the ring."""
import numpy as np, numba as nb
from scipy.special import roots_jacobi
jit = nb.njit(cache=True, error_model='numpy')
def conical(n):
    a, wa = np.polynomial.legendre.leggauss(n); b, wb = roots_jacobi(n, 1, 0); L, W = [], []
    for i in range(n):
        for j in range(n): x = (1 + b[i]) / 2; y = (1 + a[j]) / 2 * (1 - x); L.append((1 - x - y, x, y)); W.append(wa[j] * wb[i] / 4)
    return np.array(L), np.array(W)                       # weights sum to 1; exact to degree 2n - 1
LQ, WQ = conical(7)
@jit
def clip_half(p, n, ax, ay, bx, by, q):
    """convex polygon p (n corners) cut to the left of a -> b"""
    m = 0
    for i in range(n):
        k = i + 1 if i + 1 < n else 0; u = (bx - ax) * (p[i, 1] - ay) - (by - ay) * (p[i, 0] - ax); v = (bx - ax) * (p[k, 1] - ay) - (by - ay) * (p[k, 0] - ax)
        if u >= 0: q[m, 0], q[m, 1] = p[i, 0], p[i, 1]; m += 1
        if (u > 0 and v < 0) or (u < 0 and v > 0): t = u / (u - v); q[m, 0] = p[i, 0] + t * (p[k, 0] - p[i, 0]); q[m, 1] = p[i, 1] + t * (p[k, 1] - p[i, 1]); m += 1
    return m
@jit
def grads(P, G):
    x0, y0, x1, y1, x2, y2 = P[0, 0], P[0, 1], P[1, 0], P[1, 1], P[2, 0], P[2, 1]; d = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0); G[0] = ((y1 - y2) / d, (x2 - x1) / d); G[1] = ((y2 - y0) / d, (x0 - x2) / d); G[2] = ((y0 - y1) / d, (x1 - x0) / d)
@jit
def area(P): return .5 * ((P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[1, 1] - P[0, 1]) * (P[2, 0] - P[0, 0]))
@jit
def q2(x, y, N, D):
    a = ((1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)); b = ((1 - y) * (1 - 2 * y), 4 * y * (1 - y), y * (2 * y - 1)); da = (4 * x - 3, 4 - 8 * x, 4 * x - 1); db = (4 * y - 3, 4 - 8 * y, 4 * y - 1)
    for i in range(3):
        for j in range(3): k = 3 * i + j; N[k] = a[i] * b[j]; D[k, 0] = da[i] * b[j]; D[k, 1] = a[i] * db[j]
@jit
def tri_of(Y, nf, k, kind, V):
    """collar triangle; Y: face nodes, inner ring, outer ring (nf each)"""
    k2 = (k + 1) % nf; a = nf * (kind // 2)
    if kind % 2 == 0: i = (a + k, a + nf + k, a + nf + k2)
    else: i = (a + k, a + nf + k2, a + k2)
    V[0], V[1], V[2] = Y[i[0]], Y[i[1]], Y[i[2]]; return i
@jit
def pieces(Y, z, N, h, nx, ny, A, B):
    """z: value of s on the three rings. Only the part to the left of the line A -> B counts (A = B: all). -> corners P (m, 3, 2), hats at the corners (m, 3, 2) of face nodes k and k + 1, k (or -1 outside the ring), kind, cell, barycentric places in the collar's triangle, its corners"""
    nf = len(N); O = Y[2 * nf:]; cap = 60 * nx * ny + 600 * nf + 1000; P, BC, VI, S, K, C = np.empty((cap, 3, 2)), np.zeros((cap, 3, 3)), np.zeros((cap, 3), np.int64), np.zeros((cap, 3, 2)), np.empty((cap, 2), np.int64), np.empty((cap, 2), np.int64); m = 0; p, q = np.empty((16, 2)), np.empty((16, 2)); V, G = np.empty((3, 2)), np.empty((3, 2)); big = 4 * h * (nx + ny); amin = np.inf
    for k in range(nf):
        k2 = (k + 1) % nf
        for kind in range(5):
            i0, i1, j0, j1 = 0, nx - 1, 0, ny - 1
            if kind < 4:
                vi = tri_of(Y, nf, k, kind, V); a = area(V); amin = min(amin, a)
                if not a > 0: return P[:0], S[:0], K[:0], C[:0], BC[:0], VI[:0], amin
                grads(V, G); i0 = max(0, int(np.floor(V[:, 0].min() / h))); i1 = min(nx - 1, int(np.floor(V[:, 0].max() / h))); j0 = max(0, int(np.floor(V[:, 1].min() / h))); j1 = min(ny - 1, int(np.floor(V[:, 1].max() / h)))
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    x0, y0 = i * h, j * h; x1, y1 = (i + 1) * h, (j + 1) * h; p[0], p[1], p[2], p[3] = (x0, y0), (x1, y0), (x1, y1), (x0, y1); n = 4
                    if kind < 4:
                        for e in range(3):
                            f = (e + 1) % 3; n = clip_half(p, n, V[e, 0], V[e, 1], V[f, 0], V[f, 1], q); p, q = q, p
                            if n < 3: break
                    else:
                        n = clip_half(p, n, O[k2, 0], O[k2, 1], O[k, 0], O[k, 1], q); p, q = q, p
                        if n >= 3: n = clip_half(p, n, O[k, 0], O[k, 1], O[k, 0] + big * N[k, 0], O[k, 1] + big * N[k, 1], q); p, q = q, p
                        if n >= 3: n = clip_half(p, n, O[k2, 0] + big * N[k2, 0], O[k2, 1] + big * N[k2, 1], O[k2, 0], O[k2, 1], q); p, q = q, p
                        if n >= 3 and (A[0] != B[0] or A[1] != B[1]): n = clip_half(p, n, A[0], A[1], B[0], B[1], q); p, q = q, p
                    for c in range(1, n - 1):
                        P[m, 0], P[m, 1], P[m, 2] = p[0], p[c], p[c + 1]
                        if not area(P[m]) > 0: continue
                        if kind < 4:
                            for e in range(3):
                                l1 = (P[m, e, 0] - V[0, 0]) * G[1, 0] + (P[m, e, 1] - V[0, 1]) * G[1, 1]; l2 = (P[m, e, 0] - V[0, 0]) * G[2, 0] + (P[m, e, 1] - V[0, 1]) * G[2, 1]; l = (1 - l1 - l2, l1, l2)
                                for d in range(3):
                                    BC[m, e, d] = l[d]; S[m, e, 0 if vi[d] % nf == k else 1] += l[d] * z[vi[d] // nf]
                                    VI[m, d] = vi[d]
                        K[m] = (k if kind < 4 else -1, kind); C[m] = (i, j); m += 1
    return P[:m], S[:m], K[:m], C[:m], BC[:m], VI[:m], amin
@jit
def moved(P, K, BC, VI, Y, Yn):
    """pieces under the carry map; volume ratio of each; least ratio"""
    nf = len(Y) // 3; Q = P.copy(); J = np.ones(len(P)); V, U = np.empty((3, 2)), np.empty((3, 2)); jm = np.inf
    for k in range(nf):
        for kind in range(4): tri_of(Y, nf, k, kind, V); tri_of(Yn, nf, k, kind, U); jm = min(jm, area(U) / area(V))
    for m in range(len(P)):
        if K[m, 0] < 0: continue
        tri_of(Y, nf, K[m, 0], K[m, 1], V); tri_of(Yn, nf, K[m, 0], K[m, 1], U); J[m] = area(U) / area(V)
        for e in range(3):
            for d in (0, 1): Q[m, e, d] = BC[m, e, 0] * U[0, d] + BC[m, e, 1] * U[1, d] + BC[m, e, 2] * U[2, d]
    return Q, J, jm
ELLIPSE = True          # rays leave along the normals of the body's own ellipse of inertia; False: straight from the centroid. The same for a disc
def ellipse(n):
    "n: corners from the centroid -> (second moment of the area)^-1 n. Rays x + t C^-1 x of a convex body symmetric to its axes never cross"
    e = np.roll(n, -1, 0); w = n[:, 0] * e[:, 1] - e[:, 0] * n[:, 1]; C = np.einsum('k,kij->ij', w, 2 * n[:, :, None] * n[:, None, :] + 2 * e[:, :, None] * e[:, None, :] + n[:, :, None] * e[:, None, :] + e[:, :, None] * n[:, None, :]) / 24; return n @ np.linalg.inv(C) * np.sqrt(np.linalg.det(C))
def normals(Z):
    """unit rays from the polygon's centroid through its corners: the collar is a valid mesh for every shape that this point sees whole"""
    e = np.roll(Z, -1, 0); w = Z[:, 0] * e[:, 1] - e[:, 0] * Z[:, 1]; n = Z - ((Z + e) * w[:, None]).sum(0) / w.sum() / 3; n = n if not ELLIPSE else ellipse(n); return n / np.hypot(*n.T)[:, None]
def dividing(Z1, Z2):
    """line between two bodies: across the line of their centroids, half way between their nearest supports; -> (A, B) with body 1 to the left, gap along the centroids"""
    c = [((Z + np.roll(Z, -1, 0)) * w[:, None]).sum(0) / w.sum() / 3 for Z in (Z1, Z2) for w in [Z[:, 0] * np.roll(Z[:, 1], -1) - np.roll(Z[:, 0], -1) * Z[:, 1]]]; d = c[1] - c[0]; d /= np.hypot(*d); a, b = (Z1 @ d).max(), (Z2 @ d).min(); p = c[0] + d * (.5 * (a + b) - c[0] @ d); return p, p + np.array([-d[1], d[0]]), b - a
def ring(Z, box, part=.75, line=None, n=None):
    """from each face node along n to `part` of the way to the box"""
    n = normals(Z) if n is None else n
    with np.errstate(all='ignore'): g = np.min([np.where(n[:, i] > 0, (box[i] - Z[:, i]) / n[:, i], np.where(n[:, i] < 0, -Z[:, i] / n[:, i], np.inf)) for i in (0, 1)], 0)
    if line is not None:
        e = line[1] - line[0]; q = np.array([e[1], -e[0]]) / np.hypot(*e); a = n @ q; 
        with np.errstate(all='ignore'): g = np.minimum(g, np.where(a > 1e-12, ((line[0] - Z) @ q) / a, np.inf))
    return Z + part * g[:, None] * n, n
ACROSS = True          # the tie's ring has its width across the face; False: along the ray from the centroid, as before (thinner by the sine of the ray's angle, so nearly nothing at slender bodies)
def outward(Z):
    "at each corner of the polygon: the way out that is one unit from both sides next to it, at most two units long"
    e = np.roll(Z, -1, 0) - Z; n = np.stack([e[:, 1], -e[:, 0]], 1) / np.hypot(*e.T)[:, None]; m = np.roll(n, 1, 0); q = n + m; return q / np.maximum((q * n).sum(1), .5 * np.hypot(*q.T))[:, None]
def across(Z, box, part, line, w):
    "shift of the face to the tie's ring: w across the face, less where the way straight out to the box or the dividing line is short (w g / (g + 2 w), as before, with g measured across)"
    m = outward(Z); m1 = m / np.hypot(*m.T)[:, None]; g = np.hypot(*(ring(Z, box, part, line, m1)[0] - Z).T); return (w * g / (g + 2 * w))[:, None] * m
class Mesh:
    def __init__(s, Z, h, nx, ny, part=.75, inner=.5, line=None, ring=0.):
        "ring > 0: the tie ends at an inner ring of its own, about that far from the face; the carry map still reaches the outer ring"
        s.h, s.nx, s.ny, s.nf, s.Z, s.inner = h, nx, ny, len(Z), Z, inner; s.O, s.N = globals()['ring'](Z, (nx * h, ny * h), part, line); g = np.hypot(*(s.O - Z).T)[:, None]; tied = ring > 0; s.inner = inner = ring / (g + 2 * ring) if tied else inner; L = (np.zeros(2), np.zeros(2)) if line is None else line; I = Z + across(Z, (nx * h, ny * h), part, line, ring) if tied and ACROSS else Z + inner * (s.O - Z)
        if tied and ACROSS and ELLIPSE: s.O, s.N = globals()['ring'](I, (nx * h, ny * h), part, line)          # rays start at the tie's ring
        s.Y = np.concatenate([Z, I, s.O]); P, S, K, C, BC, VI, a = pieces(s.Y, np.array([1., 0. if tied else 1 - inner, 0.]), s.N, h, nx, ny, *L); assert len(P), 'collar %.1e' % a
        o = np.lexsort((C[:, 1], C[:, 0])); s.P, s.S, s.K, s.cell, s.BC, s.VI = P[o], S[o], K[o], C[o], BC[o], VI[o]; k = np.maximum(s.K[:, 0], 0); s.S = np.concatenate([s.S, s.S[:, :, :1] * Z[k][:, None] + s.S[:, :, 1:] * Z[(k + 1) % len(Z)][:, None]], 2); s.ptr = np.searchsorted(s.cell[:, 0] * ny + s.cell[:, 1], np.arange(nx * ny + 1)); P = s.P; s.A = .5 * ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 1, 1] - P[:, 0, 1]) * (P[:, 2, 0] - P[:, 0, 0]))
    def carried(s, Zn, rig, on):
        """corners of the collar after the move: face nodes Zn; inner ring by the body's rigid motion rig(x) plus the node's own rest, or (on = 0) on the straight line to the fixed ring; ring fixed"""
        I = s.Y[s.nf:2 * s.nf]; return np.concatenate([Zn, rig(I) + Zn - rig(s.Z) if on else I + (1 - s.inner) * (Zn - s.Z), s.O])
class Pair:
    """two bodies: each owns its collar and its side of the dividing line"""
    def __init__(s, Zs, h, nx, ny, part=.75, inner=.5, ring=0.):
        A, B, s.gap = dividing(*Zs); assert s.gap > 0, 'the bodies meet'; s.parts = p = [Mesh(Zs[0], h, nx, ny, part, inner, (A, B), ring), Mesh(Zs[1], h, nx, ny, part, inner, (B, A), ring)]; n0 = p[0].nf; s.h, s.nx, s.ny, s.nf = h, nx, ny, n0 + p[1].nf
        cat = lambda k: np.concatenate([getattr(q, k) for q in p]); cell = cat('cell'); o = s.o = np.lexsort((cell[:, 1], cell[:, 0])); s.cell, s.P, s.S, s.A, s.BC = cell[o], cat('P')[o], cat('S')[o], cat('A')[o], cat('BC')[o]; s.ptr = np.searchsorted(s.cell[:, 0] * ny + s.cell[:, 1], np.arange(nx * ny + 1)); s.VI = np.concatenate([p[0].VI, p[1].VI + 3 * n0])[o]
        s.own = np.concatenate([np.full(len(p[0].cell), 0), np.full(len(p[1].cell), 1)])[o]
        s.kk = np.concatenate([np.stack([np.where(k < 0, s.nf, k + a), np.where(k < 0, s.nf, (k + 1) % q.nf + a)], 1) for q, a in zip(p, (0, n0)) for k in [q.K[:, 0]]])[o]
@jit
def local(P, S, cell, A, h, LQ, WQ, tr, u, v):
    """element matrices on 9 lattice functions and 2 shares: mass, gx gx, gy gy, gy gx, volume rows, integrals; tr: only the skew transport matrix for the velocity u (nt, 11, 2) less the map's (v: at the piece's corners, nt, 3, 2)"""
    nt = len(P); m = 1 if tr else 4; M = np.zeros((nt, m, 13, 13)); R = np.zeros((nt, 3, 13, 2)); I = np.zeros((nt, 16)); N, D, G = np.empty(9), np.empty((9, 2)), np.empty((3, 2)); f, g = np.empty(13), np.empty((13, 2)); c = np.empty(13)
    for t in range(nt):
        grads(P[t], G); ox, oy = cell[t, 0] * h, cell[t, 1] * h; g0 = np.zeros(2); g1 = np.zeros(2); gz = np.zeros((2, 2))
        for e in range(3):
            for d in (0, 1): g0[d] += S[t, e, 0] * G[e, d]; g1[d] += S[t, e, 1] * G[e, d]; gz[0, d] += S[t, e, 2] * G[e, d]; gz[1, d] += S[t, e, 3] * G[e, d]
        for q in range(len(WQ)):
            x = y = s0 = s1 = zx = zy = 0.
            for e in range(3): x += LQ[q, e] * P[t, e, 0]; y += LQ[q, e] * P[t, e, 1]; s0 += LQ[q, e] * S[t, e, 0]; s1 += LQ[q, e] * S[t, e, 1]; zx += LQ[q, e] * S[t, e, 2]; zy += LQ[q, e] * S[t, e, 3]
            s = s0 + s1; w = 1 - s * s; ex, ey = (x - ox) / h, (y - oy) / h; q2(ex, ey, N, D); dw = WQ[q] * A[t]
            for d in (0, 1):
                gs = g0[d] + g1[d]; gw = -2 * s * gs
                for j in range(9): g[j, d] = w * D[j, d] / h + N[j] * gw
                g[9, d] = g0[d] * s + s0 * gs; g[10, d] = g1[d] * s + s1 * gs; g[11, d] = gs * (s * x - zx) + s * (gs * x + (s if d == 0 else 0.) - gz[0, d]); g[12, d] = gs * (s * y - zy) + s * (gs * y + (s if d == 1 else 0.) - gz[1, d])
            for j in range(9): f[j] = w * N[j]
            f[9] = s0 * s; f[10] = s1 * s; f[11] = s * (s * x - zx); f[12] = s * (s * y - zy)
            if tr:
                ux = -LQ[q, 0] * v[t, 0, 0] - LQ[q, 1] * v[t, 1, 0] - LQ[q, 2] * v[t, 2, 0]; uy = -LQ[q, 0] * v[t, 0, 1] - LQ[q, 1] * v[t, 1, 1] - LQ[q, 2] * v[t, 2, 1]
                for j in range(13): ux += f[j] * u[t, j, 0]; uy += f[j] * u[t, j, 1]
                for j in range(13): c[j] = .5 * dw * (ux * g[j, 0] + uy * g[j, 1])
                for i in range(13):
                    for j in range(i): z = f[i] * c[j] - f[j] * c[i]; M[t, 0, i, j] += z; M[t, 0, j, i] -= z
            else:
                r = (1., ex - .5, ey - .5)
                for i in range(13):
                    I[t, i] += dw * f[i]; a, b, e_ = dw * f[i], dw * g[i, 0], dw * g[i, 1]
                    for j in range(13): M[t, 0, i, j] += a * f[j]; M[t, 1, i, j] += b * g[j, 0]; M[t, 2, i, j] += e_ * g[j, 1]; M[t, 3, i, j] += e_ * g[j, 0]
                    for k in range(3): R[t, k, i, 0] += r[k] * b; R[t, k, i, 1] += r[k] * e_
                for k in range(3): I[t, 13 + k] += dw * r[k]
    return M, R, I
@jit
def value(P, S, G, ox, oy, h, x, y, N, D, u):
    l1 = (x - P[0, 0]) * G[1, 0] + (y - P[0, 1]) * G[1, 1]; l2 = (x - P[0, 0]) * G[2, 0] + (y - P[0, 1]) * G[2, 1]; l0 = 1 - l1 - l2; s0 = l0 * S[0, 0] + l1 * S[1, 0] + l2 * S[2, 0]; s1 = l0 * S[0, 1] + l1 * S[1, 1] + l2 * S[2, 1]; s = s0 + s1; w = 1 - s * s; q2((x - ox) / h, (y - oy) / h, N, D); f3 = s * (s * x - l0 * S[0, 2] - l1 * S[1, 2] - l2 * S[2, 2]); f4 = s * (s * y - l0 * S[0, 3] - l1 * S[1, 3] - l2 * S[2, 3]); a = s0 * s * u[9, 0] + s1 * s * u[10, 0]; b = s0 * s * u[9, 1] + s1 * s * u[10, 1]; a += f3 * u[11, 0] + f4 * u[12, 0]; b += f3 * u[11, 1] + f4 * u[12, 1]
    for c in range(9): a += w * N[c] * u[c, 0]; b += w * N[c] * u[c, 1]
    return a, b
@jit
def spread(P, S, G, ox, oy, h, x, y, N, D, ux, uy, L):
    l1 = (x - P[0, 0]) * G[1, 0] + (y - P[0, 1]) * G[1, 1]; l2 = (x - P[0, 0]) * G[2, 0] + (y - P[0, 1]) * G[2, 1]; l0 = 1 - l1 - l2; s0 = l0 * S[0, 0] + l1 * S[1, 0] + l2 * S[2, 0]; s1 = l0 * S[0, 1] + l1 * S[1, 1] + l2 * S[2, 1]; s = s0 + s1; w = 1 - s * s; q2((x - ox) / h, (y - oy) / h, N, D); f3 = s * (s * x - l0 * S[0, 2] - l1 * S[1, 2] - l2 * S[2, 2]); f4 = s * (s * y - l0 * S[0, 3] - l1 * S[1, 3] - l2 * S[2, 3])
    for c in range(9): L[c, 0] += w * N[c] * ux; L[c, 1] += w * N[c] * uy
    L[9, 0] += s0 * s * ux; L[10, 0] += s1 * s * ux; L[9, 1] += s0 * s * uy; L[10, 1] += s1 * s * uy; L[11, 0] += f3 * ux; L[11, 1] += f3 * uy; L[12, 0] += f4 * ux; L[12, 1] += f4 * uy
@jit
def overlay(P, S, cell, u, Q, J, fac, P2, S2, cell2, ptr, nx, ny, h, LQ, WQ):
    """old field u (nt, 11, 2) on old pieces P, carried to Q with the factor fac: load on the new region's functions, integral of its square, integral, area, pieces"""
    L = np.zeros((len(P2), 13, 2)); E = ar = 0.; I = np.zeros(2); N, D = np.empty(9), np.empty((9, 2)); p, q = np.empty((12, 2)), np.empty((12, 2)); m = 0; GQ, G0, G2 = np.empty((3, 2)), np.empty((3, 2)), np.empty((len(P2), 3, 2))
    B = np.empty((len(P2), 4))
    for e in range(len(P2)): grads(P2[e], G2[e]); B[e] = (P2[e, :, 0].min(), P2[e, :, 0].max(), P2[e, :, 1].min(), P2[e, :, 1].max())
    for t in range(len(P)):
        V = Q[t]; grads(V, GQ); grads(P[t], G0); ox, oy = cell[t, 0] * h, cell[t, 1] * h; Et = at = 0.; a0, a1, b0, b1 = V[:, 0].min(), V[:, 0].max(), V[:, 1].min(), V[:, 1].max()
        for i in range(max(0, int(np.floor(a0 / h))), min(nx - 1, int(np.floor(a1 / h))) + 1):
            for j in range(max(0, int(np.floor(b0 / h))), min(ny - 1, int(np.floor(b1 / h))) + 1):
                for e in range(ptr[i * ny + j], ptr[i * ny + j + 1]):
                    if B[e, 1] <= a0 or B[e, 0] >= a1 or B[e, 3] <= b0 or B[e, 2] >= b1: continue
                    p[:3] = P2[e]; n = 3
                    for k in range(3):
                        f = (k + 1) % 3; n = clip_half(p, n, V[k, 0], V[k, 1], V[f, 0], V[f, 1], q); p, q = q, p
                        if n < 3: break
                    if n < 3: continue
                    m += 1; ox2, oy2 = cell2[e, 0] * h, cell2[e, 1] * h
                    for k in range(1, n - 1):
                        a = .5 * ((p[k, 0] - p[0, 0]) * (p[k + 1, 1] - p[0, 1]) - (p[k, 1] - p[0, 1]) * (p[k + 1, 0] - p[0, 0])); at += a
                        if not a > 0: continue
                        for z in range(len(WQ)):
                            x = LQ[z, 0] * p[0, 0] + LQ[z, 1] * p[k, 0] + LQ[z, 2] * p[k + 1, 0]; y = LQ[z, 0] * p[0, 1] + LQ[z, 1] * p[k, 1] + LQ[z, 2] * p[k + 1, 1]; dw = WQ[z] * a
                            l1 = (x - V[0, 0]) * GQ[1, 0] + (y - V[0, 1]) * GQ[1, 1]; l2 = (x - V[0, 0]) * GQ[2, 0] + (y - V[0, 1]) * GQ[2, 1]; l0 = 1 - l1 - l2
                            ux, uy = value(P[t], S[t], G0, ox, oy, h, l0 * P[t, 0, 0] + l1 * P[t, 1, 0] + l2 * P[t, 2, 0], l0 * P[t, 0, 1] + l1 * P[t, 1, 1] + l2 * P[t, 2, 1], N, D, u[t]); ux *= fac[t]; uy *= fac[t]; Et += dw * (ux * ux + uy * uy); I[0] += dw * ux; I[1] += dw * uy
                            spread(P2[e], S2[e], G2[e], ox2, oy2, h, x, y, N, D, dw * ux, dw * uy, L[e])
        E += Et; ar += at
    return L, E, I, ar, m
@jit
def points(P2, S2, cell2, A2, h, LQ, WQ, F):
    """load of values F (nt, nq, 2) at the pieces' own points; integral of the square"""
    L = np.zeros((len(P2), 13, 2)); E = 0.; N, D, G = np.empty(9), np.empty((9, 2)), np.empty((3, 2))
    for e in range(len(P2)):
        grads(P2[e], G)
        for z in range(len(WQ)):
            x = y = 0.
            for c in range(3): x += LQ[z, c] * P2[e, c, 0]; y += LQ[z, c] * P2[e, c, 1]
            dw = WQ[z] * A2[e]; E += dw * (F[e, z, 0] ** 2 + F[e, z, 1] ** 2); spread(P2[e], S2[e], G, cell2[e, 0] * h, cell2[e, 1] * h, h, x, y, N, D, dw * F[e, z, 0], dw * F[e, z, 1], L[e])
    return L, E
@jit
def at(X, P, S, cell, u, Q, fac, ptr0, nx, ny, h, near):
    """the field at places X, looked up on pieces moved to Q (parents within `near` cells); 0 where none holds the place"""
    r = np.zeros((len(X), 2)); N, D, G, G0 = np.empty(9), np.empty((9, 2)), np.empty((3, 2)), np.empty((3, 2))
    for n in range(len(X)):
        x, y = X[n]; ci, cj = int(x // h), int(y // h); best = -1e-7; bt = -1; b1 = b2 = 0.
        for i in range(max(0, ci - near), min(nx - 1, ci + near) + 1):
            for j in range(max(0, cj - near), min(ny - 1, cj + near) + 1):
                for t in range(ptr0[i * ny + j], ptr0[i * ny + j + 1]):
                    grads(Q[t], G); l1 = (x - Q[t, 0, 0]) * G[1, 0] + (y - Q[t, 0, 1]) * G[1, 1]; l2 = (x - Q[t, 0, 0]) * G[2, 0] + (y - Q[t, 0, 1]) * G[2, 1]; z = min(l1, l2, 1 - l1 - l2)
                    if z > best: best, bt, b1, b2 = z, t, l1, l2
        if bt < 0: continue
        t = bt; b0 = 1 - b1 - b2; grads(P[t], G0); a, b = value(P[t], S[t], G0, cell[t, 0] * h, cell[t, 1] * h, h, b0 * P[t, 0, 0] + b1 * P[t, 1, 0] + b2 * P[t, 2, 0], b0 * P[t, 0, 1] + b1 * P[t, 1, 1] + b2 * P[t, 2, 1], N, D, u[t]); r[n, 0] = fac[t] * a; r[n, 1] = fac[t] * b
    return r
