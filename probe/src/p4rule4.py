"""Where the cells go, from the outline alone (plane). Every wall point asks for a size s; a leaf of edge H is split if H > s + beta * (its distance to the point).
s = the least of:  t / rho                 t: radius of curvature; where two faces have solid between them, its thickness (faces that meet at a tip too:
                                               nearer to the tip than the size e / eps the tip itself asks, the thickness found at that distance)
                   max(g / gamma, l / kappa)   g: diameter of the largest ball of fluid touching the wall there (any other wall, the same body's too);
                                               l: length along the wall over which the gap doubles, g = tilt * l + K l^2 / 2
                   e / eps  at a corner     e: distance from the corner to the nearest wall that does not meet in it (far ends of its own two faces count), through fluid or solid
Ends of a face stop a ball too: a face counts only where the ball touches it, never along its endless line. No owner is asked for."""
import numpy as np
from p4geo import jit, ends, dist1
from p4place import at, cellmin, length

def merge(L, own, start):
    """one closed curve -> primitives [kind, own, ...as geo], neighbours joined to one arc where they are one circle; vertices"""
    P = [np.array(p, float) for p in L]
    out = []
    for p in P:
        q = out[-1] if out else None
        if q is not None and p[0] == 1 == q[0] and np.allclose(p[2:5], q[2:5], atol=1e-12) and p[7] == q[7]:
            q[5], q[6] = min(p[5], q[5]), max(p[6], q[6])
        else:
            out.append(p.copy())
    if len(out) > 1 and out[0][0] == 1 == out[-1][0] and np.allclose(out[0][2:5], out[-1][2:5], atol=1e-12) and out[0][7] == out[-1][7]:
        z = out.pop(); w = z[6] - z[5]; q = out[0]
        if q[7] > 0: q[5] -= w
        else: q[6] += w
    n = len(out); V = []
    if n > 1:
        for i in range(n):
            a, b = out[i], out[(i + 1) % n]
            ta, tb = tangent(a, 1), tangent(b, 0)
            if abs(ta[0] * tb[1] - ta[1] * tb[0]) > 1e-6 or ta @ tb < 0:
                x = np.array(ends(b)[:2]); V.append((*x, own, start + i, start + (i + 1) % n))
    return out, V


def tangent(p, end):
    if p[0] == 0:
        d = p[4:6] - p[2:4]; return d / np.hypot(*d)
    a = (p[6] if end else p[5]) if p[7] > 0 else (p[5] if end else p[6])
    return p[7] * np.array([-np.sin(a), np.cos(a)])


@jit
def ball(p, x, y, mx, my):
    """diameter of the ball touching at (x, y), centre along m, that also touches p; is the touching point inside p (not at an end); do the two walls face each other there"""
    b = np.inf; ok = False; vx = vy = 0.
    if p[0] == 0:
        dx, dy = p[4] - p[2], p[5] - p[3]; L = np.hypot(dx, dy); tx, ty = dx / L, dy / L; nx, ny = -ty, tx
        d = nx * (x - p[2]) + ny * (y - p[3])
        if d < 0: nx, ny, d = -nx, -ny, -d
        q = 1 - (mx * nx + my * ny)
        if q > 1e-12 and d > 1e-14:
            c = d / q; u = tx * (x + c * mx - p[2]) + ty * (y + c * my - p[3])
            if -1e-12 * L <= u <= L * (1 + 1e-12): return 2 * c, True, mx * nx + my * ny < -1e-9
    else:
        qx, qy, R = x - p[2], y - p[3], p[4]; q = np.hypot(qx, qy); qm = qx * mx + qy * my; num = (R - q) * (R + q); am = .5 * (p[5] + p[6]); face = False
        for s in (1., -1.):
            den = 2 * (qm + s * R)
            if abs(den) < 1e-13 * R: continue
            c = num / den
            if not c > 1e-14: continue
            ux, uy = qx + c * mx, qy + c * my; o = 1. if s < 0 or c <= R else -1.; a = np.arctan2(o * uy, o * ux); a = am + (a - am + np.pi) % (2 * np.pi) - np.pi
            if p[5] - 1e-9 <= a <= p[6] + 1e-9 and 2 * c < b: b = 2 * c; ok = True; face = (R * np.cos(a) - ux) * mx + (R * np.sin(a) - uy) * my > 1e-9 * c
        if ok: return b, True, face
    e = ends(p)
    for k in (0, 2):                                           # an end of p stops the ball: the corner there asks for itself
        wx, wy = e[k] - x, e[k + 1] - y; d = wx * mx + wy * my; r = np.hypot(wx, wy)
        if d > 1e-9 * r and r > 1e-14: b = min(b, r * r / d)
    return b, False, False


@jit
def asks(P, nb, R0, j, T, rho, gam, kap):
    """s, gap, thickness at the points T of primitive j. R0: at each end of a primitive, the size its corner asks (-1: no corner, the outline goes smoothly on)"""
    n = len(T); S = np.empty(n); G = np.empty(n); A = np.empty(n); X = np.empty((n, 2)); p = P[j]; kp = p[7] / p[4] if p[0] == 1 else 0.; Lp = length(p)
    for i in range(n):
        x, y, mx, my = at(p, T[i]); X[i] = (x, y)               # m points into the solid
        t = p[4] if p[0] == 1 else np.inf; g = np.inf; f = np.inf
        for k in range(len(P)):
            if k == j: continue
            q = P[k]
            if nb[j, 0] == k or nb[j, 1] == k:                  # faces that meet: thickness only, where they face each other
                u = T[i] if p[0] == 0 or p[7] > 0 else 1 - T[i]; w = u        # share of the way from the start of p, along the outline
                if nb[j, 1] == k and R0[j, 1] > 0: w = min(w, 1 - R0[j, 1] / Lp)
                if nb[j, 0] == k and R0[j, 0] > 0: w = max(w, R0[j, 0] / Lp)
                a, b, c, d = at(p, w if p[0] == 0 or p[7] > 0 else 1 - w); d, ok, face = ball(q, a, b, c, d)
                if ok and face: t = min(t, d)
                continue
            d, ok, face = ball(q, x, y, mx, my)
            if ok: t = min(t, d)
            d, ok, face = ball(q, x, y, -mx, -my)
            if d < g:
                g = d; f = np.inf
                if ok:
                    K = abs(kp + (q[7] / q[4] if q[0] == 1 else 0.))
                    if p[0] == 0 and q[0] == 0:
                        tilt = abs((p[4] - p[2]) * (q[5] - q[3]) - (p[5] - p[3]) * (q[4] - q[2])) / np.hypot(p[4] - p[2], p[5] - p[3]) / np.hypot(q[4] - q[2], q[5] - q[3]); l = g / tilt if tilt > 1e-12 else np.inf
                    else: l = np.sqrt(2 * g / K) if K > 1e-12 else np.inf
                    f = max(g / gam, l / kap)
        S[i] = min(t / rho, f); G[i] = g; A[i] = t
    return S, G, A, X


class Wanted:
    """curves: list of (pieces of one closed curve, owner). num: rho, gamma, kappa, eps, beta"""
    def __init__(w, curves, h, Kmax, num, fine=2., margin=1.):   # margin: each point speaks for its whole interval
        P, V, nb = [], [], []
        for L, own in curves:
            s = len(P); a, v = merge(L, own, s); n = len(a)
            for i, q in enumerate(a): q[1] = own; nb.append((s + (i - 1) % n, s + (i + 1) % n) if n > 1 else (-1, -1))
            P += a; V += v
        P = w.P = np.array(P); nb = np.array(nb); rho, gam, kap, eps, w.beta = (num[k] for k in ('rho', 'gamma', 'kappa', 'eps', 'beta')); w.h, w.K = h, Kmax
        X, S = [], []; w.gaps = []; w.edges = []; R0 = np.full((len(P), 2), -1.); tiny = h / 2**Kmax / 4
        for x, y, own, i, j in V:
            a, b = ends(P[i]), ends(P[j]); e = min([dist1(P[k], x, y)[0] for k in range(len(P)) if k not in (i, j)] + [np.hypot(a[0] - x, a[1] - y), np.hypot(b[2] - x, b[3] - y)])
            w.edges.append((x, y, e)); X.append(np.array([[x, y]])); S.append(np.array([e / eps])); R0[i, 1] = R0[j, 0] = e / eps
        for j, p in enumerate(P):
            Ln = np.hypot(p[4] - p[2], p[5] - p[3]) if p[0] == 0 else p[4] * (p[6] - p[5]); m = max(2, int(np.ceil(Ln * 8 * fine / h))); T = (np.arange(m) + .5) / m; dl = np.full(m, Ln / m)
            for it in range(40):
                s, g, a, x = asks(P, nb, R0, j, T, rho, gam, kap); z = (dl > .25 / fine * s) & (dl > tiny / fine)
                X.append(x[~z]); S.append(np.maximum(s - margin * w.beta * dl, .5 * s)[~z]); w.gaps.append(np.c_[x[~z], g[~z]])
                if not z.any(): break
                T, dl = np.repeat(T[z], 3), np.repeat(dl[z] / 3, 3); T = T + np.tile([-1., 0, 1.], int(z.sum())) * dl / Ln
        X, S = np.concatenate(X), np.concatenate(S); k = np.flatnonzero(S < 4 * h); k = k[np.argsort(S[k])]; w.Y, w.S = X[k], S[k]; w.gaps = np.concatenate(w.gaps)

    def split(w, c, H): return cellmin(w.Y, w.S, w.beta, np.asarray(c, float) * H, H) < H * (1 - 1e-9)

    def cells(w, i0, i1):
        I, J = [q.ravel() for q in np.meshgrid(np.arange(i0[0], i1[0]), np.arange(i0[1], i1[1]), indexing='ij')]; L = [np.stack([I, J], 1)]; O = np.array([(0, 0), (0, 1), (1, 0), (1, 1)]); S = []
        for k in range(w.K):
            m = w.split(L[-1], w.h / 2**k)
            if not m.any(): break
            S.append(L[-1][m]); L.append((2 * L[-1][m][:, None] + O).reshape(-1, 2))
        w.capped = int(w.split(L[-1], w.h / 2**w.K).sum()) if len(L) == w.K + 1 else 0
        N = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
        for k in range(len(S) - 1, 0, -1):
            q = np.unique((S[k][:, None] + N).reshape(-1, 2), axis=0) >> 1; t = q >> (k - 1); q = q[((t >= i0) & (t < i1)).all(1)]; S[k - 1] = np.unique(np.concatenate([S[k - 1], q]), axis=0)
        return [L[0]] + [(2 * s[:, None] + O).reshape(-1, 2) for s in S]


def leaves(C):
    out = []
    for k, c in enumerate(C):
        if k + 1 < len(C):
            p = C[k + 1] >> 1; q = 1 << 40; key = lambda z: z[:, 0] * q + z[:, 1]; c = c[~np.isin(key(c), key(p))]
        out.append(c)
    return out


def mark(w, C):
    """leaves of a finished tree that the rule would still split, and the most halvings missing"""
    n, most = 0, 0.
    for k, c in enumerate(leaves(C)):
        if not len(c): continue
        H = w.h / 2**k; s = cellmin(w.Y, w.S, w.beta, c * H, H); m = s < H * (1 - 1e-9); n += int(m.sum())
        if m.any(): most = max(most, float(np.log2(H / s[m].min())))
    return n, round(most, 2)
