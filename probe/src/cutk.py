"""2-D cut-cell unsteady Stokes flow around one moving convex body in a turned square room, on a fixed uniform lattice.
u = w V + s U: V a lattice Q2 function, w = 1 / (1 + h Phi), s = Phi_body / (Phi_body + Phi_room), Phi = (1/2) int n.r / r^3 ds over the walls.
Rows int q div u = 0 for q = 1, x, y (centred) on every connected wet piece of a cell. Backward Euler, no transport; old field as a load.
Coordinates: the body and the room are fixed data; the lattice is shifted by an origin (ox, oy)."""
import numpy as np, numba as nb
jit = nb.njit(cache=True, error_model='numpy')


def gl(n):
    x, w = np.polynomial.legendre.leggauss(n); return (x + 1) / 2, w / 2


@jit
def seg_phi(px, py, qx, qy, x, y):
    L = np.hypot(qx - px, qy - py); tx, ty = (qx - px) / L, (qy - py) / L; nx, ny = -ty, tx
    wx, wy = px - x, py - y; d = nx * wx + ny * wy
    if abs(d) < 1e-15: d = 1e-15
    t1 = tx * wx + ty * wy; t2 = t1 + L; r1, r2 = np.hypot(d, t1), np.hypot(d, t2)
    I3 = (t2 * t2 - t1 * t1) / (r1 * r2 * (t2 * r1 + t1 * r2)) if t1 * t2 > 0 else (t2 / r2 - t1 / r1) / (d * d)
    gn = I3 + (t2 / r2 ** 3 - t1 / r1 ** 3); gt = -d * (r2 ** -3 - r1 ** -3)
    return .5 * d * I3, .5 * (gn * nx + gt * tx), .5 * (gn * ny + gt * ty)


def disc_table(R, n=3000):
    """d Phi(d) and its derivative in log d, on a uniform grid of log d from log 1e-13 to log 40"""
    from scipy.interpolate import CubicSpline
    lx = np.linspace(np.log(1e-13), np.log(40.), n); G = np.empty(n); x, w = np.polynomial.legendre.leggauss(400)
    for i, l in enumerate(lx):
        d = np.exp(l); D = R + d; b = d / np.sqrt(R * D); U = np.arcsinh(np.pi / b)      # th = b sinh(u) resolves the near root
        # n.r with n into the fluid, r = x - y: D cos th - R = d - 2 D sin^2(th/2)
        def g(u):
            th = b * np.sinh(u); s2 = np.sin(.5 * th) ** 2; r2 = d * d + 4 * D * R * s2
            return d * (d - 2 * D * s2) * R / r2 ** 1.5 * b * np.cosh(u)
        u = .5 * U * (x + 1); G[i] = np.sum(g(u) * w) * .5 * U
    cs = CubicSpline(lx, G); return np.stack([G, cs(lx, 1)]), lx[0], lx[1] - lx[0]


@jit
def phis(kind, P, R, tab, l0, dl, RM, cx, cy, x, y):
    """Phi of the body (kind 0 disc, 1 polygon P about its centre) and of the room RM (vertices; the solid is outside)"""
    if kind == 0:
        dx, dy = x - cx, y - cy; D = np.hypot(dx, dy); d = max(D - R, 1.01e-13); s = (np.log(d) - l0) / dl; i = min(max(int(s), 0), tab.shape[1] - 2); t = s - i
        a, b, ma, mb = tab[0, i], tab[0, i + 1], tab[1, i] * dl, tab[1, i + 1] * dl
        G = a * (1 + 2 * t) * (1 - t) ** 2 + ma * t * (1 - t) ** 2 + b * t * t * (3 - 2 * t) + mb * t * t * (t - 1)
        dG = (6 * t * (t - 1) * (a - b) + ma * (1 - t) * (1 - 3 * t) + mb * t * (3 * t - 2)) / dl
        f = G / d; g = (dG - G) / (d * d); b0, b1, b2 = f, g * dx / D, g * dy / D
    else:
        b0 = b1 = b2 = 0.; n = len(P)
        for k in range(n):
            m = (k + 1) % n; f, gx, gy = seg_phi(cx + P[k, 0], cy + P[k, 1], cx + P[m, 0], cy + P[m, 1], x, y); b0 += f; b1 += gx; b2 += gy
    r0 = r1 = r2 = 0.; n = len(RM)
    for k in range(n):
        m = (k + 1) % n; f, gx, gy = seg_phi(RM[m, 0], RM[m, 1], RM[k, 0], RM[k, 1], x, y); r0 += f; r1 += gx; r2 += gy
    return b0, b1, b2, r0, r1, r2


@jit
def yrange(kind, P, R, cx, cy, x):
    """the convex set's y interval at x; (1, 0) when empty"""
    if kind == 0:
        q = R * R - (x - cx) ** 2
        if q <= 0: return 1., 0.
        q = np.sqrt(q); return cy - q, cy + q
    lo, hi = np.inf, -np.inf; n = len(P)
    for k in range(n):
        ax, ay, bx, by = cx + P[k, 0], cy + P[k, 1], cx + P[(k + 1) % n, 0], cy + P[(k + 1) % n, 1]
        if (ax - x) * (bx - x) <= 0 and ax != bx: v = ay + (x - ax) / (bx - ax) * (by - ay); lo = min(lo, v); hi = max(hi, v)
    if not lo <= hi: return 1., 0.
    return lo, hi


@jit
def xrange_(kind, P, R, cx, cy, y):
    """the same along a line y = const"""
    if kind == 0:
        q = R * R - (y - cy) ** 2
        if q <= 0: return 1., 0.
        q = np.sqrt(q); return cx - q, cx + q
    lo, hi = np.inf, -np.inf; n = len(P)
    for k in range(n):
        ax, ay, bx, by = cx + P[k, 0], cy + P[k, 1], cx + P[(k + 1) % n, 0], cy + P[(k + 1) % n, 1]
        if (ay - y) * (by - y) <= 0 and ay != by: v = ax + (y - ay) / (by - ay) * (bx - ax); lo = min(lo, v); hi = max(hi, v)
    if not lo <= hi: return 1., 0.
    return lo, hi


@jit
def breaks(kind, P, R, cx, cy, x0, x1, y0, y1, B, n):
    """adds the x where the set's boundary has a corner or an extreme, or meets y = y0, y1"""
    if kind == 0:
        for v in (cx - R, cx + R):
            if x0 < v < x1: B[n] = v; n += 1
        for y in (y0, y1):
            q = R * R - (y - cy) ** 2
            if q > 0:
                for s in (-1., 1.):
                    v = cx + s * np.sqrt(q)
                    if x0 < v < x1: B[n] = v; n += 1
        return n
    m = len(P)
    for k in range(m):
        ax, ay, bx, by = cx + P[k, 0], cy + P[k, 1], cx + P[(k + 1) % m, 0], cy + P[(k + 1) % m, 1]
        if x0 < ax < x1: B[n] = ax; n += 1
        for y in (y0, y1):
            if (ay - y) * (by - y) < 0:
                v = ax + (y - ay) / (by - ay) * (bx - ax)
                if x0 < v < x1: B[n] = v; n += 1
    return n


@jit
def strips(kind, P, R, RM, cx, cy, old, ox_, oy_, x0, y0, h, B, LB, IV, bits):
    """vertical strips of one cell. B: the breaks; LB[s, j]: the piece label of interval j (0 below the body, 1 above); returns (number of breaks, pieces)"""
    x1, y1 = x0 + h, y0 + h; tiny = 1e-13 * h; B[0] = x0; B[1] = x1; n = 2
    n = breaks(kind, P, R, cx, cy, x0, x1, y0, y1, B, n); n = breaks(1, RM, 0., 0., 0., x0, x1, y0, y1, B, n)
    if old: n = breaks(kind, P, R, ox_, oy_, x0, x1, y0, y1, B, n)
    B[:n] = np.sort(B[:n]); m = 1
    for i in range(1, n):
        if B[i] - B[m - 1] > tiny: B[m] = B[i]; m += 1
    n = m; np_ = 0; LB[:n] = -1; PAR = np.zeros(4 * n + 4, np.int64)
    # intervals at the two ends and the middle of every strip
    for s in range(n - 1):
        for e in range(3):
            x = B[s] + (1e-9 if e == 0 else 1 - 1e-9 if e == 1 else .5) * (B[s + 1] - B[s])
            a, b = yrange(1, RM, 0., 0., 0., x); a, b = max(a, y0), min(b, y1); l, u = yrange(kind, P, R, cx, cy, x); IV[s, e, :, 0] = 1; IV[s, e, :, 1] = 0
            if a >= b: continue
            if l > u:                                                                # no body: one interval, kept as j = 0; at a strip's end it stands for both sides of the body
                IV[s, e, 0, 0] = a; IV[s, e, 0, 1] = b
                if e < 2: IV[s, e, 1, 0] = a; IV[s, e, 1, 1] = b
            else:
                if min(l, b) > a: IV[s, e, 0, 0] = a; IV[s, e, 0, 1] = min(l, b)
                if b > max(u, a): IV[s, e, 1, 0] = max(u, a); IV[s, e, 1, 1] = b
        for j in range(2):
            if IV[s, 2, j, 1] - IV[s, 2, j, 0] > tiny:
                LB[s, j] = np_; PAR[np_] = np_; np_ += 1
        if s and bits:
            for j in range(2):
                for k in range(2):
                    if LB[s, j] >= 0 and LB[s - 1, k] >= 0 and min(IV[s, 0, j, 1], IV[s - 1, 1, k, 1]) - max(IV[s, 0, j, 0], IV[s - 1, 1, k, 0]) > tiny:
                        p, q = LB[s, j], LB[s - 1, k]
                        while PAR[p] != p: p = PAR[p]
                        while PAR[q] != q: q = PAR[q]
                        PAR[max(p, q)] = min(p, q)
    if not bits:                                                               # one set of rows a cell: all its fluid is one piece
        for t in range(n - 1):
            for j in range(2):
                if LB[t, j] >= 0: LB[t, j] = 0
        return n, min(np_, 1)
    nc = 0; NEW = np.full(np_ + 1, -1)
    for p in range(np_):
        if PAR[p] == p: NEW[p] = nc; nc += 1
    for s in range(n - 1):
        for j in range(2):
            if LB[s, j] >= 0:
                p = LB[s, j]
                while PAR[p] != p: p = PAR[p]
                LB[s, j] = NEW[p]
    return n, nc


@jit
def near(kind, P, R, cx, cy, x0, y0, h, pad):
    r = R
    if kind:
        for k in range(len(P)): r = max(r, np.hypot(P[k, 0], P[k, 1]))
    dx, dy = max(x0 - cx, 0., cx - x0 - h), max(y0 - cy, 0., cy - y0 - h); return dx * dx + dy * dy < (r + pad) ** 2


@jit
def whole(RM, x0, y0, h):
    """0: outside the room, 1: cut, 2: inside"""
    n = len(RM); ins = True
    for k in range(n):
        ax, ay, bx, by = RM[k, 0], RM[k, 1], RM[(k + 1) % n, 0], RM[(k + 1) % n, 1]; c = 0
        for q in range(4):
            v = (bx - ax) * (y0 + h * (q // 2) - ay) - (by - ay) * (x0 + h * (q % 2) - ax)
            if v > 0: c += 1
        if c == 0: return 0
        if c < 4: ins = False
    return 2 if ins else 1


@jit
def pieces(kind, P, R, RM, cx, cy, ox, oy, h, M, X, W, bits):
    """count, area and centroid of every cell's pieces (cells near the body only; elsewhere -1)"""
    C = np.full(M * M, -1); Q = np.zeros((M * M, 4, 3)); B = np.zeros(64); LB = np.zeros((64, 2), np.int64); IV = np.zeros((64, 3, 2, 2))
    for i in range(M):
        for j in range(M):
            x0, y0 = ox + i * h, oy + j * h; k = i * M + j
            if not near(kind, P, R, cx, cy, x0, y0, h, .1 * h) or whole(RM, x0, y0, h) == 0: continue
            n, nc = strips(kind, P, R, RM, cx, cy, False, 0., 0., x0, y0, h, B, LB, IV, bits); C[k] = nc
            for s in range(n - 1):
                for g in range(len(X)):
                    sn = np.sin(.5 * np.pi * X[g]); xx = B[s] + (B[s + 1] - B[s]) * sn * sn; wx = W[g] * (B[s + 1] - B[s]) * .5 * np.pi * np.sin(np.pi * X[g])
                    a, b = yrange(1, RM, 0., 0., 0., xx); a, b = max(a, y0), min(b, y0 + h); l, u = yrange(kind, P, R, cx, cy, xx)
                    for q in range(2):
                        if LB[s, q] < 0: continue
                        a1, b1 = (a, b) if l > u else ((a, min(l, b)) if q == 0 else (max(u, a), b))
                        if b1 > a1: z = LB[s, q]; Q[k, z, 0] += wx * (b1 - a1); Q[k, z, 1] += wx * (b1 - a1) * xx; Q[k, z, 2] += wx * .5 * (b1 * b1 - a1 * a1)
            for z in range(nc):
                if Q[k, z, 0] > 0: Q[k, z, 1] /= Q[k, z, 0]; Q[k, z, 2] /= Q[k, z, 0]
    return C, Q


@jit
def q2(t, h, N, D):
    N[0] = (1 - t) * (1 - 2 * t); N[1] = 4 * t * (1 - t); N[2] = t * (2 * t - 1); D[0] = (4 * t - 3) / h; D[1] = (4 - 8 * t) / h; D[2] = (4 * t - 1) / h


@jit
def assemble(kind, P, R, tab, l0, dl, RM, cn, co, first, ox, oy, h, M, Vo, Uo, rdt, mu, X1, W1, X2, W2, smap, eps, E0, bits):
    """element sums: AI (cell, 18, 18), pieces' rows, the columns of the body's velocity (T), loads"""
    W = 2 * M + 1; nd = 2 * W * W; nc_ = M * M; cells = np.empty(nc_, np.int64); ne = 0
    for k in range(nc_):
        if whole(RM, ox + (k // M) * h, oy + (k % M) * h, h): cells[ne] = k; ne += 1
    A = np.zeros((ne, 18, 18)); mxr = ne + 4 * M + 200; Bm = np.zeros((mxr, 3, 18)); BT = np.zeros((mxr, 3, 2)); rcell = np.empty(mxr, np.int64); rlab = np.empty(mxr, np.int64); rar = np.zeros(mxr); nr = 0
    AT = np.zeros((nd, 2)); f = np.zeros(nd); TT = np.zeros((2, 2)); fT = np.zeros(2); nodes = np.empty((ne, 9), np.int64)
    Br = np.zeros(64); LB = np.zeros((64, 2), np.int64); IV = np.zeros((64, 3, 2, 2)); mp = 64 * max(len(X1), len(X2)) ** 2
    qx, qy, qw = np.empty(mp), np.empty(mp), np.empty(mp); ql = np.empty(mp, np.int64); qi = np.empty(mp, np.int64); e = 0
    N1, N2, D1, D2 = np.empty(3), np.empty(3), np.empty(3), np.empty(3); N, gx, gy, No = np.empty(9), np.empty(9), np.empty(9), np.empty(9); G = np.empty((18, 4)); cut2 = np.empty(6); fN = np.empty(9); fi = np.empty((2, 2))
    for ie in range(ne):
        k = cells[ie]; i, j = k // M, k % M; x0, y0 = ox + i * h, oy + j * h
        for a in range(9): nodes[ie, a] = (2 * i + a % 3) + W * (2 * j + a // 3)
        wh = whole(RM, x0, y0, h); nq = 0; nn = near(kind, P, R, cn[0], cn[1], x0, y0, h, 1.5 * h) or near(kind, P, R, co[0], co[1], x0, y0, h, 1.5 * h); npc = 1
        if wh == 2 and not nn:
            for a in range(len(X1)):
                for b in range(len(X1)): qx[nq] = x0 + h * X1[a]; qy[nq] = y0 + h * X1[b]; qw[nq] = h * h * W1[a] * W1[b]; ql[nq] = 0; qi[nq] = 0; nq += 1
        else:
            n, npc = strips(kind, P, R, RM, cn[0], cn[1], True, co[0], co[1], x0, y0, h, Br, LB, IV, bits)
            for s in range(n - 1):
                dx = Br[s + 1] - Br[s]
                for g in range(len(X2)):
                    if smap: sn = np.sin(.5 * np.pi * X2[g]); xx = Br[s] + dx * sn * sn; wx = W2[g] * dx * .5 * np.pi * np.sin(np.pi * X2[g])
                    else: xx = Br[s] + dx * X2[g]; wx = W2[g] * dx
                    a, b = yrange(1, RM, 0., 0., 0., xx); a, b = max(a, y0), min(b, y0 + h); l, u = yrange(kind, P, R, cn[0], cn[1], xx); lo, uo = yrange(kind, P, R, co[0], co[1], xx)
                    for q in range(2):
                        if LB[s, q] < 0: continue
                        a1, b1 = (a, b) if l > u else ((a, min(l, b)) if q == 0 else (max(u, a), b))
                        if not b1 > a1: continue
                        cut2[0] = a1; m = 1
                        if lo <= uo:
                            for v in (lo, uo):
                                if a1 < v < b1: cut2[m] = v; m += 1
                        cut2[m] = b1
                        for t in range(m):
                            L = cut2[t + 1] - cut2[t]; ins = lo <= uo and lo < .5 * (cut2[t] + cut2[t + 1]) < uo
                            for g2 in range(len(X2)): qx[nq] = xx; qy[nq] = cut2[t] + L * X2[g2]; qw[nq] = wx * L * W2[g2]; ql[nq] = LB[s, q]; qi[nq] = ins; nq += 1
        if nq and not (wh == 2 and not nn): A[ie] += eps * E0            # keeps the lattice functions on a cut cell independent in doubles
        r0 = nr
        for z in range(npc): rcell[nr] = k; rlab[nr] = z; nr += 1
        sx, sy = np.zeros(npc), np.zeros(npc)
        for q in range(nq): z = ql[q]; rar[r0 + z] += qw[q]; sx[z] += qw[q] * qx[q]; sy[z] += qw[q] * qy[q]
        for q in range(nq):
            x, y, w0 = qx[q], qy[q], qw[q]; b0, b1, b2, c0, c1, c2 = phis(kind, P, R, tab, l0, dl, RM, cn[0], cn[1], x, y); F = b0 + c0; F1, F2 = b1 + c1, b2 + c2
            w = 1 / (1 + h * F); w1, w2 = -h * w * w * F1, -h * w * w * F2; sh = b0 / F; s1, s2 = (b1 - sh * F1) / F, (b2 - sh * F2) / F
            q2((x - x0) / h, h, N1, D1); q2((y - y0) / h, h, N2, D2); ux = uy = 0.
            if first: pass
            elif qi[q]: ux, uy = Uo[0], Uo[1]
            else:
                if cn[0] == co[0] and cn[1] == co[1]: wo, so = w, sh
                else: d0, _, _, e0, _, _ = phis(kind, P, R, tab, l0, dl, RM, co[0], co[1], x, y); wo = 1 / (1 + h * (d0 + e0)); so = d0 / (d0 + e0)
                for a in range(9): v = wo * N1[a % 3] * N2[a // 3]; ux += v * Vo[2 * nodes[ie, a]]; uy += v * Vo[2 * nodes[ie, a] + 1]
                ux += so * Uo[0]; uy += so * Uo[1]
            for a in range(9):
                p, r = a % 3, a // 3; v = N1[p] * N2[r]; N[a] = w * v; gx[a] = w * D1[p] * N2[r] + w1 * v; gy[a] = w * N1[p] * D2[r] + w2 * v
            Ae = A[ie]; m_, k_ = w0 * rdt, w0 * mu
            for a in range(9):
                na, ga, ha = N[a] * m_, gx[a] * k_, gy[a] * k_
                for b in range(9):
                    c = na * N[b] + ga * gx[b] + ha * gy[b]
                    Ae[2 * a, 2 * b] += c + ga * gx[b]; Ae[2 * a + 1, 2 * b + 1] += c + ha * gy[b]; Ae[2 * a, 2 * b + 1] += ha * gx[b]; Ae[2 * a + 1, 2 * b] += ga * gy[b]
                c = na * sh + ga * s1 + ha * s2; I = 2 * nodes[ie, a]
                AT[I, 0] += c + ga * s1; AT[I + 1, 1] += c + ha * s2; AT[I, 1] += ha * s1; AT[I + 1, 0] += ga * s2; f[I] += na * ux; f[I + 1] += na * uy
            c = m_ * sh * sh + k_ * (s1 * s1 + s2 * s2); TT[0, 0] += c + k_ * s1 * s1; TT[1, 1] += c + k_ * s2 * s2; TT[0, 1] += k_ * s1 * s2; TT[1, 0] += k_ * s1 * s2; fT[0] += m_ * sh * ux; fT[1] += m_ * sh * uy
            z = r0 + ql[q]; rx, ry = (x - sx[ql[q]] / rar[z]) / h, (y - sy[ql[q]] / rar[z]) / h
            if not bits and kind:                                                 # polygon: rows x, y by parts: - int u_x / h here, the boundary part below
                BT[z, 1, 0] -= w0 * sh / h; BT[z, 2, 1] -= w0 * sh / h
                for a in range(9): Bm[z, 1, 2 * a] -= w0 * N[a] / h; Bm[z, 2, 2 * a + 1] -= w0 * N[a] / h
                continue
            for r in range(0 if bits else 1, 3):
                v = w0 * (1. if r == 0 else rx if r == 1 else ry); BT[z, r, 0] += v * s1; BT[z, r, 1] += v * s2
                for a in range(9): Bm[z, r, 2 * a] += v * gx[a]; Bm[z, r, 2 * a + 1] += v * gy[a]
        if bits or npc == 0: continue
        # row 1 as fluxes through the wet faces (one rule a face, the same from both sides) and the body's own wall
        xm, ym = sx[0] / rar[r0], sy[0] / rar[r0]
        for fc in range(4):
            ax = fc // 2; pos = (x0 if ax == 0 else y0) + (fc % 2) * h; a0 = y0 if ax == 0 else x0; sg = 1. if fc % 2 else -1.
            pos = (ox + (i + fc % 2) * h) if ax == 0 else (oy + (j + fc % 2) * h)
            if ax == 0: a, b = yrange(1, RM, 0., 0., 0., pos); l, u = yrange(kind, P, R, cn[0], cn[1], pos)
            else: a, b = xrange_(1, RM, 0., 0., 0., pos); l, u = xrange_(kind, P, R, cn[0], cn[1], pos)
            a, b = max(a, a0), min(b, a0 + h)
            if not b > a: continue
            fi[0, 0] = a; fi[0, 1] = b if l > u else min(l, b); fi[1, 0] = max(u, a); fi[1, 1] = b if l <= u else a - 1.
            for q in range(2):
                L = fi[q, 1] - fi[q, 0]
                if not L > 0: continue
                for g in range(len(X2)):
                    z = fi[q, 0] + L * X2[g]; x, y = (pos, z) if ax == 0 else (z, pos); b0, b1, b2, c0, c1, c2 = phis(kind, P, R, tab, l0, dl, RM, cn[0], cn[1], x, y); F = b0 + c0; w = 1 / (1 + h * F); v = sg * L * W2[g]
                    q2((x - x0) / h, h, N1, D1); q2((y - y0) / h, h, N2, D2)
                    rx, ry = ((x - xm) / h, (y - ym) / h) if kind else (0., 0.)
                    for a_ in range(9): t_ = v * w * N1[a_ % 3] * N2[a_ // 3]; Bm[r0, 0, 2 * a_ + ax] += t_; Bm[r0, 1, 2 * a_ + ax] += t_ * rx; Bm[r0, 2, 2 * a_ + ax] += t_ * ry
                    t_ = v * b0 / F; BT[r0, 0, ax] += t_; BT[r0, 1, ax] += t_ * rx; BT[r0, 2, ax] += t_ * ry
        if not (wh == 2 and not nn):
            for s in range(n - 1):
                l, u = yrange(kind, P, R, cn[0], cn[1], .5 * (Br[s] + Br[s + 1])); a, b = yrange(1, RM, 0., 0., 0., .5 * (Br[s] + Br[s + 1])); a, b = max(a, y0), min(b, y0 + h)
                if l > u: continue
                dx = Br[s + 1] - Br[s]
                if kind == 0:                                                            # disc: the wall's normal integral in closed form
                    l0_, u0_ = yrange(kind, P, R, cn[0], cn[1], Br[s]); l1_, u1_ = yrange(kind, P, R, cn[0], cn[1], Br[s + 1])
                    if l0_ > u0_: l0_ = u0_ = cn[1]
                    if l1_ > u1_: l1_ = u1_ = cn[1]
                    if a < l < b: BT[r0, 0, 0] -= l1_ - l0_; BT[r0, 0, 1] += dx
                    if a < u < b: BT[r0, 0, 0] += u1_ - u0_; BT[r0, 0, 1] -= dx
                    continue
                for g in range(len(X2)):
                    xx = Br[s] + dx * X2[g]; wx = W2[g] * dx
                    l_, u_ = yrange(kind, P, R, cn[0], cn[1], xx)
                    for q in range(2):
                        yy, sg, on = (l_, 1., a < l < b) if q == 0 else (u_, -1., a < u < b)
                        if not on: continue
                        l1_, u1_ = yrange(kind, P, R, cn[0], cn[1], Br[s] + .25 * dx); l2_, u2_ = yrange(kind, P, R, cn[0], cn[1], Br[s] + .75 * dx); sl = (l2_ - l1_ if q == 0 else u2_ - u1_) / (.5 * dx)
                        for r in range(3): t_ = sg * wx * (1. if r == 0 else (xx - xm) / h if r == 1 else (yy - ym) / h); BT[r0, r, 0] -= t_ * sl; BT[r0, r, 1] += t_
    e2 = np.full(nc_, -1); e2[cells[:ne]] = np.arange(ne)
    return A, nodes, Bm[:nr], BT[:nr], rcell[:nr], rlab[:nr], rar[:nr], e2, AT, f, TT, fT


def full_element(h, rdt, mu):
    """the unweighted element of a whole cell"""
    x, w = gl(4); N, D = np.empty(3), np.empty(3); T = []
    for a in x: q2(a, h, N, D); T.append((N.copy(), D.copy()))
    E = np.zeros((18, 18))
    for i in range(4):
        for j in range(4):
            v = np.outer(T[j][0], T[i][0]).ravel(); g = np.outer(T[j][0], T[i][1]).ravel(); k = np.outer(T[j][1], T[i][0]).ravel(); q = w[i] * w[j] * h * h
            E += q * (np.kron(rdt * np.outer(v, v) + mu * (np.outer(g, g) + np.outer(k, k)), np.eye(2)))
    return E


@jit
def augment(A, Bm, rcell, e2, sr, r):
    """A + r B'B with the scaled rows, element by element (a solver device: the answer is the same)"""
    A = A.copy()
    for z in range(len(Bm)):
        E = A[e2[rcell[z]]]
        for q in range(3):
            s = r * sr[3 * z + q] ** 2
            if s == 0: continue
            for a in range(18):
                for b in range(18): E[a, b] += s * Bm[z, q, a] * Bm[z, q, b]
    return A


@jit
def saddle(A, nodes, Bm, rcell, e2, act, sc, ract, sr, n):
    """upper triangle (0-based, sorted, summed) of [[A, B'], [B, 0]] in the scaled active unknowns; rows after the velocities"""
    ne = len(A); nr = len(Bm); cnt = np.zeros(n + 1, np.int64); G = np.empty(18, np.int64)
    for pas in range(2):
        if pas: 
            ptr = np.zeros(n + 1, np.int64); ptr[1:] = np.cumsum(cnt[:n]); fil = ptr.copy(); ci = np.empty(ptr[n], np.int64); cv = np.empty(ptr[n])
        for ie in range(ne):
            for a in range(9): G[2 * a] = 2 * nodes[ie, a]; G[2 * a + 1] = 2 * nodes[ie, a] + 1
            for p in range(18):
                I = act[G[p]]
                if I < 0: continue
                for q in range(18):
                    J = act[G[q]]
                    if J < I: continue
                    if pas: ci[fil[I]] = J; cv[fil[I]] = A[ie, p, q] * sc[G[p]] * sc[G[q]]; fil[I] += 1
                    else: cnt[I] += 1
        for z in range(nr):
            ie = e2[rcell[z]]
            for r in range(3):
                J = ract[3 * z + r]
                if J < 0: continue
                for p in range(18):
                    I = act[2 * nodes[ie, p // 2] + p % 2]
                    if I < 0: continue
                    if pas: ci[fil[I]] = J; cv[fil[I]] = Bm[z, r, p] * sc[2 * nodes[ie, p // 2] + p % 2] * sr[3 * z + r]; fil[I] += 1
                    else: cnt[I] += 1
        if not pas:
            for r in range(len(ract)):
                if ract[r] >= 0: cnt[ract[r]] += 1
        else:
            for r in range(len(ract)):
                if ract[r] >= 0: I = ract[r]; ci[fil[I]] = I; cv[fil[I]] = 0.; fil[I] += 1
    ip = np.zeros(n + 1, np.int32); ja = np.empty(len(ci), np.int32); va = np.empty(len(ci)); pos = np.full(n, -1); o = 0; acc = np.zeros(n)
    for I in range(n):
        o0 = o
        for t in range(ptr[I], ptr[I + 1]):
            J = ci[t]
            if pos[J] < o0: pos[J] = o; ja[o] = J; o += 1; acc[J] = cv[t]
            else: acc[J] += cv[t]
        ja[o0:o] = np.sort(ja[o0:o])
        for t in range(o0, o): va[t] = acc[ja[t]]
        ip[I + 1] = o
    return ip, ja[:o].copy(), va[:o].copy()
