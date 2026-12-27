"""2-D slow flow, velocity = curl of a stream function: lift + free number a closed curve + lattice splines times shapes of the gap.
Lattice turned and shifted against polygons, exact cuts, least energy; no rows.
Potential 1 / d-like of every face f: Phi_f, Phi = sum; W = 1 / Phi. Inverse gap K without names of bodies:
  F  K = sum over pairs of faces c Phi_f Phi_e / Phi, c = max(0, - n.n')^2 x (share of the pair that looks at each other)
  M  K = (|sum Phi_f n n|^2 - (sum Phi_f n)^2) / (4 Phi)      single sums only
  L  K = (1 - |grad W|^2) / (4 W)
  S  c = 1 between separate closed curves; on one curve (they look at each other) x a^2 / (a^2 + ell^2), a = way along the curve, ell = cell
  N  as S without the pairs on one curve (control); in scene 'valve' (one body, two curves in this section) also none between the two
  P  as S, but the two curves of 'valve' count as joined out of the plane by a way of 2
  Q  as S, film shapes times a window o / (1 + o), o = (K h)^4
  R  shapes with names: s^2 (1 - s)^2 {1, 2 s - 1, T} {1, G nx, G ny} for every closed curve
"""
import json, math, os, sys, time, traceback
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scene
from jet import T, var

NAMES = ['b', 'bWx', 'bWy', 'bT', 'g', 'gWx', 'gWy', 'gDx', 'gDy', 'w', 'bTWx', 'bTWy', 'gTWx', 'gTWy', 'k', 'kWx', 'kWy', 'gT', 'wWx', 'wWy', 'bxx', 'bxy', 'byy', 'gxx', 'gxy', 'gyy']


def gl(n):
    x, w = np.polynomial.legendre.leggauss(n); return (x + 1) / 2, w / 2


def faces(polys, signs):
    F = []
    for q, (P, s) in enumerate(zip(polys, signs)):
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = np.hypot(*(b - a)); t = (b - a) / L; F.append((a, b, t, np.array([t[1], -t[0]]) * s, L, q))
    return F


def face_potential(f, X, Y):
    """1/2 int n.r / r^3 over one face, Taylor series"""
    (xa, ya), _, (tx, ty), (nx, ny), L, _ = f
    d = (X - xa) * nx + (Y - ya) * ny; t1 = (X * -1 + xa) * tx + (Y * -1 + ya) * ty; t2 = t1 + L
    i1 = (d * d + t1 * t1).pw(-.5); i2 = (d * d + t2 * t2).pw(-.5); m = t1.v * t2.v > 0; q = T(np.zeros_like(d.c), d.n)
    for on in (m, ~m):
        if not on.any(): continue
        c = lambda a: T(a.c[:, on], a.n)
        if on is m: v = c(d) * (c(t2) * c(t2) - c(t1) * c(t1)) * c(i1) * c(i2) * (c(t2) * c(i1).inv() + c(t1) * c(i2).inv()).inv()
        else: v = (c(t2) * c(i2) - c(t1) * c(i1)) * c(d).inv()
        q.c[:, on] = v.c
    return q * .5


def pairs(F, ver='F'):
    """c of every pair of faces: turn factor x share of the pair that looks at each other. F: max(0, - n.n')^2; G: (1 - n.n') / 2; H: 1; small letters: pairs that share a corner left out"""
    n = len(F); C = np.zeros((n, n))
    front = lambda f, e: _part((e[0] - f[0]) @ f[3], (e[1] - f[0]) @ f[3])
    for i in range(n):
        for j in range(i + 1, n):
            c = float(F[i][3] @ F[j][3]); q = dict(F=max(0., -c) ** 2, G=(1 - c) / 2, H=1.)[ver.upper()]
            if ver.islower() and min(np.hypot(*(F[i][a] - F[j][b])) for a in (0, 1) for b in (0, 1)) < 1e-12: continue
            if q > 1e-12: C[i, j] = q * front(F[i], F[j]) * front(F[j], F[i])
    return C


WIN = [1.]


def panels(polys, signs, size, C, join=False):
    """faces cut into panels; matrix of c between them: 1 between closed curves that are not joined; on one curve (share that looks at each other) x a^2 / (a^2 + ell^2), a = way along the curve"""
    F = []; arc = []; tot = []
    for f in faces(polys, signs):
        a, b, t, n, L, q = f; k = max(1, math.ceil(L / size)) if size else 1; base = 0. if not F or F[-1][5] != q else arc[-1] + F[-1][4] / 2
        for i in range(k): F.append((a + (b - a) * (i / k), a + (b - a) * ((i + 1) / k), t, n, L / k, q)); arc.append(base + (i + .5) * L / k)
    N = len(F); P0 = np.array([f[0] for f in F]); P1 = np.array([f[1] for f in F]); nn = np.array([f[3] for f in F]); q = np.array([f[5] for f in F]); arc = np.array(arc); per = np.array([sum(f[4] for f in F if f[5] == c) for c in range(len(polys))])[q]
    h0 = np.einsum('ijk,ik->ij', P0[None] - P0[:, None], nn); h1 = np.einsum('ijk,ik->ij', P1[None] - P0[:, None], nn); lo = np.minimum(h0, h1); hi = np.maximum(h0, h1)
    fr = np.where(hi < 1e-12, 0., np.where(lo > -1e-12, 1., hi / np.maximum(hi - lo, 1e-300))); d = abs(arc[:, None] - arc[None]); d = np.minimum(d, per - d); same = q[:, None] == q[None]; two = (q[:, None] > 0) & (q[None] > 0) & ~same & join; d = np.where(two, 2., d); same = same | two
    return F, np.triu(np.where(same, fr * fr.T * d * d / (d * d + C * C), 1.), 1)


def _part(p, q):
    """share of a segment with end heights p, q that lies above 0"""
    if p < 1e-13 and q < 1e-13: return 0.
    if p > -1e-13 and q > -1e-13: return 1.
    return max(p, q) / abs(p - q)


def rot(P, th, sh):
    c, s = math.cos(th), math.sin(th); return np.stack([c * P[:, 0] + s * P[:, 1] + sh[0], -s * P[:, 0] + c * P[:, 1] + sh[1]], 1)


def pieces(polys, h, cq, small, V=None):
    """trapezoids [xa, xb, lo(xa), lo(xb), hi(xa), hi(xb)] and cells; split towards the vertices until width <= cq x distance or <= small"""
    U = np.concatenate(polys); V = U if V is None else V; E = [(a, b) if a[0] < b[0] else (b, a) for P in polys for a, b in zip(P, np.roll(P, -1, 0)) if abs(a[0] - b[0]) > 1e-13]
    lo, hi = U.min(0), U.max(0); xs = set(U[:, 0]) | {i * h for i in range(math.floor(lo[0] / h), math.ceil(hi[0] / h) + 1)}; j0, j1 = math.floor(lo[1] / h), math.ceil(hi[1] / h)
    for a, b in E:
        if abs(a[1] - b[1]) > 1e-13:
            for j in range(j0, j1 + 1):
                t = (j * h - a[1]) / (b[1] - a[1])
                if 0 < t < 1: xs.add(a[0] + t * (b[0] - a[0]))
    xs = np.array(sorted(x for x in xs if lo[0] - 1e-14 <= x <= hi[0] + 1e-14)); xs = xs[np.r_[True, np.diff(xs) > 1e-12]]; out = []; cell = []
    for xa, xb in zip(xs[:-1], xs[1:]):
        xm = (xa + xb) / 2; act = []
        for a, b in E:
            if a[0] <= xa + 1e-12 and b[0] >= xb - 1e-12:
                f = lambda x: a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]); act.append((f(xm), f(xa), f(xb)))
        act.sort(); ci = math.floor(xm / h)
        for l, u in zip(act[::2], act[1::2]):
            for cj in range(math.floor(l[0] / h), math.floor(u[0] / h) + 1):
                a = l if cj * h < l[0] else (cj * h,) * 3; b = u if (cj + 1) * h > u[0] else ((cj + 1) * h,) * 3
                if b[0] - a[0] > 1e-13: out.append((xa, xb, a[1], a[2], b[1], b[2])); cell.append((ci, cj))
    A = np.array(out); K = np.arange(len(A)); res = []; lab = []; sm = []
    while len(A):
        xa, xb, la, lb, ha, hb = A.T; wx = xb - xa; hy = np.maximum(ha - la, hb - lb); xm = (xa + xb) / 2; lm = (la + lb) / 2; hm = (ha + hb) / 2; r = np.full(len(A), 1e9)
        for vx, vy in V:
            dx = np.maximum(np.maximum(xa - vx, vx - xb), 0); dy = np.maximum(np.maximum(np.minimum(la, lb) - vy, vy - np.maximum(ha, hb)), 0); r = np.minimum(r, np.hypot(dx, dy))
        w = np.maximum(wx, hy); q = (w > np.maximum(cq * r, small)) | (w > MAXW * h); res.append(A[~q]); lab.append(K[~q]); X = q & (wx >= hy); Yy = q & (wx < hy); n1, k1 = [], []
        for S, a in ((np.stack([xa, xm, la, lm, ha, hm], 1), X), (np.stack([xm, xb, lm, lb, hm, hb], 1), X), (np.stack([xa, xb, la, lb, (la + ha) / 2, (lb + hb) / 2], 1), Yy), (np.stack([xa, xb, (la + ha) / 2, (lb + hb) / 2, ha, hb], 1), Yy)): n1.append(S[a]); k1.append(K[a])
        A = np.concatenate(n1); K = np.concatenate(k1)
    return np.concatenate(res), np.array(cell)[np.concatenate(lab)]


MAXW = float(os.environ.get('MAXW', .5))


def points(A, nq, beta=0., g=1.):
    """tensor Gauss points of every piece: nq a side, fewer in pieces narrower than the gap g: nq + beta log2(width / g), at least 2"""
    xa, xb, la, lb, ha, hb = A.T; w = np.maximum(xb - xa, np.maximum(ha - la, hb - lb)); n = np.clip(np.round(nq + beta * np.log2(w / g)), 2, nq).astype(int); o = [[], [], [], []]
    for k in np.unique(n):
        m = np.flatnonzero(n == k); gx, gw = gl(k)
        for i in range(k):
            x = xa[m] + gx[i] * (xb - xa)[m]; l = la[m] + gx[i] * (lb - la)[m]; u = ha[m] + gx[i] * (hb - ha)[m]
            for j in range(k): o[0].append(x); o[1].append(l + gx[j] * (u - l)); o[2].append(gw[i] * gw[j] * (xb - xa)[m] * (u - l)); o[3].append(m)
    return [np.concatenate(q) for q in o]


BETA = float(os.environ.get('BETA', 0))


def curl(p):
    u = p.dy(); v = p.dx() * -1; r2 = 2 ** .5; return np.stack([r2 * u.dx().v, r2 * v.dy().v, u.dy().v + v.dx().v], -1)


def shapes(kind, S, mv, F, C, X, Y):
    """energy vectors of the lifts and curve numbers; value, slopes and second slopes of the shapes"""
    fp = [face_potential(f, X, Y) for f in F]; nb = len(S) + 1; Pb = [None] * nb
    for f, p in zip(F, fp): Pb[f[5]] = p if Pb[f[5]] is None else Pb[f[5]] + p
    Ph = Pb[0]
    for p in Pb[1:]: Ph = Ph + p
    W = Ph.inv(); s = [p * W for p in Pb]; H = [a * a * (3 - 2 * a) for a in s]; Hi = H[0]
    for a in H[1:]: Hi = Hi + a
    Hi = Hi.inv(); lift = []; num = []
    for b in range(nb - 1):
        B = (H[b + 1] * Hi).cut(2); num.append(curl(B))
        if b in mv:
            c = S[b].mean(0); xr, yr = X.cut(2) - c[0], Y.cut(2) - c[1]; lift += [curl(B * p) for p in (yr, xr * -1, (xr * xr + yr * yr) * -.5)]
    if kind == 'R':
        q = None
        for a in s: b_ = a * (1 - a); q = b_ if q is None else q + b_
        G = (q * Ph * .5).inv(); gx, gy = G.dx(), G.dy(); q = (gx * gx + gy * gy).cut(2); Tt = q * (q + 1).inv(); G = G.cut(2); one = G * 0 + 1; L = []
        for b in range(1, nb):
            f = Pb[b]; fx, fy = f.dx(), f.dy(); z = (fx * fx + fy * fy).pw(-.5); sc = s[b].cut(2); bub = sc * sc * (1 - sc) * (1 - sc)
            for t in (bub, bub * (2 * sc - 1), bub * Tt): L += [t, t * G * (fx * z * -1).cut(2), t * G * (fy * z * -1).cut(2)]
        return lift, num, L
    if kind in 'SNPQ':                                         # half of the double sum: sum_e Phi_e (C Phi)_e
        B = np.stack([p.c for p in fp]); D = np.tensordot(C, B, (1, 0))
        for i in range(len(fp)):
            if C[i].any(): t = fp[i] * T(D[i], fp[i].n); M = t if i == 0 else M + t
    elif kind in 'FfGgHh':
        M = None
        for i, j in zip(*np.nonzero(C)): t = fp[i] * fp[j] * C[i, j]; M = t if M is None else M + t
    elif kind == 'M':
        m = {}
        for f, p in zip(F, fp):
            a, b = f[3]
            for k, v in (('x', a), ('y', b), ('xx', a * a), ('yy', b * b), ('xy', 2 ** .5 * a * b)): m[k] = p * v if k not in m else m[k] + p * v
        M = (m['xx'] * m['xx'] + m['yy'] * m['yy'] + m['xy'] * m['xy'] - m['x'] * m['x'] - m['y'] * m['y']) * .25
    else:
        px, py = Ph.dx(), Ph.dy(); w2 = Ph.cut(px.n); w2 = w2 * w2; M = (w2 * w2 - px * px - py * py) * (w2 * .25 * 1).inv() * .0625
    K = M * W.cut(M.n); kx, ky = K.dx().cut(2), K.dy().cut(2); Wx, Wy = W.dx().cut(2), W.dy().cut(2); K = K.cut(2); W = W.cut(2); wk = W * K; b = wk * wk; g = W * wk; k2 = K * K; D = (k2 * k2 + kx * kx + ky * ky).inv(); Tt = (kx * kx + ky * ky) * D; e = b * K * k2 * D * -1 * K.inv() if False else W * W * K * k2 * D * -1; w = W * W; k = b * K
    if kind == 'Q': o = k2 * WIN[0] ** 2; o = o * o; o = o * (o + 1).inv(); b = b * o; g = g * o; k = k * o; e = e * o
    return lift, num, [b, b * Wx, b * Wy, b * Tt, g, g * Wx, g * Wy, e * kx, e * ky, w, b * Tt * Wx, b * Tt * Wy, g * Tt * Wx, g * Tt * Wy, k, k * Wx, k * Wy, g * Tt, w * Wx, w * Wy] + [q * v for q in (b, g) for v in (Wx * Wx, Wx * Wy, Wy * Wy)]


def assemble(kind, g, h, th, sh, ver, nq=10, cq=1.0, small=1e-3):
    Cc, S, mv = scene.scene(kind, g); polys = [Cc] + S; F = faces(polys, [-1] + [1] * len(S)); C = pairs(F, ver) if ver in 'FfGgHh' else None; ell = float(os.environ.get('ELL', 2)) * h; F, C = panels(polys, [-1] + [1] * len(S), float(os.environ.get('PAN', .25)) * ell, ell, kind in ('valve', 'dam') and ver == 'P') if ver in 'SPQ' else (F, C); bod = [0, 1, 1] if kind in ('valve', 'dam') else list(range(9)); C = np.triu(np.array([[float(bod[a[5]] != bod[b[5]]) for b in F] for a in F]), 1) if ver == 'N' else C; shift = np.array(sh) * h; gap = {'far': .3, 'dam': g / 20, 'valve': g / 2}.get(kind, g)
    A, cell = pieces([rot(P, th, shift) for P in polys], h, cq, small * min(gap, h)); xl, yl, W, own = points(A, nq, BETA, min(gap, h)); c, s = math.cos(th), math.sin(th)
    CI, CJ = cell[own].T; i0, j0 = CI.min(), CJ.min(); nj = CJ.max() - j0 + 3; ni = CI.max() - i0 + 3; ns = ni * nj; key = (CI - i0) * nj + CJ - j0; od = np.argsort(key, kind='stable'); bd = np.r_[0, np.flatnonzero(np.diff(key[od])) + 1, len(od)]
    WIN[0] = h; nm = 3 * len(mv); nL = nm + len(S); aL = np.zeros((nL, nL)); I = []; J = []; V = []; bl = None
    for u, v in zip(bd[:-1], bd[1:]):
        o = od[u:v]; x, y, wt = xl[o], yl[o], np.sqrt(W[o]); X, Y = var(c * (x - shift[0]) - s * (y - shift[1]), s * (x - shift[0]) + c * (y - shift[1]), 4 if ver == 'L' else 3)
        lift, num, L = shapes(ver, S, mv, F, C, X, Y); l = (np.stack(lift + num, 1) * wt[:, None, None]).transpose(0, 2, 1).reshape(-1, nL); m = len(L)
        if bl is None: bl = np.zeros((m * ns, nL))
        ci, cj = CI[o[0]], CJ[o[0]]; f = lambda t: (np.stack([.5 * (1 - t) ** 2, .5 + t - t * t, .5 * t * t]), np.stack([t - 1, 1 - 2 * t, t]) / h, np.stack([0 * t + 1, 0 * t - 2, 0 * t + 1]) / h ** 2)
        (f0, f1, f2), (g0, g1, g2) = f(x / h - ci), f(y / h - cj); tn = lambda a, b: (a[:, None] * b[None]).reshape(9, -1)
        P0, Pl, Pm, Pll, Plm, Pmm = tn(f0, g0), tn(f1, g0), tn(f0, g1), tn(f2, g0), tn(f1, g1), tn(f0, g2); P1 = c * Pl - s * Pm; P2 = s * Pl + c * Pm; P11 = c * c * Pll - 2 * c * s * Plm + s * s * Pmm; P22 = s * s * Pll + 2 * c * s * Plm + c * c * Pmm; P12 = c * s * (Pll - Pmm) + (c * c - s * s) * Plm; E = []
        for q in L:
            a0, ax, ay, axx, axy, ayy = q.c; axx = 2 * axx; ayy = 2 * ayy; xx = axx * P0 + 2 * ax * P1 + a0 * P11; yy = ayy * P0 + 2 * ay * P2 + a0 * P22; xy = axy * P0 + ax * P2 + ay * P1 + a0 * P12; E.append(np.stack([2 ** .5 * xy, -2 ** .5 * xy, yy - xx], -1) * wt[None, :, None])
        e = np.concatenate(E).reshape(9 * m, -1).T; nd = (((ci - i0 + np.arange(3))[:, None] * nj + cj - j0 + np.arange(3)[None]).ravel()[None] + np.arange(m)[:, None] * ns).ravel()
        aL += l.T @ l; bl[nd] += e.T @ l; I.append(np.repeat(nd, len(nd))); J.append(np.tile(nd, len(nd))); V.append((e.T @ e).ravel())
    n = m * ns; return dict(A=sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)), bl=bl, aL=aL, nm=nm, ns=ns, nj=nj, m=m, geo=(ver, S, mv, F, C, h, c, s, shift), i0=int(i0), j0=int(j0), pts=len(W), cells=len(bd) - 1, area=float(W.sum()), npc=len(A))


def solve(Z, use, shift=1e-12, one=False):
    """use: indices of the shapes; numbers of the closed curves always"""
    ns, nm = Z['ns'], Z['nm']; A = Z['A']; d = A.diagonal(); ok = np.zeros(len(d), bool)
    for k in use: ok[k * ns:(k + 1) * ns] = True
    i = np.flatnonzero(ok & (d > 1e-300)); q = 1 / np.sqrt(d[i]); aL = Z['aL']; BL = Z['bl']
    if one: J = np.vstack([np.eye(nm + 1), np.eye(nm + 1)[-1:]]); aL = J.T @ aL @ J; BL = BL @ J       # two curves share one number (scene 'valve')
    nf = aL.shape[0] - nm; qf = 1 / np.sqrt(np.diag(aL)[nm:]); Sc = sp.diags(q); b = BL[i] * q[:, None]; col = sp.csr_matrix(b[:, nm:] * qf)
    K = sp.bmat([[Sc @ A[i][:, i] @ Sc, col], [col.T, sp.csr_matrix(aL[nm:, nm:] * qf * qf[:, None])]]).tocsr(); rhs = -np.vstack([b[:, :nm], qf[:, None] * aL[nm:, :nm]]); n = len(i) + nf
    Ks = (K + shift * sp.eye(n)).tocsc(); lu = spl.splu(Ks); x = lu.solve(rhs)
    for _ in range(4): x += lu.solve(rhs - Ks @ x)
    Z['x'] = (i, q[:, None] * x[:len(i)], qf[:, None] * x[len(i):]); return aL[:nm, :nm] - rhs.T @ x - x.T @ rhs + x.T @ (K @ x), n


def velocity(Z, x, y):
    """velocity of the last solve at points of the scene's own frame: 2 x points x motions"""
    ver, S, mv, F, C, h, c, s, shift = Z['geo']; global curl; keep = curl; curl = lambda p: np.stack([p.dy().v, -p.dx().v], -1)
    try: lift, num, L = shapes(ver, S, mv, F, C, *var(x, y, 4 if ver == 'L' else 3))
    finally: curl = keep
    i, a, b = Z['x']; co = np.zeros((Z['m'] * Z['ns'], a.shape[1])); co[i] = a; o = np.stack(lift, -1) + np.stack(num, -1) @ b; o = o.transpose(1, 0, 2)
    xl, yl = c * x + s * y + shift[0], -s * x + c * y + shift[1]; ci, cj = np.floor(xl / h).astype(int), np.floor(yl / h).astype(int); f = lambda t: (np.stack([.5 * (1 - t) ** 2, .5 + t - t * t, .5 * t * t]), np.stack([t - 1, 1 - 2 * t, t]) / h); (f0, f1), (g0, g1) = f(xl / h - ci), f(yl / h - cj)
    for k, q in enumerate(L):
        for p in range(3):
            for r in range(3):
                w = co[k * Z['ns'] + (ci - Z['i0'] + p) * Z['nj'] + cj - Z['j0'] + r]; N = f0[p] * g0[r]; Nl = f1[p] * g0[r]; Nm = f0[p] * g1[r]; Nx = c * Nl - s * Nm; Ny = s * Nl + c * Nm
                o[0] += (q.c[0] * Ny + q.c[2] * N)[:, None] * w; o[1] -= (q.c[0] * Nx + q.c[1] * N)[:, None] * w
    return o


LISTS = dict(V9=(0, 1, 2, 4, 5, 6, 9, 18, 19), V10=(0, 1, 2, 3, 4, 5, 6, 9, 18, 19), V12=(0, 1, 2, 4, 5, 6, 9, 14, 15, 16, 18, 19), V13=(0, 1, 2, 3, 4, 5, 6, 9, 14, 15, 16, 18, 19), V11=(0, 1, 2, 4, 5, 6, 7, 8, 9, 18, 19), V14=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19), a20=range(20), V13b=(0, 1, 2, 3, 4, 5, 6, 9, 18, 19, 20, 21, 22), V13g=(0, 1, 2, 3, 4, 5, 6, 9, 18, 19, 23, 24, 25), V16=(0, 1, 2, 3, 4, 5, 6, 9, 18, 19) + tuple(range(20, 26)), V19=(0, 1, 2, 3, 4, 5, 6, 9, 14, 15, 16, 18, 19) + tuple(range(20, 26)), all=range(18), U8=(0, 1, 2, 3, 4, 5, 6, 9), U10=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9), U14=range(14), noT=(0, 1, 2, 4, 5, 6, 9), RIM=range(9))


def lists(names, m):
    o = {}
    for a in names:
        if a in LISTS: o[a] = list(LISTS[a])
        elif a[0] == '-': o[a] = [k for k in LISTS['V13'] if NAMES[k] not in a[1:].split('-')]
        else: o[a] = [NAMES.index(q) for q in a.split('+')]
    return o


if __name__ == '__main__':
    out = open(sys.argv[2], 'a'); nq, cq, small = int(os.environ.get('NQ', 10)), float(os.environ.get('CQ', 1)), float(os.environ.get('SMALL', 1e-3))
    for c in sys.argv[1].split(','):
        kind, g, h, th, sx, sy = c.split(':')
        for vl in sys.argv[3].split(','):                   # F/all/U8,R/RIM
            ver, *L = vl.split('/'); t = time.time(); o = dict(kind=kind, g=float(g), h=float(h), th=float(th), ver=ver, nq=nq, cq=cq, small=small, R={}, n={})
            try:
                Z = assemble(kind, float(g), float(h), math.radians(float(th)), (float(sx), float(sy)), ver, nq, cq, small); o.update({k: Z[k] for k in ('pts', 'cells', 'area', 'npc')})
                for a, u in ({'RIM': range(Z['m'])} if ver == 'R' else lists(L, Z['m'])).items(): R, n = solve(Z, u); o['R'][a] = R.tolist(); o['n'][a] = n
                if kind in ('valve', 'dam') and ver in 'NSP': o['R'][a + 'one'] = solve(Z, u, one=True)[0].tolist(); o['n'][a + 'one'] = n - 1
            except Exception: o['err'] = traceback.format_exc()[-500:]
            o['t'] = time.time() - t; out.write(json.dumps(o) + '\n'); out.flush(); print(c, ver, o.get('pts'), o.get('cells'), round(o['t'], 1), o.get('err', ''), {a: (np.diag(np.array(r)).round(3).tolist(), o['n'][a]) for a, r in o['R'].items()}, flush=True)
