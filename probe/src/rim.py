"""2-D steady Stokes in a lattice not fitted to polygons: weight x Q2 with several row sets and extra functions.
Weight 1 / (1 + h S), S = sum of the solids' closed potentials S_b, shares s_b = S_b / S, 1 / G = S sum s_b (1 - s_b) / 2.
Velocity sets: P share lift; D share lift + free (film - share) lifts + one flux number a body;
  E:k  D + free stream functions psi0 s^2 (1-s)^2 (2s-1)^a T^b, a + b < k (psi0 = 1 and the three rigid ones), T = |grad G|^2 / (1 + |grad G|^2).
Rows a connected bit of a cell: b 1, x, y;  k 1, xt, yt (the bit's own film equation);
  s 1, x, y on every part of the bit that faces another feature (face or edge) of a solid;  a the same with 1 only, beside 1, x, y.
Suffix 0*C: term C int kap (div u)^2, kap = 1 / ((G / h)^2 + |grad G|^2)^2.
"""
import json, math, sys, time, traceback
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.sparse.csgraph as csg
from scipy.spatial import Delaunay
import scene
from jet import T, var, where

NQ = 6
GX, GW = np.polynomial.legendre.leggauss(NQ); GX = (GX + 1) / 2; GW = GW / 2


def potential(P, X, Y, sign=1.0):
    """1/2 int n.r / r^3 over a closed polygon, Taylor series"""
    o = None
    for (xa, ya), (xb, yb) in zip(P, np.roll(P, -1, 0)):
        L = math.hypot(xb - xa, yb - ya); tx, ty = (xb - xa) / L, (yb - ya) / L; nx, ny = ty * sign, -tx * sign
        d = (X - xa) * nx + (Y - ya) * ny; t1 = (X * -1 + xa) * tx + (Y * -1 + ya) * ty; t2 = t1 + L
        r1 = (d * d + t1 * t1).pw(.5); r2 = (d * d + t2 * t2).pw(.5); i1 = r1.inv(); i2 = r2.inv()
        m = t1.v * t2.v > 0; q = T(np.zeros_like(d.c), d.n)
        for on in (m, ~m):
            if not on.any(): continue
            c = lambda a: T(a.c[:, on], a.n)
            if on is m or (on == m).all():
                v = c(d) * (c(t2) * c(t2) - c(t1) * c(t1)) * c(i1) * c(i2) * (c(t2) * c(r1) + c(t1) * c(r2)).inv()
            else:
                v = (c(t2) * c(i2) - c(t1) * c(i1)) * c(d).inv()
            q.c[:, on] = v.c
        o = q * .5 if o is None else o + q * .5
    return o


def rot(P, th, sh):
    c, s = math.cos(th), math.sin(th); return np.stack([c * P[:, 0] + s * P[:, 1] + sh[0], -s * P[:, 0] + c * P[:, 1] + sh[1]], 1)


def pieces(polys, h, cq=1.0, small=1e-3):
    """trapezoids [xa, xb, lo(xa), lo(xb), hi(xa), hi(xb)], cell, bit label; split towards the vertices"""
    V = np.concatenate(polys); E = [(a, b) if a[0] < b[0] else (b, a) for P in polys for a, b in zip(P, np.roll(P, -1, 0)) if abs(a[0] - b[0]) > 1e-13]
    lo, hi = V.min(0), V.max(0); xs = set(V[:, 0]); i0, i1 = math.floor(lo[0] / h), math.ceil(hi[0] / h); j0, j1 = math.floor(lo[1] / h), math.ceil(hi[1] / h)
    xs |= {i * h for i in range(i0, i1 + 1)}
    for a, b in E:
        if abs(a[1] - b[1]) > 1e-13:
            for j in range(j0, j1 + 1):
                t = (j * h - a[1]) / (b[1] - a[1])
                if 0 < t < 1: xs.add(a[0] + t * (b[0] - a[0]))
    xs = np.array(sorted(x for x in xs if lo[0] - 1e-14 <= x <= hi[0] + 1e-14)); xs = xs[np.r_[True, np.diff(xs) > 1e-12]]
    out = []; cell = []; prev = {}; par = []
    def find(i):
        while par[i] != i: i = par[i]
        return i
    for xa, xb in zip(xs[:-1], xs[1:]):
        xm = (xa + xb) / 2; act = []
        for a, b in E:
            if a[0] <= xa + 1e-12 and b[0] >= xb - 1e-12:
                f = lambda x: a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]); act.append((f(xm), f(xa), f(xb)))
        act.sort(); ci = math.floor(xm / h); cur = {}
        for l, u in zip(act[::2], act[1::2]):
            for cj in range(math.floor(l[0] / h), math.floor(u[0] / h) + 1):
                a = l if cj * h < l[0] else (cj * h,) * 3; b = u if (cj + 1) * h > u[0] else ((cj + 1) * h,) * 3
                if b[0] - a[0] < 1e-13: continue
                k = len(out); out.append((xa, xb, a[1], a[2], b[1], b[2])); cell.append((ci, cj)); par.append(k); cur.setdefault((ci, cj), []).append((a[1], b[1], a[2], b[2], k))
        for c, L in cur.items():
            for p in prev.get(c, []):
                for q in L:
                    if min(p[3], q[1]) - max(p[2], q[0]) > 1e-12: par[find(q[4])] = find(p[4])
        prev = cur
    bit = [find(k) for k in range(len(out))]; ds = np.min([[np.hypot(*(a - b)) if i != j else 9 for i, a in enumerate(V)] for j, b in enumerate(V)])
    res = []; lab = []; todo = [(q, k) for k, q in enumerate(out)]
    while todo:
        A = np.array([q for q, _ in todo]); K = np.array([k for _, k in todo]); xa, xb, la, lb, ha, hb = A.T; wx = xb - xa; hy = np.maximum(ha - la, hb - lb)
        xm = (xa + xb) / 2; lm = (la + lb) / 2; hm = (ha + hb) / 2; r = np.full(len(A), 1e9)
        for vx, vy in V:
            dx = np.maximum(np.maximum(xa - vx, vx - xb), 0); dy = np.maximum(np.maximum(np.minimum(la, lb) - vy, vy - np.maximum(ha, hb)), 0); r = np.minimum(r, np.hypot(dx, dy))
        w = np.maximum(wx, hy); sp_ = w > np.maximum(cq * r, small); sp_ |= w > .5 * h
        res.append(A[~sp_]); lab.append(K[~sp_]); X = sp_ & (wx >= hy); Yy = sp_ & (wx < hy); todo = []
        for S, a in ((np.stack([xa, xm, la, lm, ha, hm], 1), X), (np.stack([xm, xb, lm, lb, hm, hb], 1), X), (np.stack([xa, xb, la, lb, (la + ha) / 2, (lb + hb) / 2], 1), Yy), (np.stack([xa, xb, (la + ha) / 2, (lb + hb) / 2, ha, hb], 1), Yy)):
            todo += list(zip(S[a], K[a]))
    A = np.concatenate(res); K = np.concatenate(lab); return A, np.array(cell)[K], np.array(bit)[K]


def points(A):
    xa, xb, la, lb, ha, hb = A.T; m = len(A); X = []; Y = []; W = []
    for i in range(NQ):
        x = xa + GX[i] * (xb - xa); l = la + GX[i] * (lb - la); u = ha + GX[i] * (hb - ha)
        for j in range(NQ): X.append(x); Y.append(l + GX[j] * (u - l)); W.append(GW[i] * GW[j] * (xb - xa) * (u - l))
    return np.stack(X, 1).ravel(), np.stack(Y, 1).ravel(), np.stack(W, 1).ravel(), np.repeat(np.arange(m), NQ * NQ)


def inside(polys, x, y):
    q = np.zeros(len(x), bool)
    for P in polys:
        for (xa, ya), (xb, yb) in zip(P, np.roll(P, -1, 0)):
            c = (ya > y) != (yb > y)
            with np.errstate(all='ignore'): q ^= c & (x < xa + (y - ya) * (xb - xa) / (yb - ya))
    return q


def feature(solids, x, y):
    """label of the nearest feature (face k: 2k, edge k: 2k + 1) of the nearest solid"""
    best = np.full(len(x), 1e9); lab = np.zeros(len(x), int); o = 0
    for P in solids:
        for k, (a, b) in enumerate(zip(P, np.roll(P, -1, 0))):
            e = b - a; t = ((x - a[0]) * e[0] + (y - a[1]) * e[1]) / (e @ e); tc = np.clip(t, 0, 1); d = np.hypot(x - a[0] - tc * e[0], y - a[1] - tc * e[1])
            m = d < best - 1e-13; best[m] = d[m]; lab[m] = (o + np.where(t < 0, 2 * k + 1, np.where(t > 1, 2 * ((k + 1) % len(P)) + 1, 2 * k)))[m]
        o += 2 * len(P)
    return lab


def local_xy(p, x, y, G, wt, polys, h):
    """xt, yt of one bit on its own points"""
    n = len(x); P = p / h; P = P - (wt @ P) / wt.sum()
    if n < 4: return P
    t = Delaunay(P).simplices; bad = np.zeros(len(t), bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        for s in (.25, .5, .75): bad |= ~inside(polys, s * x[t[:, a]] + (1 - s) * x[t[:, b]], s * y[t[:, a]] + (1 - s) * y[t[:, b]])
    t = t[~bad]; q = P[t]; e = np.stack([q[:, 2] - q[:, 1], q[:, 0] - q[:, 2], q[:, 1] - q[:, 0]], 1); ar = .5 * (e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]); ok = abs(ar) > 1e-20; t = t[ok]; e = e[ok]; ar = ar[ok]
    g = np.stack([-e[:, :, 1], e[:, :, 0]], -1) / (2 * ar)[:, None, None]; ar = abs(ar); g2 = (G / h) ** 2; kb = (wt @ g2) / wt.sum()
    Ke = (ar * g2[t].mean(1))[:, None, None] * np.einsum('tia,tja->tij', g, g); K = sp.csr_matrix((Ke.ravel(), (np.repeat(t, 3, 1).ravel(), np.tile(t, (1, 3)).ravel())), (n, n)); F = np.zeros((n, 2)); np.add.at(F, t.ravel(), (kb * ar[:, None, None] * g).reshape(-1, 2))
    nc, lab = csg.connected_components(K, directed=False); free = np.ones(n, bool); free[np.unique(lab, return_index=True)[1]] = False; i = np.flatnonzero(free); u = np.zeros((n, 2))
    Kf = K[i][:, i]; d = 1 / np.sqrt(Kf.diagonal()); S = sp.diags(d); Ks = (S @ Kf @ S + 1e-13 * sp.eye(len(i))).tocsc(); lu = spl.splu(Ks); b = d[:, None] * F[i]; z = lu.solve(b); z += lu.solve(b - Ks @ z); u[i] = d[:, None] * z
    for c in range(nc): m = lab == c; u[m] -= wt[m] @ u[m] / wt[m].sum()
    return u


def ortho(Q, wt, tol=1e-9):
    s = np.sqrt(wt); A = Q * s[:, None]; A = A / np.maximum(np.sqrt((A * A).sum(0)), 1e-300); U, d, _ = np.linalg.svd(A, full_matrices=False); return U[:, d > tol * d[0]] / s[:, None]


def q2(t):
    return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1)


def curl(p):
    a = 2; u = p.dy(); v = p.dx() * -1; return grads(u, v)


def grads(u, v):
    r2 = 2 ** .5; ux, uy, vx, vy = u.dx().v, u.dy().v, v.dx().v, v.dy().v; return np.stack([r2 * ux, r2 * vy, uy + vx], -1), ux + vy


def lifts(C, S, mv, xw, yw, h, ke):
    """energy vectors and divergence of the share lifts, film lifts, flux functions and extra functions; weight and gap data"""
    n = 4 if ke else 3; X, Y = var(xw, yw, n); F = [potential(C, X, Y, -1.0)] + [potential(P, X, Y) for P in S]; Ph = F[0]
    for f in F[1:]: Ph = Ph + f
    iP = Ph.inv(); s = [f * iP for f in F]; q = None
    for a in s: b = a * (1 - a); q = b if q is None else q + b
    G = (q * Ph * .5).inv(); gx, gy = G.dx(), G.dy(); sl = gx * gx + gy * gy; w = (Ph.cut(1) * h + 1).inv(); H = [a * a * (3 - 2 * a) for a in s]; Hi = H[0]
    for a in H[1:]: Hi = Hi + a
    Hi = Hi.inv(); share = []; film = []; flux = []; ext = []; zero = np.zeros(len(xw)); m = 2; Tt = (sl.cut(2) * (sl.cut(2) + 1).inv()) if ke else None
    for b in mv:
        c = S[b].mean(0); xr, yr = X - c[0], Y - c[1]; sb = s[b + 1]; B = H[b + 1] * Hi; f = F[b + 1]; fx, fy = f.dx(), f.dy(); z = (fx * fx + fy * fy).pw(-.5); nx, ny = fx * z * -1, fy * z * -1
        K = (sb * sb * (1 - sb) * (1 - sb) * G * 2).cut(m); one = X * 0 + 1; nil = X * 0; psi = [yr, xr * -1, (xr * xr + yr * yr) * -.5]
        for p, vx, vy in ((psi[0], one, nil), (psi[1], nil, one), (psi[2], yr * -1, xr)):
            share.append(grads(sb * vx, sb * vy)); film.append((curl((B * p).cut(m) - K * (vx.cut(m) * ny.cut(m) - vy.cut(m) * nx.cut(m)))[0], zero))
        flux.append((curl(B.cut(m))[0], zero)); sc = sb.cut(m); bub = sc * sc * (1 - sc) * (1 - sc)
        ex_ = []
        for a in range(ke):
            for d in range(ke - a):
                t = bub
                for _ in range(a): t = t * (2 * sc - 1)
                for _ in range(d): t = t * Tt
                for p in [one] + psi: ext.append((curl(t * p.cut(m))[0], zero, a + d))
    nx = len(xw); ORD[0] = np.array([q[2] for q in ext], int); st = lambda L, i: np.stack([a[i] for a in L], 1) if L else np.zeros((nx, 0, 3) if i == 0 else (nx, 0))
    return share, film, flux, ext, w, G.v, sl.v, st


ORD = [None]


def run(kind, g, h, th, sh, arms, cq=1.0, small=1e-3):
    C, S, mv = scene.scene(kind, g); shift = np.array(sh) * h; polys = [rot(P, th, shift) for P in [C] + S]; ke = max([int(a.split(':')[1].split('*')[0].split('e')[0]) if ':' in a else 0 for a in arms]); gap = g if kind != 'far' else .3
    A, cell, bit = pieces(polys, h, cq, small * min(gap, h)); xl, yl, W, own = points(A); c, s = math.cos(th), math.sin(th); xw = c * (xl - shift[0]) - s * (yl - shift[1]); yw = s * (xl - shift[0]) + c * (yl - shift[1])
    share, film, flux, ext, w, G, sl, st = lifts(C, S, mv, xw, yw, h, ke); nm = 3 * len(mv); LL = share + film + flux + ext; EL = st(LL, 0); DL = st(LL, 1); nL = EL.shape[1]
    CI = cell[own, 0]; CJ = cell[own, 1]; Nx, dx = q2(xl / h - CI); Ny, dy = q2(yl / h - CJ); N = (Nx[:, :, None] * Ny[:, None, :]).reshape(-1, 9); a = (dx[:, :, None] * Ny[:, None, :]).reshape(-1, 9) / h; b = (Nx[:, :, None] * dy[:, None, :]).reshape(-1, 9) / h
    px = w.c[1][:, None] * N + w.v[:, None] * (c * a - s * b); py = w.c[2][:, None] * N + w.v[:, None] * (s * a + c * b); z = 0 * px; r2 = 2 ** .5
    E = np.concatenate([np.stack([r2 * px, z, py], -1), np.stack([z, r2 * py, px], -1)], 1); D = np.concatenate([px, py], 1); eps = sorted({float(a.split('e')[1]) if 'e' in a else 1. for a in arms}); kaps = {q: ((G / h) ** 2 + q * sl) ** -2. for q in eps}
    kinds = sorted({x[1] for x in arms}); i0, j0 = CI.min(), CJ.min(); nj = CJ.max() - j0 + 1; ni = CI.max() - i0 + 1; nny = 2 * nj + 1; nn = (2 * ni + 1) * nny
    cid = (CI - i0) * nj + CJ - j0; od = np.argsort(cid, kind='stable'); bd = np.r_[0, np.flatnonzero(np.diff(cid[od])) + 1, len(od)]; I = []; J = []; VA = []; VK = {q: [] for q in kaps}; bl = np.zeros((2 * nn, nL)); bk = {q: bl.copy() for q in kaps}
    aL = np.einsum('pak,pbk->ab', EL * W[:, None, None], EL, optimize=True); aK = {q: (DL * (W * kap)[:, None]).T @ DL for q, kap in kaps.items()}; R = {k: [[], [], [], [], 0] for k in kinds}; fl = feature(S, xw, yw) if set(kinds) & set('sa') else None; bits = 0
    for u, v in zip(bd[:-1], bd[1:]):
        o = od[u:v]; q = cid[o[0]]; ci, cj = divmod(q, nj); no = ((2 * ci + np.arange(3))[:, None] * nny + 2 * cj + np.arange(3)[None, :]).ravel(); dof = np.r_[no, no + nn]; wt = W[o]
        e = (E[o] * np.sqrt(wt)[:, None, None]).transpose(0, 2, 1).reshape(-1, 18); l = (EL[o] * np.sqrt(wt)[:, None, None]).transpose(0, 2, 1).reshape(-1, nL); I.append(np.repeat(dof, 18)); J.append(np.tile(dof, 18)); VA.append((e.T @ e).ravel()); bl[dof] += e.T @ l
        
        for q_, kap in kaps.items(): k = wt * kap[o]; VK[q_].append(((D[o] * k[:, None]).T @ D[o]).ravel()); bk[q_][dof] += (D[o] * k[:, None]).T @ DL[o]
        for t in np.unique(bit[own[o]]):
            i = o[bit[own[o]] == t]; w_ = W[i]; bits += 1; p = np.stack([xl[i], yl[i]], 1); r = (p - (w_ @ p) / w_.sum()) / h; one = np.ones(len(i)); r = r / np.maximum(abs(r).max(0), 1e-300)
            for kd in kinds:
                if kd == 'b': Q = [one, r[:, 0], r[:, 1]]
                elif kd == 'k': z_ = local_xy(p, p[:, 0], p[:, 1], G[i], w_, polys, h); Q = [one, z_[:, 0], z_[:, 1]]
                else:
                    Q = [one, r[:, 0], r[:, 1]] if kd == 'a' else []
                    for f in np.unique(fl[i]): m = fl[i] == f; Q += [m * 1.] if kd == 'a' else [m * 1., m * (r[:, 0] - w_[m] @ r[m, 0] / w_[m].sum()), m * (r[:, 1] - w_[m] @ r[m, 1] / w_[m].sum())]
                Q = ortho(np.stack(Q, 1), w_); Z = R[kd]; m = Q.shape[1]; Z[0].append(np.repeat(Z[4] + np.arange(m), 18)); Z[1].append(np.tile(dof, m)); Z[2].append(((Q * w_[:, None]).T @ D[i]).ravel()); Z[3].append((Q * w_[:, None]).T @ DL[i]); Z[4] += m
    I = np.concatenate(I); J = np.concatenate(J); mk = lambda v: sp.csr_matrix((np.concatenate(v), (I, J)), (2 * nn, 2 * nn)); A0, A1 = mk(VA), {q: mk(VK[q]) for q in kaps}; res = {}
    for arm in arms:
        try: res[arm] = solve(arm, A0, A1, bl, bk, aL, aK, R[arm[1]], nm, len(flux), nn)
        except Exception as ex: res[arm] = dict(err=repr(ex)[:200])
    return dict(kind=kind, g=g, h=h, th=th, sh=list(sh), pts=len(W), bits=bits, area=float(W.sum()), res=res)


def solve(arm, A0, A1, bl, bk, aL, aK, R, nm, nf, nn):
    ep = float(arm.split('e')[1]) if 'e' in arm else 1.; arm = arm.split('e')[0]; A1, bk, aK = A1[ep], bk[ep], aK[ep]
    base = arm.split('*')[0].split(':')[0]; fac = float(arm.split('*')[1]) if '*' in arm else 0.; ke = int(arm.split(':')[1].split('*')[0].split('e')[0]) if ':' in arm else 0; nL = aL.shape[0]
    A = A0 + fac * A1; b = bl + fac * bk; a = aL + fac * aK; B = sp.csr_matrix((np.concatenate(R[2]), (np.concatenate(R[0]), np.concatenate(R[1]))), (R[4], 2 * nn)); r = np.concatenate(R[3])
    I = np.eye(nL); Tl = I[:, :nm]; sh, fm, fx, ex = I[:, :nm], I[:, nm:2 * nm], I[:, 2 * nm:2 * nm + nf], I[:, 2 * nm + nf:][:, ORD[0] < ke]; Tf = np.zeros((nL, 0)) if base[0] == 'P' else np.concatenate([fm - sh, fx], 1)
    if base[0] == 'L': Tl = fm; Tf = fx
    if base[0] == 'E': Tf = np.concatenate([fm - sh, fx, ex], 1)
    d = A.diagonal(); act = np.flatnonzero(d > 1e-300); sc = 1 / np.sqrt(d[act]); Sc = sp.diags(sc); As = (Sc @ A[act][:, act] @ Sc).tocsr(); ba = b[act] * sc[:, None]; Bs = (B[:, act] @ Sc).tocsr(); k = Tf.shape[1]
    if k:
        M = Tf.T @ a @ Tf; q = 1 / np.sqrt(np.diag(M)); e, V = np.linalg.eigh(M * q * q[:, None]); ok = e > 1e-10 * e[-1]; Tf = Tf @ (q[:, None] * V[:, ok] / np.sqrt(e[ok])); k = Tf.shape[1]; col = sp.csr_matrix(ba @ Tf); As = sp.bmat([[As, col], [col.T, sp.csr_matrix(Tf.T @ a @ Tf)]]).tocsr(); Bs = sp.hstack([Bs, sp.csr_matrix(r @ Tf)]).tocsr()
    bb = np.vstack([ba @ Tl, Tf.T @ a @ Tl]); n = As.shape[0]; t = 1 / np.sqrt(np.maximum(np.asarray(Bs.multiply(Bs).sum(1)).ravel(), 1e-300)); Bs = sp.diags(t) @ Bs; g = -(t[:, None] * (r @ Tl)); m = Bs.shape[0]
    K0 = sp.bmat([[As, Bs.T], [Bs, None]]).tocsr(); K = sp.bmat([[As + 1e-13 * sp.eye(n), Bs.T], [Bs, -1e-11 * sp.eye(m)]]).tocsc(); rhs = np.vstack([-bb, g]); lu = spl.splu(K); x = lu.solve(rhs)
    for _ in range(6): x += lu.solve(rhs - K0 @ x)
    Z = x[:n]; Rm = Tl.T @ a @ Tl + bb.T @ Z + Z.T @ bb + Z.T @ (As @ Z); return dict(R=Rm.tolist(), res=float(abs(K0 @ x - rhs).max()), n=n, m=m)


if __name__ == '__main__':
    out = open(sys.argv[2], 'a')
    for c in sys.argv[1].split(','):
        kind, g, h, th, sx, sy = c.split(':'); t = time.time()
        try: o = run(kind, float(g), float(h), math.radians(float(th)), (float(sx), float(sy)), sys.argv[3].split(','))
        except Exception: o = dict(kind=kind, g=float(g), h=float(h), th=float(th), err=traceback.format_exc()[-600:])
        o['t'] = time.time() - t; out.write(json.dumps(o) + '\n'); out.flush()
        print(c, o.get('pts'), o.get('err', ''), round(o['t'], 1), flush=True)
        for a, r in o.get('res', {}).items(): print('  ', a, np.diag(r['R']).round(3) if 'R' in r else r, r.get('res'), r.get('n'), r.get('m'), flush=True)
