"""Roughness of the discrete kinetic energy with the pose of a disc on a fixed square lattice (plane, closed box, one implicit step from rest).

Arms:
  A  velocity = lift + weight * lattice Q2, one exact volume row for each connected wet piece of a cell
  B  velocity = lift + curl(weight^2 * lattice quadratic splines), no rows
  C  arm A with the lattice and the box carried with the disc (control)
  L  as A with three rows for each piece (divergence against 1, x, y)
  M  arm L with the lattice and the box carried with the disc (control)
  N  as L with the weight squared on the component normal to the disc (zero divergence at the surface)
  T  functions as L; rows: divergence against every continuous bilinear lattice hat, on the wet part (no rows by piece)
  V  arm T with the lattice and the box carried with the disc (control)
  G  functions as L; every wet cell has its own four bilinear pressure functions; no exact rows: the pressures of two cells are tied across
     their common face by an energy GAM / (h) * integral over the wet part of the face of tau [p]^2, tau = 1 / (MU / (h wF)^2 + sig),
     wF = 1 / (1 + h / distance along the face to the solid)
  H  arm G with the lattice and the box carried (control)
Usage: python kx.py ARM NCELL SIGMA NX NY OUT [THETA]
Writes OUT (json): three scans of 35 poses (spacing 1/34 cell of the 8-cell lattice, then 10 and 100 times denser round the worst place).
"""
import sys, json, math
import numpy as np

GAM = 0.05; WPLAIN = False; RCUT = 1e-6; LBOX = 8.0; RAD = 1.5; C0 = np.array([3.63, 4.21]); MU = 1.0; SIG_L = 1.0


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n); return (x + 1) / 2, w / 2


def cell_points(x0, x1, y0, y1, c, nx, ny):
    """points, weights and piece number (0 or 1) of the wet part of one cell"""
    cx, cy = c; R = RAD; bp = [x0, x1]
    for v in (cx - R, cx + R):
        if x0 < v < x1: bp.append(v)
    for yk in (y0, y1):
        d2 = R * R - (yk - cy) ** 2
        if d2 > 0:
            for v in (cx - math.sqrt(d2), cx + math.sqrt(d2)):
                if x0 < v < x1: bp.append(v)
    bp = sorted(bp); t, wt = gauss01(nx); g = t * t * (3 - 2 * t); dg = 6 * t * (1 - t); ty, wy = gauss01(ny)
    ins = [(px - cx) ** 2 + (py - cy) ** 2 < R * R for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    two = (ins[0] and ins[2] and not ins[1] and not ins[3]) or (ins[1] and ins[3] and not ins[0] and not ins[2])
    X = []; W = []; P = []
    for a, b in zip(bp[:-1], bp[1:]):
        x = a + (b - a) * g; wx = (b - a) * dg * wt; s2 = R * R - (x - cx) ** 2; blk = s2 > 0; s = np.sqrt(np.where(blk, s2, 0.))
        top = np.where(blk, np.minimum(y1, cy - s), y1); bot = np.where(blk, np.maximum(y0, cy + s), y1)
        for k, (lo, ln) in enumerate(((np.full_like(x, y0), top - y0), (bot, y1 - bot))):
            m = ln > 0
            if not m.any(): continue
            yy = lo[m, None] + ln[m, None] * ty[None, :]; ww = (wx[m] * ln[m])[:, None] * wy[None, :]
            X.append(np.stack([np.repeat(x[m], ny), yy.ravel()], 1)); W.append(ww.ravel()); P.append(np.full(yy.size, k if two else 0))
    if not X: return np.zeros((0, 2)), np.zeros(0), np.zeros(0, int), 0
    return np.concatenate(X), np.concatenate(W), np.concatenate(P), (2 if two else 1)


def weight(X, c):
    d = X - c; w = ((d ** 2).sum(1) - RAD ** 2) / RAD ** 2; gw = 2 * d / RAD ** 2; return w, gw, 2 / RAD ** 2


def curl_parts(g, H):
    """velocity and its gradient G[.., i, j] = d u_i / d x_j from the gradient and second derivatives of a potential"""
    u = np.stack([g[..., 1], -g[..., 0]], -1)
    G = np.stack([np.stack([H[..., 0, 1], H[..., 1, 1]], -1), np.stack([-H[..., 0, 0], -H[..., 0, 1]], -1)], -2)
    return u, G


def lift(X, c, U):
    w, gw, hw = weight(X, c); d = X - c; s = U[0] * d[:, 1] - U[1] * d[:, 0]; gs = np.array([-U[1], U[0]])
    z = w / SIG_L; ch = np.exp(-z * z); c1 = -2 * z / SIG_L * ch; c2 = (-2 + 4 * z * z) / SIG_L ** 2 * ch
    g = ch[:, None] * gs + (s * c1)[:, None] * gw
    H = c1[:, None, None] * (gs[None, :, None] * gw[:, None, :] + gw[:, :, None] * gs[None, None, :]) + (s * c2)[:, None, None] * gw[:, :, None] * gw[:, None, :] + (s * c1 * hw)[:, None, None] * np.eye(2)
    return curl_parts(g, H)


def local_A(X, c, x0, y0, h, i, j, n, aniso=False):
    """lattice Q2 times the weight: 18 vector functions of the cell"""
    t = (X[:, 0] - x0) / h; r = (X[:, 1] - y0) / h
    L = lambda t: (np.stack([2 * (t - .5) * (t - 1), -4 * t * (t - 1), 2 * t * (t - .5)], 1), np.stack([4 * t - 3, -8 * t + 4, 4 * t - 1], 1) / h)
    a, da = L(t); b, db = L(r); w, gw, _ = weight(X, c)
    N = (a[:, :, None] * b[:, None, :]).reshape(len(X), 9); Nx = (da[:, :, None] * b[:, None, :]).reshape(len(X), 9); Ny = (a[:, :, None] * db[:, None, :]).reshape(len(X), 9)
    f = w[:, None] * N; gf = np.stack([gw[:, 0, None] * N + w[:, None] * Nx, gw[:, 1, None] * N + w[:, None] * Ny], -1)        # (m, 9, 2)
    Ub = np.zeros((len(X), 18, 2)); Gb = np.zeros((len(X), 18, 2, 2))
    for k in range(2): Ub[:, k::2, k] = f; Gb[:, k::2, k, :] = gf
    if aniso:
        d = X - c; r = np.sqrt((d ** 2).sum(1)); nn = d / r[:, None]; dn = (np.eye(2)[None] - nn[:, :, None] * nn[:, None, :]) / r[:, None, None]        # dn[p, i, j] = d n_i / d x_j
        g = ((w * w - w)[:, None]) * N; gg = np.stack([((2 * w - 1) * gw[:, 0])[:, None] * N + (w * w - w)[:, None] * Nx, ((2 * w - 1) * gw[:, 1])[:, None] * N + (w * w - w)[:, None] * Ny], -1)
        for k in range(2):
            T = nn[:, :, None] * nn[:, None, k, None]; T = T[:, :, 0]                                                                              # T[p, i] = n_i n_k
            dT = dn * nn[:, None, k, None] + nn[:, :, None] * dn[:, k, None, :]                                                                      # dT[p, i, j]
            Ub[:, k::2, :] += g[:, :, None] * T[:, None, :]; Gb[:, k::2, :, :] += gg[:, :, None, :] * T[:, None, :, None] + g[:, :, None, None] * dT[:, None, :, :]
    I = (2 * i + np.arange(3))[:, None] + 0 * np.arange(3)[None, :]; J = 0 * np.arange(3)[:, None] + (2 * j + np.arange(3))[None, :]
    ok = (I > 0) & (I < 2 * n) & (J > 0) & (J < 2 * n); node = np.where(ok, I * (2 * n + 1) + J, -1).ravel()
    idx = np.where(np.repeat(node, 2) >= 0, 2 * np.repeat(node, 2) + np.tile([0, 1], 9), -1)
    return Ub, Gb, idx


def local_B(X, c, x0, y0, h, i, j, n):
    """curl of weight^2 times quadratic splines: 9 functions of the cell"""
    t = (X[:, 0] - x0) / h; r = (X[:, 1] - y0) / h
    S = lambda t: (np.stack([(1 - t) ** 2 / 2, (-2 * t * t + 2 * t + 1) / 2, t * t / 2], 1), np.stack([t - 1, 1 - 2 * t, t], 1) / h, np.stack([1 + 0 * t, -2 + 0 * t, 1 + 0 * t], 1) / h ** 2)
    a, da, dda = S(t); b, db, ddb = S(r); m = len(X); w, gw, hw = weight(X, c)
    f = (a[:, :, None] * b[:, None, :]).reshape(m, 9); fx = (da[:, :, None] * b[:, None, :]).reshape(m, 9); fy = (a[:, :, None] * db[:, None, :]).reshape(m, 9)
    fxx = (dda[:, :, None] * b[:, None, :]).reshape(m, 9); fxy = (da[:, :, None] * db[:, None, :]).reshape(m, 9); fyy = (a[:, :, None] * ddb[:, None, :]).reshape(m, 9)
    gf = np.stack([fx, fy], -1); Hf = np.stack([np.stack([fxx, fxy], -1), np.stack([fxy, fyy], -1)], -2)                              # (m, 9, 2), (m, 9, 2, 2)
    W = w[:, None]; g = 2 * W[..., None] * f[..., None] * gw[:, None, :] + (W * W)[..., None] * gf
    gg = gw[:, None, :, None] * gw[:, None, None, :]; cr = gw[:, None, :, None] * gf[:, :, None, :] + gf[:, :, :, None] * gw[:, None, None, :]
    H = 2 * f[..., None, None] * gg + 2 * W[..., None, None] * cr + (2 * W * f * hw)[..., None, None] * np.eye(2) + (W * W)[..., None, None] * Hf
    Ub, Gb = curl_parts(g, H)
    I = (i - 2 + np.arange(3))[:, None] + 0 * np.arange(3)[None, :]; J = 0 * np.arange(3)[:, None] + (j - 2 + np.arange(3))[None, :]
    ok = (I >= 0) & (I <= n - 3) & (J >= 0) & (J <= n - 3); idx = np.where(ok, I * (n - 2) + J, -1).ravel()
    return Ub, Gb, idx


def solve(arm, n, sig, q, nx, ny, th):
    d = np.array([math.cos(th), math.sin(th)]); c = C0 + q * d; U = d; h = LBOX / n; off = q * d if arm in 'CMVH' else np.zeros(2)
    rw = arm in 'ACLMNTVGH'; hat = {}; wetc = {}; nd = 2 * (2 * n + 1) ** 2 if rw else (n - 2) ** 2; loc = (lambda *a: local_A(*a, aniso=arm == 'N')) if rw else local_B
    A = np.zeros((nd, nd)); M = np.zeros((nd, nd)); bJ = np.zeros(nd); bM = np.zeros(nd); mv = np.zeros(nd); cJ = cM = m0 = 0.; rows = []; npts = 0
    for i in range(n):
        for j in range(n):
            x0 = off[0] + i * h; y0 = off[1] + j * h; X, W, P, npc = cell_points(x0, x0 + h, y0, y0 + h, c, nx, ny)
            if not len(X): continue
            npts += len(X); Ub, Gb, idx = loc(X, c, x0, y0, h, i, j, n); uL, GL = lift(X, c, U); k = idx >= 0; ix = idx[k]; Ub = Ub[:, k]; Gb = Gb[:, k]
            E = (Gb + Gb.swapaxes(-1, -2)) / 2; EL = (GL + GL.swapaxes(-1, -2)) / 2; WU = W[:, None, None] * Ub; WE = W[:, None, None, None] * E
            m = np.einsum('pak,pbk->ab', WU, Ub); v = np.einsum('pakl,pbkl->ab', WE, E)
            A[np.ix_(ix, ix)] += sig * m + 2 * MU * v; M[np.ix_(ix, ix)] += m
            bm = np.einsum('pak,pk->a', WU, uL); bJ[ix] += sig * bm + 2 * MU * np.einsum('pakl,pkl->a', WE, EL); bM[ix] += bm
            e0 = W @ (uL ** 2).sum(1); cM += e0 / 2; cJ += sig * e0 / 2 + MU * (W @ (EL ** 2).sum((1, 2)))
            gfun = np.exp(-((X - c) ** 2).sum(1) / (2 * RAD) ** 2)[:, None] * d; mv[ix] += np.einsum('pak,pk->a', WU, gfun); m0 += W @ (uL * gfun).sum(1)
            if rw:
                dv = Gb[:, :, 0, 0] + Gb[:, :, 1, 1]
                if arm in 'GH':
                    t = (X[:, 0] - x0) / h; r_ = (X[:, 1] - y0) / h; wetc[(i, j)] = len(wetc)
                    for a, ps in enumerate(((1 - t) * (1 - r_), t * (1 - r_), (1 - t) * r_, t * r_)):
                        r = np.zeros(nd); r[ix] = (W * ps) @ dv; rows.append(r)
                    continue
                if arm in 'TV':
                    t = (X[:, 0] - x0) / h; r_ = (X[:, 1] - y0) / h
                    for (di, dj, ps) in ((0, 0, (1 - t) * (1 - r_)), (1, 0, t * (1 - r_)), (0, 1, (1 - t) * r_), (1, 1, t * r_)):
                        r = hat.setdefault((i + di, j + dj), np.zeros(nd)); r[ix] += (W * ps) @ dv
                    continue
                for p in range(npc):
                    wp = W * (P == p); xm = (wp @ X) / wp.sum()
                    for f in ([1 + 0 * wp] if arm in 'AC' else [1 + 0 * wp, (X[:, 0] - xm[0]) / h, (X[:, 1] - xm[1]) / h]):
                        r = np.zeros(nd); r[ix] = (wp * f) @ dv; rows.append(r)
    al = np.flatnonzero(np.diag(M) > 0); D = 1 / np.sqrt(np.diag(A)[al]); As = A[np.ix_(al, al)] * D[:, None] * D[None, :]; bs = bJ[al] * D; info = dict(alive=int(len(al)), points=int(npts))
    if arm in 'GH':
        npr = len(rows); C = np.zeros((npr, npr)); gx, gw_ = gauss01(8)
        for (i, j), kc in wetc.items():
            for ax in (0, 1):
                nb = (i + 1, j) if ax == 0 else (i, j + 1)
                if nb not in wetc: continue
                kn = wetc[nb]; pf = off[ax] + (i + 1) * h if ax == 0 else off[1] + (j + 1) * h; a0 = off[1 - ax] + (j if ax == 0 else i) * h; a1 = a0 + h
                cc = c[ax]; ct = c[1 - ax]; s2 = RAD * RAD - (pf - cc) ** 2; ivs = []
                if s2 <= 0: ivs.append((a0, a1, None))
                else:
                    sq = math.sqrt(s2)
                    if ct - sq > a0: ivs.append((a0, min(a1, ct - sq), ct - sq if ct - sq < a1 else None))
                    if ct + sq < a1: ivs.append((max(a0, ct + sq), a1, ct + sq if ct + sq > a0 else None))
                me = (1, 3) if ax == 0 else (2, 3); ot = (0, 2) if ax == 0 else (0, 1)
                for (lo, hi, end) in ivs:
                    if hi <= lo: continue
                    y = lo + (hi - lo) * gx; wy = (hi - lo) * gw_; r_ = (y - a0) / h
                    wF = np.ones_like(y) if (end is None or WPLAIN) else 1 / (1 + h / np.abs(y - end)); tau = 1 / (MU / (h * wF) ** 2 + sig)
                    J = np.zeros((len(y), npr)); J[:, 4 * kc + me[0]] = 1 - r_; J[:, 4 * kc + me[1]] = r_; J[:, 4 * kn + ot[0]] = -(1 - r_); J[:, 4 * kn + ot[1]] = -r_
                    C += GAM / h * (J * (tau * wy)[:, None]).T @ J
        Bp = np.array(rows)[:, al] * D[None, :]; sc = 1 / np.sqrt(np.diag(C) + (Bp ** 2).sum(1)); Bp = Bp * sc[:, None]; Cs = C * sc[:, None] * sc[None, :]
        na = len(al); KK = np.block([[As, Bp.T], [Bp, -Cs]]); sol = np.linalg.lstsq(KK, np.concatenate([-bs, np.zeros(npr)]), rcond=1e-13)[0]
        cf = np.zeros(nd); cf[al] = D * sol[:na]; pp = sol[na:]; pe = float(pp @ Cs @ pp)
        Jm = .5 * cf @ A @ cf + bJ @ cf + cJ + .5 * pe; K = .5 * cf @ M @ cf + bM @ cf + cM; mom = mv @ cf + m0
        info.update(rows=npr, rank=npr, s_last=1.0, dropped=0, ev_min=0.0, pen=pe)
        return dict(q=float(q), K=float(K), S=float(2 * Jm), m=float(mom), **info)
    if rw:
        if arm in 'TV': rows = [hat[k] for k in sorted(hat)]
        B = np.array(rows)[:, al] * D[None, :]; B /= np.linalg.norm(B, axis=1)[:, None]; _, s, Vt = np.linalg.svd(B, full_matrices=True)
        rk = int((s > RCUT * s[0]).sum()); Z = Vt[rk:].T; info.update(rows=int(len(rows)), rank=rk, s_last=float(s[rk - 1]), s_next=float(s[rk]) if rk < len(s) else 0.)
    else:
        Z = np.eye(len(al))
    R = Z.T @ As @ Z; ev, V = np.linalg.eigh(R); keep = ev > 1e-12 * ev[-1]; y = -V[:, keep] @ ((V[:, keep].T @ (Z.T @ bs)) / ev[keep]); cf = np.zeros(nd); cf[al] = D * (Z @ y)
    info.update(dropped=int((~keep).sum()), ev_min=float(ev[keep].min() / ev[-1]))
    Jm = .5 * cf @ A @ cf + bJ @ cf + cJ; K = .5 * cf @ M @ cf + bM @ cf + cM; mom = mv @ cf + m0
    return dict(q=float(q), K=float(K), S=float(2 * Jm), m=float(mom), **info)


def rough(v):
    v = np.asarray(v); d2 = np.abs(v[2:] - 2 * v[1:-1] + v[:-2]); return float(d2.max() / abs(v.mean())), int(d2.argmax() + 1)


def main():
    arm, n, sig, nx, ny, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; th = float(sys.argv[7]) if len(sys.argv) > 7 else 0.3
    npose = int(sys.argv[8]) if len(sys.argv) > 8 else 35; scans = []; q0 = .5; d = 1 / 34
    for z in range(3):
        qs = q0 + d * (np.arange(npose) - (npose - 1) / 2); rec = [solve(arm, n, sig, q, nx, ny, th) for q in qs]
        R = {k: rough([r[k] for r in rec]) for k in 'KSm'}; scans.append(dict(d=d, rec=rec, R={k: R[k][0] for k in R}, at={k: float(qs[R[k][1]]) for k in R}))
        print(arm, n, sig, 'd=%.3g' % d, ' '.join('R_%s=%.3e at %.5f' % (k, R[k][0], qs[R[k][1]]) for k in 'KSm'), flush=True)
        q0 = float(qs[R['S'][1]]); d /= 10
    json.dump(dict(arm=arm, n=n, sig=sig, nx=nx, ny=ny, th=th, scans=scans), open(out, 'w'))


if __name__ == '__main__':
    main()
