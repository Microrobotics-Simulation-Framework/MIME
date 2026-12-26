"""Seam toy: fixed periodic lattice + carried patch blended by a smooth window.
Nearest-flow energy E(q) as the patch moves. Plain technical test code."""
import sys, json
import numpy as np
N = 8
WA, WB = 1, 2
def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n); return 0.5 * (x + 1), 0.5 * w
def win(r, r1, r2):
    s = np.clip((r - r1) / (r2 - r1), 0, 1)
    W = 1 - s**3 * (10 - 15 * s + 6 * s * s)
    dW = -30 * s * s * (1 - s)**2 / (r2 - r1)
    return W, dW
def winc(r, r1, r2):
    s = np.clip((r - r1) / (r2 - r1), 0, 1)
    return s**3 * (10 - 15 * s + 6 * s * s)
def q2(t):
    return (np.stack([(1 - t)**2 / 2, (-2 * t * t + 2 * t + 1) / 2, t * t / 2], -1),
            np.stack([-(1 - t), 1 - 2 * t, t], -1))
def wfun(x, y):
    k = 2 * np.pi / N
    # stream function with waves of 2.7 to 4 cells
    def psi_d(x, y):
        a = np.sin(WA * k * x) * np.sin(WB * k * y) + 0.7 * np.cos(WB * k * x + 0.4) * np.sin(WA * k * y + 1.1)
        return a
    e = 1e-5
    u = (psi_d(x, y + e) - psi_d(x, y - e)) / (2 * e)
    v = -(psi_d(x + e, y) - psi_d(x - e, y)) / (2 * e)
    return u, v
class Toy:
    def __init__(s, hp=1.0, r1=1.2, r2=2.4, th=0.3, ng=6, mode='pu', cut=1e-12, off=(0.37, 0.21), shape='round', bgp='hat', bub=0):
        s.shape = shape; s.bgp = bgp; s.bub = bub; s.thr = 0.0; s.dropc = True
        s.hp, s.r1, s.r2, s.th, s.ng, s.mode, s.cut, s.off = hp, r1, r2, th, ng, mode, cut, off
        s.np1 = int(np.ceil(r2 / hp)) * 2 + 4   # patch lattice size per direction (functions)
    def basis(s, X, Y, c):
        """values and gradients of all scalar velocity functions and pressure functions at points"""
        n = len(X); hp = s.hp
        dx = (X - c[0] + N / 2) % N - N / 2; dy = (Y - c[1] + N / 2) % N - N / 2
        if s.shape == 'round':
            r = np.hypot(dx, dy); W, dW = win(r, s.r1, s.r2)
            rr = np.maximum(r, 1e-300); Wx, Wy = dW * dx / rr, dW * dy / rr; Wc = winc(r, s.r1, s.r2)
        else:  # square window aligned with the patch lattice
            c_, s_ = np.cos(s.th), np.sin(s.th)
            a1 = c_ * dx + s_ * dy; a2 = -s_ * dx + c_ * dy
            W1, d1 = win(np.abs(a1), s.r1, s.r2); W2, d2 = win(np.abs(a2), s.r1, s.r2)
            c1 = winc(np.abs(a1), s.r1, s.r2); c2 = winc(np.abs(a2), s.r1, s.r2); Wc = c1 + c2 - c1 * c2
            W = W1 * W2; g1 = d1 * np.sign(a1) * W2; g2 = W1 * d2 * np.sign(a2)
            Wx = c_ * g1 - s_ * g2; Wy = s_ * g1 + c_ * g2
        nb, npch = N * N, s.np1**2
        F = np.zeros((n, nb + npch + (nb if s.bub else 0))); Gx = np.zeros_like(F); Gy = np.zeros_like(F)
        P = np.zeros((n, nb + npch))
        # fixed lattice
        xs, ys = X - s.off[0], Y - s.off[1]
        i = np.floor(xs).astype(int); j = np.floor(ys).astype(int)
        bx, dbx = q2(xs - i); by, dby = q2(ys - j)
        hx = np.stack([1 - (xs - i), xs - i], -1); hy = np.stack([1 - (ys - j), ys - j], -1)
        rows = np.arange(n)
        for a in range(3):
            for b in range(3):
                col = ((i + a - 1) % N) * N + (j + b - 1) % N
                f = bx[:, a] * by[:, b]; fx = dbx[:, a] * by[:, b]; fy = bx[:, a] * dby[:, b]
                F[rows, col] += Wc * f
                Gx[rows, col] += Wc * fx - Wx * f
                Gy[rows, col] += Wc * fy - Wy * f
        if s.bgp == 'hat':
            for a in range(2):
                for b in range(2):
                    col = ((i + a) % N) * N + (j + b) % N
                    P[rows, col] += Wc * hx[:, a] * hy[:, b]
        else:  # one constant a cell
            P[rows, (i % N) * N + j % N] += Wc
        if s.bub:  # one bubble a cell
            tx, ty = xs - i, ys - j; col = nb + npch + (i % N) * N + j % N
            f = 16 * tx * (1 - tx) * ty * (1 - ty); fx = 16 * (1 - 2 * tx) * ty * (1 - ty); fy = 16 * tx * (1 - tx) * (1 - 2 * ty)
            F[rows, col] += Wc * f; Gx[rows, col] += Wc * fx - Wx * f; Gy[rows, col] += Wc * fy - Wy * f
        # patch (only where W > 0)
        m = W > 0
        ct, st = np.cos(s.th), np.sin(s.th)
        xi = (ct * dx + st * dy) / hp + s.np1 / 2; et = (-st * dx + ct * dy) / hp + s.np1 / 2
        i = np.floor(xi).astype(int); j = np.floor(et).astype(int)
        bx, dbx = q2(xi - i); by, dby = q2(et - j)
        hx = np.stack([1 - (xi - i), xi - i], -1); hy = np.stack([1 - (et - j), et - j], -1)
        for a in range(3):
            for b in range(3):
                ii, jj = i + a - 1, j + b - 1
                ok = m & (ii >= 0) & (ii < s.np1) & (jj >= 0) & (jj < s.np1)
                assert np.all(ok[m]), "patch lattice too small"
                col = nb + ii[ok] * s.np1 + jj[ok]
                f = bx[ok, a] * by[ok, b]
                fxi = dbx[ok, a] * by[ok, b] / hp; fet = bx[ok, a] * dby[ok, b] / hp
                fx = ct * fxi - st * fet; fy = st * fxi + ct * fet
                F[rows[ok], col] += W[ok] * f
                Gx[rows[ok], col] += W[ok] * fx + Wx[ok] * f
                Gy[rows[ok], col] += W[ok] * fy + Wy[ok] * f
        for a in range(2):
            for b in range(2):
                ii, jj = i + a, j + b
                ok = m & (ii >= 0) & (ii < s.np1) & (jj >= 0) & (jj < s.np1)
                col = nb + ii[ok] * s.np1 + jj[ok]
                P[rows[ok], col] += W[ok] * hx[ok, a] * hy[ok, b]
        if s.dropc: P[:, nb + (s.np1 // 2) * s.np1 + s.np1 // 2] = 0.0
        return F, Gx, Gy, P, W, Wc
    def points(s, c):
        g, w = gauss(s.ng)
        # fixed lattice points, weight 1-W
        I, J, A, B = np.meshgrid(np.arange(N), np.arange(N), np.arange(s.ng), np.arange(s.ng), indexing='ij')
        X1 = (I + g[A] + s.off[0]).ravel(); Y1 = (J + g[B] + s.off[1]).ravel(); w1 = (w[A] * w[B]).ravel()
        # patch points, weight W
        hp = s.hp; nc = int(np.ceil(s.r2 / hp))
        I, J, A, B = np.meshgrid(np.arange(-nc, nc), np.arange(-nc, nc), np.arange(s.ng), np.arange(s.ng), indexing='ij')
        xi = ((I + g[A]) * hp).ravel(); et = ((J + g[B]) * hp).ravel(); w2 = (w[A] * w[B]).ravel() * hp * hp
        ct, st = np.cos(s.th), np.sin(s.th)
        X2 = c[0] + ct * xi - st * et; Y2 = c[1] + st * xi + ct * et
        return X1, Y1, w1, X2, Y2, w2
    def energy(s, c, a):
        X1, Y1, w1, X2, Y2, w2 = s.points(c)
        X = np.concatenate([X1, X2]); Y = np.concatenate([Y1, Y2])
        F, Gx, Gy, P, W, Wc = s.basis(X, Y, c)
        wq = np.concatenate([w1 * Wc[:len(w1)], w2 * W[len(w1):]])
        keep = wq > 0
        F, Gx, Gy, P, wq, X, Y = F[keep], Gx[keep], Gy[keep], P[keep], wq[keep], X[keep], Y[keep]
        wu, wv = wfun(X, Y)
        Fw, Gxw, Gyw = F * wq[:, None], Gx * wq[:, None], Gy * wq[:, None]
        M = F.T @ Fw; Kxx = Gx.T @ Gxw; Kyy = Gy.T @ Gyw; Kyx = Gy.T @ Gxw
        n = F.shape[1]
        A = np.zeros((2 * n, 2 * n))
        A[:n, :n] = a * M + 2 * (Kxx + 0.5 * Kyy); A[n:, n:] = a * M + 2 * (Kyy + 0.5 * Kxx)
        A[:n, n:] = Kyx; A[n:, :n] = Kyx.T
        f = a * np.concatenate([Fw.T @ wu, Fw.T @ wv]); c0 = 0.5 * a * np.sum(wq * (wu**2 + wv**2))
        Bm = np.concatenate([P.T @ Gxw, P.T @ Gyw], 1)
        d = np.diag(A).copy(); alive = d > s.thr * d.max()
        if s.mode == 'drop':
            # control: fixed-lattice functions left out while under half of full strength
            full = np.median(d[:N * N]) if False else d[:N * N].max()
            dead = np.zeros(2 * n, bool); nb = N * N
            dead[:nb] = d[:nb] < 0.5 * full; dead[n:n + nb] = d[n:n + nb] < 0.5 * full
            alive &= ~dead
        A = A[np.ix_(alive, alive)]; f = f[alive]; Bm = Bm[:, alive]
        sc = 1 / np.sqrt(np.diag(A)); A = A * sc[:, None] * sc[None, :]; f = f * sc; Bm = Bm * sc[None, :]
        lam, Q = np.linalg.eigh(A); k = lam > s.cut * lam.max()
        s.rankA = int(k.sum()); s.lmin = float(lam[k].min() / lam.max()); s.lcut = lam[~k] / lam.max()
        Ai = (Q[:, k] / lam[k]) @ Q[:, k].T
        x0 = Ai @ f
        S = Bm @ Ai @ Bm.T; ds = np.diag(S).copy(); ra = ds > s.thr * ds.max()
        S = S[np.ix_(ra, ra)]; ss = 1 / np.sqrt(np.diag(S)); S = S * ss[:, None] * ss[None, :]
        rhs = (Bm[ra] @ x0) * ss
        ls, Qs = np.linalg.eigh(S); ks = ls > s.cut * ls.max()
        mu = (Qs[:, ks] / ls[ks]) @ (Qs[:, ks].T @ rhs)
        x = x0 - Ai @ (Bm[ra].T @ (mu * ss))
        E = 0.5 * x @ (A @ x) - f @ x + c0
        return E, int(alive.sum()), int(ra.sum()), int(ks.sum())
def scan(toy, a, c0=(4.03, 3.91), nlev=10, out=None):
    d = np.array([1.0, 0.6]); d /= np.hypot(*d)
    Ef = lambda t: toy.energy((c0[0] + t * d[0], c0[1] + t * d[1]), a)
    ts = np.linspace(0, 1, 65); R = [Ef(t) for t in ts]; E = np.array([r[0] for r in R])
    Em = E.mean(); dd = np.abs(np.diff(E)); m0 = ts[1] - ts[0]
    med = np.median(dd) / m0
    res = dict(Emean=Em, spread=(E.max() - E.min()) / Em, med_slope=med / Em, counts=sorted(set(r[1:] for r in R)), zoom=[])
    noise = max(abs(Ef(t + 1e-10)[0] - Ef(t)[0]) for t in (0.1, 0.5, 0.9)); res['noise'] = noise / Em
    # stand-out: difference from neighbours' mean
    so = dd.copy(); so[1:-1] = np.abs(dd[1:-1] - 0.5 * (dd[:-2] + dd[2:]))
    for idx in np.argsort(so)[-3:]:
        lo, hi = ts[idx], ts[idx + 1]; Elo, Ehi = E[idx], E[idx + 1]; lev = []
        while hi - lo > 1.5e-6:
            tt = np.linspace(lo, hi, 5); ee = [Elo] + [Ef(t)[0] for t in tt[1:-1]] + [Ehi]
            de = np.abs(np.diff(ee)); kk = int(np.argmax(de)); m = tt[1] - tt[0]
            lev.append((m, de[kk] / Em, de[kk] / m / med))
            lo, hi, Elo, Ehi = tt[kk], tt[kk + 1], ee[kk], ee[kk + 1]
        res['zoom'].append(dict(t0=float(ts[idx]), S0=float(dd[idx] / m0 / med), lev=lev))
    res['S'] = max([z['S0'] for z in res['zoom']] + [l[2] for z in res['zoom'] for l in z['lev']])
    return res
if __name__ == '__main__':
    mode, a, hp, ng, cut = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    kw = dict(r1=float(sys.argv[6]), r2=float(sys.argv[7]), shape=sys.argv[8]) if len(sys.argv) > 6 else {}
    if len(sys.argv) > 9: kw.update(bgp=sys.argv[9], bub=int(sys.argv[10]))
    toy = Toy(hp=hp, ng=ng, mode=mode, cut=cut, **kw)
    r = scan(toy, a)
    print(json.dumps(dict(mode=mode, a=a, hp=hp, ng=ng, cut=cut, kw=kw, **r), default=float))
