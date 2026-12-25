"""2-D stream-function cut-lattice model: Stokes drag of a disc inside a circular wall.

Velocity u = curl(psi), psi = B(s) (r_k + c) + 2 W^2 (grad r_k . grad s) + W^2 phi,
phi = bicubic B-splines on a fixed lattice, c one constant, no divergence rows, no multiplier.
Outer wall: circle radius R centred (0,-R) (its top is the origin). Disc: radius a, centre (cx,cy).
Energy (dissipation, mu=1): int 4 psi_xy^2 + (psi_yy - psi_xx)^2 over the fluid.
"""
import argparse, json, math, sys
import numpy as np
import scipy.sparse as sp

GX = {n: np.polynomial.legendre.leggauss(n) for n in (10, 12, 16)}


class J:
    """value and derivatives up to second order: f, fx, fy, fxx, fxy, fyy"""
    __slots__ = ("f", "x", "y", "xx", "xy", "yy")

    def __init__(s, f, x, y, xx, xy, yy):
        s.f, s.x, s.y, s.xx, s.xy, s.yy = f, x, y, xx, xy, yy

    def __add__(s, o):
        if isinstance(o, J):
            return J(s.f + o.f, s.x + o.x, s.y + o.y, s.xx + o.xx, s.xy + o.xy, s.yy + o.yy)
        return J(s.f + o, s.x, s.y, s.xx, s.xy, s.yy)
    __radd__ = __add__

    def __neg__(s):
        return J(-s.f, -s.x, -s.y, -s.xx, -s.xy, -s.yy)

    def __sub__(s, o):
        return s + (-o)

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        if isinstance(o, J):
            return J(s.f * o.f, s.x * o.f + s.f * o.x, s.y * o.f + s.f * o.y,
                     s.xx * o.f + 2 * s.x * o.x + s.f * o.xx,
                     s.xy * o.f + s.x * o.y + s.y * o.x + s.f * o.xy,
                     s.yy * o.f + 2 * s.y * o.y + s.f * o.yy)
        return J(s.f * o, s.x * o, s.y * o, s.xx * o, s.xy * o, s.yy * o)
    __rmul__ = __mul__

    def inv(s):
        g = 1.0 / s.f
        g2 = g * g
        g3 = g2 * g
        return J(g, -s.x * g2, -s.y * g2, -s.xx * g2 + 2 * s.x * s.x * g3,
                 -s.xy * g2 + 2 * s.x * s.y * g3, -s.yy * g2 + 2 * s.y * s.y * g3)


def fields(x, y, P):
    """jets of W^2, the c-function, and the three data functions at points x, y"""
    R, a, cx, cy = P["R"], P["a"], P["cx"], P["cy"]
    z = np.zeros_like(x)
    o = np.ones_like(x)
    X = J(x, o, z, z, z, z)
    Y = J(y, z, o, z, z, z)
    wo = (X * X + Y * Y + 2 * R * Y) * (-0.5 / R)
    dx = X - cx
    dy = Y - cy
    wi = (dx * dx + dy * dy - a * a) * (0.5 / a)
    wm = P.get("wmod", "")
    if wm == "k2":            # slope 2 at the disc: not a distance to first order
        wi = wi * 2.0
    elif wm == "curv":        # slope 1 at the disc, changed at second order
        wi = wi * (1 + 0.5 * wi * (1.0 / a))
    s = wo * (wo + wi).inv()
    W = s * wi
    W2 = W * W
    bl = P["blend"]
    if bl == "herm":
        B = s * s * (3 - 2 * s)
    elif bl == "lin":
        B = s
    elif bl == "quint":
        B = s * s * s * (10 - 15 * s + 6 * s * s)
    else:
        raise ValueError(bl)
    # gradients of the weights (polynomial jets)
    wox, woy = X * (-1.0 / R), (Y + R) * (-1.0 / R)
    wix, wiy = dx * (1.0 / a), dy * (1.0 / a)
    if wm == "k2":
        wix, wiy = wix * 2.0, wiy * 2.0
    elif wm == "curv":
        w0 = (dx * dx + dy * dy - a * a) * (0.5 / a)
        fac = 1 + w0 * (1.0 / a)
        wix, wiy = wix * fac, wiy * fac
    q = s * (1 - s)
    q2 = q * q
    data = []
    # unit motions: Ux, Uy, spin.  u = (psi_y, -psi_x)
    rk = [(dy, (0 * X, 0 * X + 1.0)), (-dx, (0 * X - 1.0, 0 * X)),
          ((dx * dx + dy * dy) * (-0.5), (-dx, -dy))]
    for r, (gx, gy) in rk:
        corr = q2 * (wi * (gx * wox + gy * woy) - wo * (gx * wix + gy * wiy)) * 2.0
        data.append(B * r + corr)
    return W2, B, data


def bs(t, h):
    """cubic B-spline values and derivatives on a cell, local t in [0,1]; shape (4, n)"""
    N = np.array([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3]) / 6
    D = np.array([-3 * (1 - t) ** 2, 9 * t ** 2 - 12 * t, -9 * t ** 2 + 6 * t + 3, 3 * t ** 2]) / (6 * h)
    D2 = np.array([6 * (1 - t), 18 * t - 12, -18 * t + 6, 6 * t]) / (6 * h * h)
    return N, D, D2


def cell_quad(x0, x1, y0, y1, P, nxq, nyq):
    """quadrature points and weights of the wet part of a lattice cell"""
    R, a, cx, cy = P["R"], P["a"], P["cx"], P["cy"]
    brk = []
    for yl in (y0, y1):
        d = -yl * (2 * R + yl)
        if d > 0:
            r = math.sqrt(d)
            brk += [-r, r]
        d = (a - (yl - cy)) * (a + (yl - cy))
        if d > 0:
            r = math.sqrt(d)
            brk += [cx - r, cx + r]
    brk += [-R, R, cx - a, cx + a]
    xs_ = P.get("xstar", cx)
    for k in range(1, P["kd"] + 1):
        brk += [xs_ - P["h"] * 2.0 ** (-k), xs_ + P["h"] * 2.0 ** (-k)]
    brk.append(xs_)
    xs = sorted(set([x0, x1] + [b for b in brk if x0 < b < x1]))
    gt, gw = GX[nxq]
    gt = 0.5 * (gt + 1)
    gw = 0.5 * gw
    yt, yw = GX[nyq]
    yt = 0.5 * (yt + 1)
    yw = 0.5 * yw
    px, py, pw = [], [], []
    sl = (-R, cx - a)     # left extremes: root behaviour to their right
    sr = (R, cx + a)      # right extremes: root behaviour to their left
    for xa, xb in zip(xs[:-1], xs[1:]):
        if xb - xa <= 0:
            continue
        xm = 0.5 * (xa + xb)
        # each half is integrated in tau = sqrt(distance to the nearest vertical tangent on its side)
        vl = [v for v in sl if v <= xa]
        vr = [v for v in sr if v >= xb]
        if vl:
            v = max(vl)
            t0, t1 = math.sqrt(xa - v), math.sqrt(xm - v)
            tau = t0 + (t1 - t0) * gt
            xq1 = v + tau * tau
            wq1 = gw * (t1 - t0) * 2 * tau
        else:
            xq1 = xa + (xm - xa) * gt
            wq1 = gw * (xm - xa)
        if vr:
            v = min(vr)
            t0, t1 = math.sqrt(v - xb), math.sqrt(v - xm)
            tau = t0 + (t1 - t0) * gt
            xq2 = v - tau * tau
            wq2 = gw * (t1 - t0) * 2 * tau
        else:
            xq2 = xm + (xb - xm) * gt
            wq2 = gw * (xb - xm)
        xq = np.concatenate([xq1, xq2])
        wq = np.concatenate([wq1, wq2])
        for xv, wv in zip(xq, wq):
            d = (R - xv) * (R + xv)
            if d <= 0:
                continue
            sq = math.sqrt(d)
            lo = max(y0, -R - sq)
            hi = min(y1, -xv * xv / (R + sq))
            if hi <= lo:
                continue
            d = (a - (xv - cx)) * (a + (xv - cx))
            if d > 0:
                sq = math.sqrt(d)
                ivs = [(lo, min(hi, cy - sq)), (max(lo, cy + sq), hi)]
            else:
                ivs = [(lo, hi)]
            for (u, v) in ivs:
                if v > u:
                    px.append(np.full(nyq, xv))
                    py.append(u + (v - u) * yt)
                    pw.append(wv * (v - u) * yw)
    if not px:
        return None
    return np.concatenate(px), np.concatenate(py), np.concatenate(pw)


def assemble(P):
    h, R = P["h"], P["R"]
    ox, oy = P["ox"], P["oy"]          # a lattice line at x = ox, a lattice line at y = oy
    i0 = math.floor((-R - ox) / h) - 1
    i1 = math.ceil((R - ox) / h) + 1
    j0 = math.floor((-2 * R - oy) / h) - 1
    j1 = math.ceil((0.0 - oy) / h) + 1
    nx, ny = i1 - i0, j1 - j0
    nb = (nx + 3) * (ny + 3)
    rows, cols, vals = [], [], []
    Kue = np.zeros((nb, 4))
    Kee = np.zeros((4, 4))
    npieces = 0
    minfrac = 1.0
    area = 0.0
    for i in range(nx):
        xa = ox + (i0 + i) * h
        for j in range(ny):
            ya = oy + (j0 + j) * h
            q = cell_quad(xa, xa + h, ya, ya + h, P, P["nxq"], P["nyq"])
            if q is None:
                continue
            x, y, w = q
            npieces += 1
            fr = w.sum() / (h * h)
            area += w.sum()
            minfrac = min(minfrac, fr)
            W2, B, data = fields(x, y, P)
            Nx, Dx, D2x = bs((x - xa) / h, h)
            Ny, Dy, D2y = bs((y - ya) / h, h)
            f = (Nx[:, None, :] * Ny[None, :, :]).reshape(16, -1)
            fx = (Dx[:, None, :] * Ny[None, :, :]).reshape(16, -1)
            fy = (Nx[:, None, :] * Dy[None, :, :]).reshape(16, -1)
            fxx = (D2x[:, None, :] * Ny[None, :, :]).reshape(16, -1)
            fxy = (Dx[:, None, :] * Dy[None, :, :]).reshape(16, -1)
            fyy = (Nx[:, None, :] * D2y[None, :, :]).reshape(16, -1)
            pxx = W2.xx * f + 2 * W2.x * fx + W2.f * fxx
            pxy = W2.xy * f + W2.x * fy + W2.y * fx + W2.f * fxy
            pyy = W2.yy * f + 2 * W2.y * fy + W2.f * fyy
            ex = [B] + data
            E1 = np.vstack([2 * pxy] + [2 * e.xy[None, :] for e in ex])       # (20, nq)
            E2 = np.vstack([pyy - pxx] + [(e.yy - e.xx)[None, :] for e in ex])
            G = (E1 * w) @ E1.T + (E2 * w) @ E2.T
            if P["plant"] > 0:
                m = (E2 * w).sum(axis=1) / w.sum()
                G = G + P["plant"] * h * h * np.outer(m, m)
            idx = ((i + np.arange(4))[:, None] * (ny + 3) + (j + np.arange(4))[None, :]).ravel()
            rows.append(np.repeat(idx, 16))
            cols.append(np.tile(idx, 16))
            vals.append(G[:16, :16].ravel())
            Kue[idx] += G[:16, 16:]
            Kee += G[16:, 16:]
    K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nb, nb)).tocsr()
    return K, Kue, Kee, dict(nx=nx, ny=ny, nb=nb, npieces=npieces, minfrac=minfrac, area=area)


def pcg(A, b, dinv, tol, maxit, e0):
    """Jacobi-preconditioned CG; returns x, the energy history e0 - (2 b.x - x.A.x), its"""
    x = np.zeros_like(b)
    r = b.copy()
    z = dinv * r
    p = z.copy()
    rz = r @ z
    rz0 = rz
    hist = []
    q = 0.0  # 2 b.x - x A x, accumulated
    for it in range(1, maxit + 1):
        Ap = A @ p
        al = rz / (p @ Ap)
        x += al * p
        r -= al * Ap
        q += al * rz
        hist.append(e0 - q)
        z = dinv * r
        rzn = r @ z
        if rzn <= tol * tol * rz0:
            break
        p = z + (rzn / rz) * p
        rz = rzn
    return x, np.array(hist), it


def solve(P):
    K, Kue, Kee, info = assemble(P)
    nb = info["nb"]
    d = K.diagonal()
    act = np.where(d > 0)[0]
    # unknowns: active splines and c
    n = len(act) + 1
    A = sp.bmat([[K[act][:, act], sp.csr_matrix(Kue[act, :1])],
                 [sp.csr_matrix(Kue[act, :1].T), sp.csr_matrix(Kee[:1, :1])]]).tocsr()
    Bm = np.vstack([Kue[act, 1:], Kee[:1, 1:]])        # (n, 3)
    Kdd = Kee[1:, 1:]
    dg = A.diagonal()
    out = dict(info, n=n)
    if P["scale"]:
        dinv = 1.0 / dg
    else:
        dinv = np.ones(n) / dg.max()
    S = np.zeros((3, 3))
    U = np.zeros((n, 3))
    its, its10 = [], []
    for k in range(3):
        x, hist, it = pcg(A, -Bm[:, k], dinv, P["tol"], P["maxit"], Kdd[k, k])
        U[:, k] = x
        its.append(it)
        fin = hist[-1]
        its10.append(int(np.argmax(np.abs(hist - fin) <= 1e-10 * abs(fin)) + 1))
    S = Kdd + Bm.T @ U + U.T @ Bm + U.T @ (A @ U)
    out.update(S=S.tolist(), its=its, its10=its10, c=U[-1].tolist())
    R = A @ U + Bm
    out["res"] = [float(np.linalg.norm(R[:, k] * np.sqrt(dinv)) / np.linalg.norm(Bm[:, k] * np.sqrt(dinv))) for k in range(3)]
    if P["dense"]:
        sc = 1 / np.sqrt(dg)
        As = (A.toarray() * sc[:, None]) * sc[None, :]
        lam, V = np.linalg.eigh(As)
        out["lam_max"] = float(lam[-1])
        out["n_below"] = {str(t): int((lam < t * lam[-1]).sum()) for t in (1e-8, 1e-12, 1e-16)}
        keep = lam > 1e-13 * lam[-1]
        bs_ = Bm * sc[:, None]
        cf = V[:, keep].T @ bs_
        Sp = Kdd - cf.T @ (cf / lam[keep][:, None])
        out["S_pinv"] = Sp.tolist()
    return out


def exact_concentric(a, R):
    """drag of translation and torque of spin (unit speeds, mu=1), concentric disc in a circle"""
    M = np.array([[a ** 3, a * math.log(a), a, 1 / a],
                  [3 * a * a, math.log(a) + 1, 1, -1 / a ** 2],
                  [R ** 3, R * math.log(R), R, 1 / R],
                  [3 * R * R, math.log(R) + 1, 1, -1 / R ** 2]])
    A, Bc, C, D = np.linalg.solve(M, np.array([a, 1.0, 0, 0]))
    t, w = np.polynomial.legendre.leggauss(400)
    r = a + (R - a) * 0.5 * (t + 1)
    w = w * 0.5 * (R - a)
    f = A * r ** 3 + Bc * r * np.log(r) + C * r + D / r
    f1 = 3 * A * r * r + Bc * (np.log(r) + 1) + C - D / r ** 2
    f2 = 6 * A * r + Bc / r + 2 * D / r ** 3
    err = f1 / r - f / r ** 2
    ert = 0.5 * (-f2 + f1 / r - f / r ** 2)
    num = 2 * math.pi * np.sum(w * r * (2 * err ** 2 + 2 * ert ** 2))
    formula = 4 * math.pi / (math.log(R / a) - (R * R - a * a) / (R * R + a * a))
    torque = 4 * math.pi * a * a * R * R / (R * R - a * a)
    return dict(F_num=float(num), F_formula=float(formula), T=float(torque))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, default=1.0)
    ap.add_argument("--R", type=float, default=2.6)
    ap.add_argument("--gap", type=float, default=-1.0, help="gap at the top; negative: concentric")
    ap.add_argument("--ninv", type=int, default=4, help="cells per disc radius")
    ap.add_argument("--fx", type=float, default=0.37, help="lattice offset in x, fraction of a cell")
    ap.add_argument("--delta", type=float, default=0.412, help="a lattice line at y = yref - delta*h")
    ap.add_argument("--yref", default="top", help="top: outer wall's top; disc: disc's top")
    ap.add_argument("--blend", default="herm")
    ap.add_argument("--plant", type=float, default=0.0)
    ap.add_argument("--noscale", action="store_true")
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-13)
    ap.add_argument("--maxit", type=int, default=40000)
    ap.add_argument("--nxq", type=int, default=12)
    ap.add_argument("--nyq", type=int, default=12)
    ap.add_argument("--theta", type=float, default=0.0, help="degrees: the film sits at this angle from the top")
    ap.add_argument("--wmod", default="")
    ap.add_argument("--out", default="")
    g = ap.parse_args(argv)
    a, R = g.a, g.R
    h = a / g.ninv
    cy = -R if g.gap < 0 else -g.gap - a
    yref = 0.0 if g.yref == "top" else cy + a
    cx = 0.0
    if g.theta != 0.0:
        th = math.radians(g.theta)
        cx, cy = (R - a - g.gap) * math.sin(th), -R + (R - a - g.gap) * math.cos(th)
    P = dict(a=a, R=R, cx=cx, cy=cy, xstar=R * math.sin(math.radians(g.theta)), h=h, ox=g.fx * h, oy=yref - g.delta * h, blend=g.blend,
             plant=g.plant, scale=not g.noscale, dense=g.dense, tol=g.tol, maxit=g.maxit,
             nxq=g.nxq, nyq=g.nyq, kd=0, wmod=g.wmod)
    if g.gap > 0:
        rho = a * R / (R - a)
        foot = math.sqrt(2 * rho * g.gap)
        P["kd"] = max(0, math.ceil(math.log2(h / (0.25 * foot)))) + (2 if g.theta != 0.0 else 0)
    out = solve(P)
    out["args"] = vars(g)
    out["kd"] = P["kd"]
    if g.gap < 0:
        out["exact"] = exact_concentric(a, R)
    else:
        rho = a * R / (R - a)
        out["lub_squeeze"] = 3 * math.pi * math.sqrt(2) * (rho / g.gap) ** 1.5
    s = json.dumps(out)
    if g.out:
        with open(g.out, "w") as f:
            f.write(s + "\n")
    S = np.array(out["S"])
    print("n", out["n"], "pieces", out["npieces"], "minfrac %.3e" % out["minfrac"], "its", out["its"], "its10", out["its10"])
    print("S diag", S[0, 0], S[1, 1], S[2, 2], "asym", abs(S - S.T).max())
    for k in ("exact", "lub_squeeze", "S_pinv", "n_below", "res"):
        if k in out:
            print(k, out[k])


if __name__ == "__main__":
    main()
