"""2-D steady Stokes round N discs over a fixed floor y = 0 in an open box (zero traction at the sides and the top).
Velocity = lift + weight * Q2 on a square lattice that is not fitted; divergence tested on each wet cell piece by
q * omega, q = 1, x, y; omega = 1 (plain rows) or 1 / G^2 (weighted rows).
Walls b = floor, discs. d_b distance, S = sum 1 / d_b, shares s_b = (1 / d_b) / S, weight w = 1 / S,
1 / G = sum_b s_b (1 - s_b) / (2 w).
Film lift: psi = sum_b [ B_b (psi_b + chi_b) - 2 s_b^2 (1 - s_b)^2 G (v_b x n_b) ], B_b = H(s_b) / sum_c H(s_c),
H = 3 s^2 - 2 s^3, psi_b the rigid stream function of disc b, chi_b one number a disc.  Share lift: sum_b s_b v_b.
Reading: the resistance matrix (3 N square: x, y, turn of each disc), from the dissipation.
"""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl


class J:
    """second-order jet in (x, y)"""
    __slots__ = ('v', 'x', 'y', 'xx', 'xy', 'yy')

    def __init__(s, v, x, y, xx, xy, yy):
        s.v, s.x, s.y, s.xx, s.xy, s.yy = v, x, y, xx, xy, yy

    @staticmethod
    def const(c, like):
        z = np.zeros_like(like); return J(z + c, z, z, z, z, z)

    def __add__(a, b):
        if not isinstance(b, J):
            return J(a.v + b, a.x, a.y, a.xx, a.xy, a.yy)
        return J(a.v + b.v, a.x + b.x, a.y + b.y, a.xx + b.xx, a.xy + b.xy, a.yy + b.yy)
    __radd__ = __add__

    def __neg__(a):
        return J(-a.v, -a.x, -a.y, -a.xx, -a.xy, -a.yy)

    def __sub__(a, b):
        return a + (-b)

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if not isinstance(b, J):
            return J(a.v * b, a.x * b, a.y * b, a.xx * b, a.xy * b, a.yy * b)
        return J(a.v * b.v, a.x * b.v + a.v * b.x, a.y * b.v + a.v * b.y,
                 a.xx * b.v + 2 * a.x * b.x + a.v * b.xx, a.xy * b.v + a.x * b.y + a.y * b.x + a.v * b.xy,
                 a.yy * b.v + 2 * a.y * b.y + a.v * b.yy)
    __rmul__ = __mul__

    def ap(a, f0, f1, f2):
        return J(f0, f1 * a.x, f1 * a.y, f2 * a.x * a.x + f1 * a.xx, f2 * a.x * a.y + f1 * a.xy, f2 * a.y * a.y + f1 * a.yy)

    def inv(a):
        r = 1 / a.v; return a.ap(r, -r * r, 2 * r ** 3)

    def sqrt(a):
        r = np.sqrt(a.v); return a.ap(r, 0.5 / r, -0.25 / r ** 3)


def fields(x, y, discs, blend=3):
    """jets of distances, shares, weight, G and the lift stream functions.
    returns w (jet), G (array), psi list [3 N loads, N chi] (jets), share lift (u, v jets) list [3 N]"""
    z = np.zeros_like(x); o = z + 1
    X = J(x, o, z, z, z, z); Y = J(y, z, o, z, z, z)
    d = [Y]
    for cx, cy, R in discs:
        d.append(((X - cx) * (X - cx) + (Y - cy) * (Y - cy)).sqrt() - R)
    di = [q.inv() for q in d]
    S = di[0]
    for q in di[1:]:
        S = S + q
    w = S.inv()
    s = [q * w for q in di]
    iG = None
    for q in s:
        t = q * (1 - q)
        iG = t if iG is None else iG + t
    G = (iG * S * 0.5).inv()
    if blend == 3:
        H = [q.ap(3 * q.v ** 2 - 2 * q.v ** 3, 6 * q.v * (1 - q.v), 6 - 12 * q.v) for q in s]
    else:
        H = [q.ap(10 * q.v ** 3 - 15 * q.v ** 4 + 6 * q.v ** 5, 30 * q.v ** 2 * (1 - q.v) ** 2, 60 * q.v * (1 - q.v) * (1 - 2 * q.v)) for q in s]
    Hs = H[0]
    for q in H[1:]:
        Hs = Hs + q
    Hi = Hs.inv()
    psi = []; chi = []; sh = []
    for b, (cx, cy, R) in enumerate(discs):
        B = H[b + 1] * Hi; sb = s[b + 1]; db = d[b + 1]
        K = sb.ap(sb.v ** 2 * (1 - sb.v) ** 2, 2 * sb.v * (1 - sb.v) * (1 - 2 * sb.v), 2 - 12 * sb.v + 12 * sb.v ** 2) * G
        # rigid motions: stream function and velocity (jets), v x n with n = grad d_b
        xr = X - cx; yr = Y - cy
        nx = J(db.x, db.xx, db.xy, z, z, z); ny = J(db.y, db.xy, db.yy, z, z, z)   # first-order jets of the normal
        for pb, vx, vy in ((Y, o, z), (-X, z, o), ((xr * xr + yr * yr) * (-0.5), None, None)):
            if vx is None:
                Vx = -yr; Vy = xr
            else:
                Vx = J.const(1.0, x) * vx; Vy = J.const(1.0, x) * vy
            # tangential speed needs second derivatives of the product: rebuild with the normal as a full jet
            psi.append((B, pb, K, Vx, Vy, b))
            sh.append((sb * Vx, sb * Vy))
        chi.append(B)
    return dict(w=w, G=G.v, d=d, s=s, psi=psi, chi=chi, sh=sh, X=X, Y=Y)


def normal_jets(x, y, cx, cy):
    """full jets of the unit normal of a disc (grad of its distance)"""
    z = np.zeros_like(x); o = z + 1
    X = J(x, o, z, z, z, z); Y = J(y, z, o, z, z, z)
    xr = X - cx; yr = Y - cy
    ri = (xr * xr + yr * yr).sqrt().inv()
    return xr * ri, yr * ri


def Efromgrad(g00, g01, g10, g11):
    r2 = math.sqrt(2.0)
    return np.stack([r2 * g00, r2 * g11, g01 + g10], axis=-1)


def lift_E(x, y, discs, blend=3, shear=True):
    """E (npts, 7 N, 3), divergence (npts, 7 N): film loads 3 N, chi N, share loads 3 N; also w jet and G"""
    F = fields(x, y, discs, blend)
    E = []; D = []; z = np.zeros_like(x)
    for B, pb, K, Vx, Vy, b in F['psi']:
        cx, cy, R = discs[b]
        nx, ny = normal_jets(x, y, cx, cy)
        p = B * pb
        if shear:
            p = p - 2.0 * (K * (Vx * ny - Vy * nx))
        E.append(Efromgrad(p.xy, p.yy, -p.xx, -p.xy)); D.append(z)
    for B in F['chi']:
        E.append(Efromgrad(B.xy, B.yy, -B.xx, -B.xy)); D.append(z)
    for u, v in F['sh']:
        E.append(Efromgrad(u.x, u.y, v.x, v.y)); D.append(u.x + v.y)
    return np.stack(E, 1), np.stack(D, 1), F


def lift_vel(x, y, discs, blend=3):
    F = fields(x, y, discs, blend); V = []
    for B, pb, K, Vx, Vy, b in F['psi']:
        cx, cy, R = discs[b]
        nx, ny = normal_jets(x, y, cx, cy)
        p = B * pb - 2.0 * (K * (Vx * ny - Vy * nx))
        V.append(np.stack([p.y, -p.x], -1))
    for B in F['chi']:
        V.append(np.stack([B.y, -B.x], -1))
    for u, v in F['sh']:
        V.append(np.stack([u.v, v.v], -1))
    return np.stack(V, 1)


def Gscalar(x, y, discs):
    d = [y] + [math.hypot(x - cx, y - cy) - R for cx, cy, R in discs]
    d = [max(q, 1e-300) for q in d]
    S = sum(1 / q for q in d); t = 0.0
    for q in d:
        sb = (1 / q) / S; t += sb * (1 - sb)
    return 2 / (t * S) if t > 0 else 1e-300


GX, GW = np.polynomial.legendre.leggauss(6)


def sections(x, discs, Ly):
    """fluid intervals of the vertical line at x"""
    cuts = []
    for cx, cy, R in discs:
        q = R * R - (x - cx) ** 2
        if q > 0:
            r = math.sqrt(q); cuts.append((cy - r, cy + r))
    cuts.sort(); out = []; lo = 0.0
    for a, b in cuts:
        if a > lo:
            out.append((lo, a))
        lo = max(lo, b)
    if Ly > lo:
        out.append((lo, Ly))
    return out


def quadrature(discs, Lx0, Lx1, Ly, h, sx, sy, ratio=1.6, extra=()):
    pts = {Lx0, Lx1}
    for i in range(int(math.floor((Lx0 - sx) / h)), int(math.ceil((Lx1 - sx) / h)) + 1):
        pts.add(sx + i * h)
    for cx, cy, R in discs:
        pts.add(cx)
        for sg in (-1, 1):
            e = cx + sg * R; pts.add(e)
            for k in range(1, 30):
                pts.add(e - sg * R * 2.0 ** -k); pts.add(e + sg * R * 2.0 ** -k)
        for j in range(int(math.floor((cy - R - sy) / h)), int(math.ceil((cy + R - sy) / h)) + 1):
            q = R * R - (sy + j * h - cy) ** 2
            if q > 0:
                pts.add(cx - math.sqrt(q)); pts.add(cx + math.sqrt(q))
    for i, (ax, ay, aR) in enumerate(discs):       # points where two discs are nearest, and their crossings in x
        for bx, by, bR in discs[i + 1:]:
            D = math.hypot(bx - ax, by - ay)
            pts.add(ax + (bx - ax) * aR / D); pts.add(bx - (bx - ax) * bR / D)
    ybk = {q[1] for q in discs}
    for i, (ax, ay, aR) in enumerate(discs):
        for bx, by, bR in discs[i + 1:]:
            D = math.hypot(bx - ax, by - ay); ybk.add(ay + (by - ay) * (aR + 0.5 * (D - aR - bR)) / D)
    ybk = sorted(ybk)
    pts.update(extra)
    pts = sorted(p for p in pts if Lx0 <= p <= Lx1)
    def mlen(x):
        return min((b - a for a, b in sections(x, discs, Ly)), default=Ly)
    pan = []
    def split(a, b, ga, gb, dep):
        if dep < 40 and max(ga, gb) > ratio * min(ga, gb) and b - a > 1e-9:
            m = 0.5 * (a + b); gm = mlen(m)
            split(a, m, ga, gm, dep + 1); split(m, b, gm, gb, dep + 1)
        else:
            pan.append((a, b))
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a > 1e-13:
            e = 1e-9 * (b - a)
            split(a, b, mlen(a + e), mlen(b - e), 0)
    X = []; Y = []; W = []; CI = []; CJ = []
    def ysplit(x, a, b, ga, gb, dep, out):
        m = 0.5 * (a + b); gm = Gscalar(x, m, discs)
        gs = (ga, gb, gm, Gscalar(x, 0.75 * a + 0.25 * b, discs), Gscalar(x, 0.25 * a + 0.75 * b, discs))
        if dep < 40 and max(gs) > ratio * min(gs) and b - a > 1e-10:
            ysplit(x, a, m, ga, gm, dep + 1, out); ysplit(x, m, b, gm, gb, dep + 1, out)
        else:
            out.append((a, b))
    for a, b in pan:
        ci = int(math.floor((0.5 * (a + b) - sx) / h))
        for xg, wg in zip(0.5 * (a + b) + 0.5 * (b - a) * GX, 0.5 * (b - a) * GW):
            for lo, hi in sections(xg, discs, Ly):
                for j in range(int(math.floor((lo - sy) / h)), int(math.floor((hi - sy) / h)) + 1):
                    ya = max(lo, sy + j * h); yb = min(hi, sy + (j + 1) * h)
                    if yb - ya <= 1e-14:
                        continue
                    segs = []; e = 1e-9 * (yb - ya)
                    bk = [ya] + [q for q in ybk if ya + e < q < yb - e] + [yb]      # heights where films are thinnest
                    for p, q in zip(bk[:-1], bk[1:]):
                        e = 1e-9 * (q - p); ysplit(xg, p, q, Gscalar(xg, p + e, discs), Gscalar(xg, q - e, discs), 0, segs)
                    for c, dd in segs:
                        X.append(np.full(6, xg)); Y.append(0.5 * (c + dd) + 0.5 * (dd - c) * GX)
                        W.append(wg * 0.5 * (dd - c) * GW); CI.append(np.full(6, ci)); CJ.append(np.full(6, j))
    X, Y, W, CI, CJ = (np.concatenate(X), np.concatenate(Y), np.concatenate(W), np.concatenate(CI), np.concatenate(CJ))
    keep = Y > 1e-12        # points that rounding puts on a wall (weights of 1e-20) are left out
    for cx, cy, R in discs:
        keep &= np.hypot(X - cx, Y - cy) - R > 1e-12
    return X[keep], Y[keep], W[keep], CI[keep], CJ[keep]


def q2(xi):
    return (np.stack([(1 - xi) * (1 - 2 * xi), 4 * xi * (1 - xi), xi * (2 * xi - 1)], -1),
            np.stack([4 * xi - 3, 4 - 8 * xi, 4 * xi - 1], -1))


def assemble(discs, box, h, sx, sy, ratio=1.6, blend=3, shear=True):
    Lx0, Lx1, Ly = box
    X, Y, W, CI, CJ = quadrature(discs, Lx0, Lx1, Ly, h, sx, sy, ratio)
    EL, DL, F = lift_E(X, Y, discs, blend, shear)
    nL = EL.shape[1]
    w = F['w']; G = F['G']
    xi = (X - sx) / h - CI; et = (Y - sy) / h - CJ
    Nx, dNx = q2(xi); Ny, dNy = q2(et)
    N = (Nx[:, :, None] * Ny[:, None, :]).reshape(-1, 9)
    Nxd = (dNx[:, :, None] * Ny[:, None, :]).reshape(-1, 9) / h
    Nyd = (Nx[:, :, None] * dNy[:, None, :]).reshape(-1, 9) / h
    px = w.x[:, None] * N + w.v[:, None] * Nxd; py = w.y[:, None] * N + w.v[:, None] * Nyd
    r2 = math.sqrt(2.0); z9 = np.zeros_like(px)
    E = np.concatenate([np.stack([r2 * px, z9, py], -1), np.stack([z9, r2 * py, px], -1)], 1)
    Dv = np.concatenate([px, py], 1)
    i0 = CI.min(); j0 = CJ.min(); ni = CI.max() - i0 + 1; nj = CJ.max() - j0 + 1
    nny = 2 * nj + 1; nn = (2 * ni + 1) * nny
    cid = (CI - i0) * nj + (CJ - j0)
    order = np.argsort(cid, kind='stable'); cs = cid[order]
    bounds = np.concatenate([[0], np.nonzero(np.diff(cs))[0] + 1, [len(cs)]])
    rows = []; cols = []; vals = []
    Br = {0: ([], [], []), 1: ([], [], []), 2: ([], [], [])}; rhs = {0: [], 1: [], 2: []}
    bl = np.zeros((2 * nn, nL)); Bp = ([], [], []); dLc = []; info = []
    nrow = {0: 0, 1: 0, 2: 0}; ncell = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]; c = cs[a]; ci = c // nj; cj = c % nj
        nodes = ((2 * ci + np.arange(3))[:, None] * nny + (2 * cj + np.arange(3))[None, :]).ravel()
        dof = np.concatenate([nodes, nodes + nn])
        wt = W[idx]; Ec = E[idx]; Dc = Dv[idx]
        Ac = np.einsum('p,pak,pbk->ab', wt, Ec, Ec)
        rows.append(np.repeat(dof, 18)); cols.append(np.tile(dof, 18)); vals.append(Ac.ravel())
        bl[dof] += np.einsum('p,pak,plk->al', wt, Ec, EL[idx])
        xc = (wt @ X[idx]) / wt.sum(); yc = (wt @ Y[idx]) / wt.sum()
        Q = np.stack([np.ones(len(idx)), (X[idx] - xc) / h, (Y[idx] - yc) / h], 1)
        Gc = G[idx]
        for kind in (0, 1, 2):
            om = np.ones(len(idx)) if kind == 0 else (Gc.min() / Gc) ** 2
            Qw = Q * om[:, None]
            if kind == 2:       # diagnostic: the weighted rows plus the plain mean row (the cell's net flux)
                Qw = np.concatenate([Qw, np.ones((len(idx), 1))], 1)
            M = np.einsum('p,pk,pm->km', wt, Qw, Qw)
            ev, U = np.linalg.eigh(M)
            keep = ev > 1e-13 * ev.max()
            T = U[:, keep] / np.sqrt(ev[keep])
            Bc = T.T @ np.einsum('p,pk,pa->ka', wt, Qw, Dc)
            rc = -T.T @ np.einsum('p,pk,pl->kl', wt, Qw, DL[idx])
            nr = Bc.shape[0]
            Br[kind][0].append(np.repeat(nrow[kind] + np.arange(nr), 18)); Br[kind][1].append(np.tile(dof, nr))
            Br[kind][2].append(Bc.ravel()); rhs[kind].append(rc); nrow[kind] += nr
        Bp[0].append(np.full(18, ncell)); Bp[1].append(dof); Bp[2].append(wt @ Dc)
        dLc.append(wt @ DL[idx]); info.append((wt.sum(), Gc.min(), Gc.max()))
        ncell += 1
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * nn, 2 * nn))
    out = dict(A=A, bl=bl, aLL=np.einsum('p,pak,pbk->ab', W, EL, EL), info=np.array(info), N=len(discs),
               Bp=sp.csr_matrix((np.concatenate(Bp[2]), (np.concatenate(Bp[0]), np.concatenate(Bp[1]))), shape=(ncell, 2 * nn)),
               dLc=np.array(dLc), npts=len(X), area=float(W.sum()))
    for kind in (0, 1, 2):
        out['B%d' % kind] = sp.csr_matrix((np.concatenate(Br[kind][2]), (np.concatenate(Br[kind][0]), np.concatenate(Br[kind][1]))),
                                          shape=(nrow[kind], 2 * nn))
        out['r%d' % kind] = np.concatenate(rhs[kind], 0)
    return out


# arm: (first load index, chi used, rows kind; None = no lattice)
def arm_def(arm, N):
    return {'P': (4 * N, False, 0), 'PW': (4 * N, False, 1), 'L': (0, True, 0), 'LW': (0, True, 1),
            'LWn': (0, False, 1), 'LW4': (0, True, 2), 'PW4': (4 * N, False, 2), 'LA': (0, True, None), 'LAn': (0, False, None)}[arm]


def solve(asm, arm, cond=False):
    N = asm['N']; l0, usechi, kind = arm_def(arm, N)
    aLL = asm['aLL']; ld = np.arange(l0, l0 + 3 * N); ch = np.arange(3 * N, 4 * N)
    res = {}
    if kind is None:
        R = aLL[np.ix_(ld, ld)]
        if usechi:
            C = aLL[np.ix_(ld, ch)]; R = R - C @ np.linalg.solve(aLL[np.ix_(ch, ch)], C.T)
        return dict(R=R.tolist())
    A = asm['A']; d = A.diagonal(); act = np.nonzero(d > 0)[0]; sc = 1 / np.sqrt(d[act])
    S = sp.diags(sc)
    As = (S @ A[act][:, act] @ S).tocsr()
    B = (asm['B%d' % kind][:, act] @ S).tocsr()
    n = len(act); m = B.shape[0]
    bl = asm['bl'][act] * sc[:, None]
    bb = bl[:, ld]
    if usechi:
        col = sp.csr_matrix(bl[:, ch])
        As = sp.bmat([[As, col], [col.T, sp.csr_matrix(aLL[np.ix_(ch, ch)])]]).tocsr()
        B = sp.hstack([B, sp.csr_matrix((m, N))]).tocsr(); n += N
        bb = np.vstack([bb, aLL[np.ix_(ch, ld)]])
    K = sp.bmat([[As, B.T], [B, None]]).tocsc()
    lu = spl.splu(K)
    rhs = np.vstack([-bb, asm['r%d' % kind][:, ld]])
    sol = lu.solve(rhs)
    sol = sol + lu.solve(rhs - K @ sol)
    Z = sol[:n]
    R = aLL[np.ix_(ld, ld)] + bb.T @ Z + Z.T @ bb + Z.T @ (As @ Z)
    defect = (asm['Bp'][:, act] @ S) @ Z[:len(act)] + asm['dLc'][:, ld]
    res = dict(R=R.tolist(), resid=float(np.abs(K @ sol - rhs).max()), lam=float(np.abs(sol[n:]).max()),
               dmax=np.abs(defect).max(0).tolist(), dsum=defect.sum(0).tolist(), n=int(n), m=int(m),
               chi=Z[n - N:n].tolist() if usechi else [])
    k = int(np.argmax(np.abs(defect).max(0))); top = np.argsort(-np.abs(defect[:, k]))[:3]
    res['topcells'] = [[float(abs(defect[c, k])), float(asm['info'][c, 1]), float(asm['info'][c, 2]), float(asm['info'][c, 0])] for c in top]
    if cond:
        Ad = As.toarray(); Bd = B.toarray()
        Sc = Bd @ np.linalg.solve(Ad, Bd.T)
        ev = np.linalg.eigvalsh(0.5 * (Sc + Sc.T))
        res['smin'] = float(ev[0]); res['smax'] = float(ev[-1]); res['amin'] = float(np.linalg.eigvalsh(Ad)[0])
    return res
