"""A closed body: a disc of radius 1 in a closed box (|x| < X, 0 < y < H), no slip on every wall, gap g under the disc; 2-D Stokes, viscosity 1.
The disc moves with (0, -1) ('squeeze') or (1, 0) ('slide'); F = its drag along the motion = the dissipation.
A uniform lattice (cell h, shifted by sx, sy cells) is cut by the disc and by the box.
  upper: psi = B(q) (psi_rigid + c) + W * (C1 quadratic splines), W = (w0 w1)^2 / (w0 + w1)^3
  lower: rows = curl of two continuous biquadratic fields + a column (0, -f(x)) from the wall into the disc; the energy is integrated
         exactly over the box minus a polygon inscribed in the disc (a superset of the fluid).
Own code, a test model."""
import numpy as np, scipy.sparse as sp, brk
R = 1.0


class Box:
    def __init__(s, g, X=2.5, top=1.0, h=0.25, sx=0.0, sy=0.0):
        s.g, s.X, s.H, s.h = g, X, g + 2 * R + top, h; s.yc = g + R
        s.xl = -X - sx * h; s.yl = -sy * h
        s.ncx = int(np.ceil((X - s.xl) / h - 1e-12)); s.ncy = int(np.ceil((s.H - s.yl) / h - 1e-12))


def columns(bx, nsub, ngx, extra=()):
    e = set(np.round(bx.xl + np.arange(bx.ncx * nsub + 1) * bx.h / nsub, 14)) | {-R, R, -bx.X, bx.X} | set(np.round(np.asarray(extra, float), 14))
    for l in range(bx.ncy + 1):                          # where the circle meets a lattice line
        d = bx.yl + l * bx.h - bx.yc
        if abs(d) < R: e |= {round(-np.sqrt(R * R - d * d), 14), round(np.sqrt(R * R - d * d), 14)}
    e = np.array(sorted(x for x in e if -bx.X <= x <= bx.X))
    e = e[np.concatenate([[True], np.diff(e) > 1e-13])]
    gx, gw = np.polynomial.legendre.leggauss(ngx)
    xs = ((e[:-1, None] + e[1:, None]) / 2 + (e[1:, None] - e[:-1, None]) / 2 * gx[None, :]).ravel()
    ws = ((e[1:, None] - e[:-1, None]) / 2 * gw[None, :]).ravel()
    return e, xs, ws


def quad(bx, nsub=2, ngx=4, ngy=6, poly=False, extra=()):
    e, xs, ws = columns(bx, nsub, ngx, extra)
    if poly:                                             # chords between the breaks: inside the disc
        en = e[(e >= -R) & (e <= R)]; dn = np.sqrt(np.maximum(R * R - en * en, 0.0))
        dd = np.interp(xs, en, dn, left=0.0, right=0.0)
        # chords may meet lattice lines between breaks: add those points and rebuild once
        more = []
        for sgn in (-1, 1):
            yn = bx.yc + sgn * dn
            for i in range(len(en) - 1):
                a, b = yn[i], yn[i + 1]
                if a == b: continue
                for l in range(int(np.floor((min(a, b) - bx.yl) / bx.h)), int(np.ceil((max(a, b) - bx.yl) / bx.h)) + 1):
                    yy = bx.yl + l * bx.h
                    if min(a, b) < yy < max(a, b): more.append(en[i] + (yy - a) / (b - a) * (en[i + 1] - en[i]))
        e2, xs, ws = columns(bx, nsub, ngx, list(extra) + more)
        dd = np.interp(xs, en, dn, left=0.0, right=0.0)
    else:
        dd = np.sqrt(np.maximum(R * R - xs * xs, 0.0))
    inside = np.abs(xs) < R
    ylo = np.where(inside, bx.yc - dd, np.inf); yhi = np.where(inside, bx.yc + dd, np.inf)
    gy, gwy = np.polynomial.legendre.leggauss(ngy)
    kx = np.clip(np.floor((xs - bx.xl) / bx.h).astype(int), 0, bx.ncx - 1)
    Xs = []; Ys = []; Ws = []; KX = []; JY = []
    for j in range(bx.ncy):
        y0 = max(bx.yl + j * bx.h, 0.0); y1 = min(bx.yl + (j + 1) * bx.h, bx.H)
        if y1 <= y0: continue
        for lo, hi in ((y0 + 0 * xs, np.minimum(y1, ylo)), (np.maximum(y0, np.where(inside, yhi, y1)), y1 + 0 * xs)):
            ok = hi > lo + 1e-300
            if not ok.any(): continue
            yy = (lo[ok, None] + hi[ok, None]) / 2 + (hi[ok, None] - lo[ok, None]) / 2 * gy[None, :]
            Xs.append(np.repeat(xs[ok], ngy)); Ys.append(yy.ravel()); Ws.append((ws[ok, None] * (hi[ok, None] - lo[ok, None]) / 2 * gwy[None, :]).ravel())
            KX.append(np.repeat(kx[ok], ngy)); JY.append(np.full(ok.sum() * ngy, j))
    Q = dict(x=np.concatenate(Xs), y=np.concatenate(Ys), w=np.concatenate(Ws), kx=np.concatenate(KX), jy=np.concatenate(JY))
    Q['tx'] = (Q['x'] - bx.xl) / bx.h - Q['kx']; Q['ty'] = (Q['y'] - bx.yl) / bx.h - Q['jy']
    return Q


def upper_rows(bx, Q, motion, wform='cube', cw=1.0):
    x, y = Q['x'], Q['y']; z = 0 * x; one = 1 + z
    a = (y * (bx.H - y) / bx.H, z, (bx.H - 2 * y) / bx.H, z, z, -2 / bx.H + z)
    b = (1 - (x / bx.X) ** 2, -2 * x / bx.X ** 2, z, -2 / bx.X ** 2 + z, z, z)
    w0 = brk.jmul(a, b)
    w1 = (cw * (x * x + (y - bx.yc) ** 2 - R * R) / (2 * R), cw * x / R, cw * (y - bx.yc) / R, cw / R + z, z, cw / R + z)
    sm = brk.jadd(w0, w1); inv = brk.jfun(1 / sm[0], -1 / sm[0] ** 2, 2 / sm[0] ** 3, sm)
    q = brk.jmul(w0, inv); qq = q[0]
    Bq = brk.jfun(3 * qq ** 2 - 2 * qq ** 3, 6 * qq - 6 * qq ** 2, 6 - 12 * qq, q)
    w = brk.jmul(brk.jmul(w0, w1), inv); W2 = brk.jmul(w, w)
    if wform == 'cube': W2 = brk.jmul(W2, inv)
    pr = (x, one, z, z, z, z) if motion == 'squeeze' else (y, z, one, z, z, z)
    sw = np.sqrt(Q['w'])
    def rows(j): return np.concatenate([2 * j[4] * sw, (j[5] - j[3]) * sw])
    F0 = rows(brk.jmul(Bq, pr)); Fc = rows(Bq)
    Nx, Nx1, Nx2 = brk.bspl(Q['tx'], bx.h); Ny, Ny1, Ny2 = brk.bspl(Q['ty'], bx.h)
    nq = len(x); nys = bx.ncy + 2; nd = (bx.ncx + 2) * nys; Rr = []; C = []; V = []; idx = np.arange(nq)
    for i in range(3):
        for k in range(3):
            s = (Nx[i] * Ny[k], Nx1[i] * Ny[k], Nx[i] * Ny1[k], Nx2[i] * Ny[k], Nx1[i] * Ny1[k], Nx[i] * Ny2[k])
            col = (Q['kx'] + i) * nys + Q['jy'] + k
            Rr.append(np.concatenate([idx, idx + nq])); C.append(np.concatenate([col, col])); V.append(rows(brk.jmul(W2, s)))
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(Rr), np.concatenate(C))), shape=(2 * nq, nd)), Fc, F0


def lower_rows(bx, Q, motion, a=0.5):
    sw = np.sqrt(Q['w']); nq = len(sw); nyn = 2 * bx.ncy + 1; nf = (2 * bx.ncx + 1) * nyn
    Nx, Nx1 = brk.lagr(Q['tx'], bx.h); Ny, Ny1 = brk.lagr(Q['ty'], bx.h)
    Rr = []; C = []; V = []; idx = np.arange(nq); r2 = np.sqrt(0.5)
    for i in range(3):
        for k in range(3):
            fx = Nx1[i] * Ny[k] * sw; fy = Nx[i] * Ny1[k] * sw
            col = (2 * Q['kx'] + i) * nyn + 2 * Q['jy'] + k
            Rr += [idx, idx + nq, idx, idx + 2 * nq]; C += [col, col, col + nf, col + nf]; V += [fy * r2, -fx, fx * r2, fy]
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(Rr), np.concatenate(C))), shape=(3 * nq, 2 * nf))
    t = Q['x'] / a; f = np.where((np.abs(t) < 1) & (Q['y'] < bx.yc), 15 / (16 * a) * (1 - t * t) ** 2, 0.0)
    # squeeze: row 2 = (0, -f): S22 = -f -> d1 = (S11 - S22) / sqrt 2 = f / sqrt 2.  slide: row 1 = (0, -f): S12 = -f -> d2
    f0 = np.concatenate([f * r2 * sw, 0 * sw, 0 * sw]) if motion == 'squeeze' else np.concatenate([0 * sw, -f * sw, 0 * sw])
    return A, None, f0


def exact_hp(g):
    al = np.arccosh(1 + g / R)
    return 4 * np.pi / (al - np.tanh(al))               # squeeze of a cylinder towards a plane, unbounded fluid


def bracket(g, h, motion, sx=0.0, sy=0.0, sides='UL', K=2, cw=1.0, a=0.5, X=2.5, wform='cube'):
    bx = Box(g, X=X, h=h, sx=sx, sy=sy); out = dict(g=g, h=h, motion=motion, sx=sx, sy=sy, cells=bx.ncx * bx.ncy)
    if 'U' in sides:
        Q = quad(bx, 2, 4, 6); A, Fc, f0 = upper_rows(bx, Q, motion, wform, cw); u, val = brk.lsq(A, Fc, f0)
        out['U'] = val; out['nU'] = A.shape[1] + 1; out['c'] = float(u[-1])
        out['Uc'] = brk.value(*upper_rows(bx, quad(bx, 4, 6, 10), motion, wform, cw), u)
        out['Uc2'] = brk.value(*upper_rows(bx, quad(bx, 8, 6, 12), motion, wform, cw), u)
    if 'L' in sides:
        Q = quad(bx, K, 8, 4, poly=True, extra=(-a, a)); A, Fc, f0 = lower_rows(bx, Q, motion, a); u, val = brk.lsq(A, Fc, f0)
        out['L'] = 1 / val; out['nL'] = A.shape[1]
        Q2 = quad(bx, K, 12, 6, poly=True, extra=(-a, a)); out['L2'] = 1 / brk.value(*lower_rows(bx, Q2, motion, a), u)
        out['area_over'] = float(Q['w'].sum() - (2 * bx.X * bx.H - np.pi * R * R))
    return out
