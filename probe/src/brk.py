"""Two-sided energy bounds for the drag of a lid sliding over a wall, 2-D Stokes, periodic along x.
Fluid: 0 < y < g(x), x periodic with period PER; wall y = 0 at rest, lid y = g(x) moving with (1, 0); viscosity 1.
A uniform lattice (cells hx by hy, lines at y = y0 + j hy) is cut by both faces.
  upper: stream function psi = B(q) (y + c) + w^2 * (C1 quadratic tensor splines), energy int 4 psi_xy^2 + (psi_yy - psi_xx)^2
  lower: stress rows = curl of two continuous biquadratic fields + a uniform shear, F >= 1 / int |dev S|^2
  lowerA: symmetric stress from an Airy function in C1 quadratic splines + a uniform shear
Own code, a test model."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla

PER = 1.0
DENSE = 3500
CK = 0    # test only: number of kinked waves a period in the lid weight's factor (a ridge of the weight inside the fluid)


class Geo:
    def __init__(s, g0, eps, m=1, ph=0.0, kind='sin'):
        s.g0, s.eps, s.m, s.ph, s.kind = g0, eps, m, ph, kind
        s.gmax = g0 * (1 + abs(eps))

    def g(s, x):
        k = 2 * np.pi * s.m / PER
        if s.kind == 'sin':
            a = k * x + s.ph
            return s.g0 * (1 + s.eps * np.sin(a)), s.g0 * s.eps * k * np.cos(a), -s.g0 * s.eps * k * k * np.sin(a)
        if s.kind == 'tri':   # triangle wave, kinks at its extremes
            t = ((x * s.m / PER + s.ph / (2 * np.pi)) % 1.0)
            tri = np.where(t < 0.5, 4 * t - 1, 3 - 4 * t)
            d = np.where(t < 0.5, 4.0, -4.0) * s.m / PER
            return s.g0 * (1 + s.eps * tri), s.g0 * s.eps * d, 0 * x
        raise ValueError

    def breaks(s):
        if s.kind == 'tri':
            t0 = -s.ph / (2 * np.pi)
            return sorted(set(np.round(((np.arange(0, 2 * s.m + 2) * 0.5 + t0) * PER / s.m) % PER, 15)))
        return []


def lubrication(geo, n=400000):
    x = (np.arange(n) + 0.5) * PER / n; g = geo.g(x)[0]; dx = PER / n
    I1 = (dx / g).sum(); I2 = (dx / g ** 2).sum(); I3 = (dx / g ** 3).sum()
    return 4 * I1 - 3 * I2 ** 2 / I3


def quad(geo, n, hy, y0, nsub, ngx, ngy, xb=()):
    """points in the fluid part of every cell: x by Gauss on nsub parts of a cell (split at kinks), y by Gauss on the wet interval."""
    hx = PER / n
    gx, gwx = np.polynomial.legendre.leggauss(ngx); gy, gwy = np.polynomial.legendre.leggauss(ngy)
    e = set(np.round(np.arange(n * nsub + 1) * hx / nsub, 15)) | set(geo.breaks()) | set(np.round(np.asarray(xb, float) % PER, 15)); e = np.array(sorted(e)); e = e[(e >= 0) & (e <= PER)]
    xs = ((e[:-1, None] + e[1:, None]) / 2 + (e[1:, None] - e[:-1, None]) / 2 * gx[None, :]).ravel()
    ws = ((e[1:, None] - e[:-1, None]) / 2 * gwx[None, :]).ravel()
    kx = np.minimum((xs / hx).astype(int), n - 1)
    gg = geo.g(xs)[0]
    jmin = int(np.floor((0 - y0) / hy + 1e-12)); jmax = int(np.floor((geo.gmax - y0) / hy - 1e-12))
    X = []; Y = []; W = []; KX = []; JY = []
    for j in range(jmin, jmax + 1):
        lo = np.maximum(y0 + j * hy, 0.0); hi = np.minimum(y0 + (j + 1) * hy, gg); ok = hi > lo
        if not ok.any(): continue
        lo_ = np.broadcast_to(lo, gg.shape)[ok]; hi_ = hi[ok]
        yy = (lo_[:, None] + hi_[:, None]) / 2 + (hi_[:, None] - lo_[:, None]) / 2 * gy[None, :]
        ww = ws[ok][:, None] * (hi_[:, None] - lo_[:, None]) / 2 * gwy[None, :]
        X.append(np.repeat(xs[ok], ngy)); Y.append(yy.ravel()); W.append(ww.ravel())
        KX.append(np.repeat(kx[ok], ngy)); JY.append(np.full(ok.sum() * ngy, j - jmin))
    d = dict(x=np.concatenate(X), y=np.concatenate(Y), w=np.concatenate(W), kx=np.concatenate(KX), jy=np.concatenate(JY),
             n=n, hx=hx, hy=hy, y0=y0, jmin=jmin, ncy=jmax - jmin + 1)
    d['tx'] = d['x'] / hx - d['kx']; d['ty'] = (d['y'] - y0) / hy - (d['jy'] + jmin)
    return d


# ---- second-order jets: (v, x, y, xx, xy, yy)
def jmul(a, b):
    return (a[0] * b[0], a[1] * b[0] + a[0] * b[1], a[2] * b[0] + a[0] * b[2],
            a[3] * b[0] + 2 * a[1] * b[1] + a[0] * b[3],
            a[4] * b[0] + a[1] * b[2] + a[2] * b[1] + a[0] * b[4],
            a[5] * b[0] + 2 * a[2] * b[2] + a[0] * b[5])


def jfun(f, f1, f2, a):
    return (f, f1 * a[1], f1 * a[2], f2 * a[1] ** 2 + f1 * a[3], f2 * a[1] * a[2] + f1 * a[4], f2 * a[2] ** 2 + f1 * a[5])


def jadd(a, b): return tuple(p + q for p, q in zip(a, b))


def jdiv(a, b): return jmul(a, jfun(1 / b[0], -1 / b[0] ** 2, 2 / b[0] ** 3, b))


def bspl(t, h):
    N = np.array([(1 - t) ** 2 / 2, (-2 * t * t + 2 * t + 1) / 2, t * t / 2])
    N1 = np.array([-(1 - t), 1 - 2 * t, t]) / h
    N2 = np.array([1 + 0 * t, -2 + 0 * t, 1 + 0 * t]) / h ** 2
    return N, N1, N2


def lagr(t, h):
    N = np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])
    N1 = np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1]) / h
    return N, N1


def weights(geo, Q, cn=1.0, wform='harm', cvar=0.0):
    """wall weight w0 = y; lid weight w1 = c(x) (g - y), c = cn (1 + cvar sin(2 pi x)); lift ratio q = w0 / (w0 + w1)."""
    x, y = Q['x'], Q['y']; g, g1, g2 = geo.g(x); z = 0 * x; k = 2 * np.pi / PER
    w0 = (y, z, 1 + z, z, z, z)
    gy = (g - y, g1, -1 + z, g2, z, z)
    c = (cn * (1 + cvar * np.sin(k * x)), cn * cvar * k * np.cos(k * x), z, -cn * cvar * k * k * np.sin(k * x), z, z)
    if CK:
        t = (x * CK / PER) % 1.0
        c = (cn * (1 + cvar * np.where(t < 0.5, 4 * t - 1, 3 - 4 * t)), cn * cvar * np.where(t < 0.5, 4.0, -4.0) * CK / PER, z, z, z, z)
    w1 = jmul(c, gy)
    q = jdiv(w0, jadd(w0, w1))
    sm = jadd(w0, w1); inv = jfun(1 / sm[0], -1 / sm[0] ** 2, 2 / sm[0] ** 3, sm)
    w = jmul(w0, w1) if wform == 'prod' else jmul(jmul(w0, w1), inv)
    return w0, w1, q, w, inv


def upper_rows(geo, Q, cn=1.0, wform='harm', cvar=0.0, blend='cubic'):
    n, hx, hy, ncy = Q['n'], Q['hx'], Q['hy'], Q['ncy']
    w0, w1, q, w, inv = weights(geo, Q, cn, wform, cvar)
    qq = q[0]
    if blend == 'cubic': Bq = jfun(3 * qq ** 2 - 2 * qq ** 3, 6 * qq - 6 * qq ** 2, 6 - 12 * qq, q)
    else: Bq = jfun(qq ** 3 * (10 - 15 * qq + 6 * qq ** 2), 30 * qq ** 2 * (1 - qq) ** 2, 60 * qq * (1 - qq) * (1 - 2 * qq), q)   # quintic
    z = 0 * qq
    yc = (Q['y'], z, 1 + z, z, z, z)
    sw = np.sqrt(Q['w'])
    def rows(j): return np.concatenate([2 * j[4] * sw, (j[5] - j[3]) * sw])
    F0 = rows(jmul(Bq, yc)); Fc = rows(Bq)
    W2 = jmul(w, w)
    if wform == 'cube': W2 = jmul(W2, inv)     # (w0 w1)^2 / (w0 + w1)^3: a length
    if wform == 'min':                         # test only: the nearer wall's distance, squared: its gradient jumps on the film's mid-line
        wm = tuple(np.where(w0[0] < w1[0], a, b) for a, b in zip(w0, w1)); W2 = jmul(wm, wm)
    Nx, Nx1, Nx2 = bspl(Q['tx'], hx); Ny, Ny1, Ny2 = bspl(Q['ty'], hy)
    nq = len(qq); nys = ncy + 2; nd = n * nys
    R = []; C = []; V = []; idx = np.arange(nq)
    for a in range(3):
        for b in range(3):
            s = (Nx[a] * Ny[b], Nx1[a] * Ny[b], Nx[a] * Ny1[b], Nx2[a] * Ny[b], Nx1[a] * Ny1[b], Nx[a] * Ny2[b])
            r = rows(jmul(W2, s)); col = ((Q['kx'] + a) % n) * nys + Q['jy'] + b
            R.append(np.concatenate([idx, idx + nq])); C.append(np.concatenate([col, col])); V.append(r)
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(2 * nq, nd))
    return A, Fc, F0


def lower_rows(geo, Q):
    n, hx, hy, ncy = Q['n'], Q['hx'], Q['hy'], Q['ncy']
    sw = np.sqrt(Q['w']); nq = len(sw); nyn = 2 * ncy + 1; nf = 2 * n * nyn; nn = 2 * nf
    Nx, Nx1 = lagr(Q['tx'], hx); Ny, Ny1 = lagr(Q['ty'], hy)
    R = []; C = []; V = []; idx = np.arange(nq); r2 = np.sqrt(0.5)
    for a in range(3):
        for b in range(3):
            fx = Nx1[a] * Ny[b] * sw; fy = Nx[a] * Ny1[b] * sw
            col = ((2 * Q['kx'] + a) % (2 * n)) * nyn + 2 * Q['jy'] + b
            # phi1: d1 = phi1_y / r2', d2 = -phi1_x ; phi2: d1 = phi2_x * r2, d3 = phi2_y
            R += [idx, idx + nq, idx, idx + 2 * nq]; C += [col, col, col + nf, col + nf]
            V += [fy * r2, -fx, fx * r2, fy]
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(3 * nq, nn))
    f0 = np.concatenate([0 * sw, sw / PER, 0 * sw])
    return A, None, f0


def lowerA_rows(geo, Q):
    n, hx, hy, ncy = Q['n'], Q['hx'], Q['hy'], Q['ncy']
    sw = np.sqrt(Q['w']); nq = len(sw); nys = ncy + 2; nd = n * nys
    Nx, Nx1, Nx2 = bspl(Q['tx'], hx); Ny, Ny1, Ny2 = bspl(Q['ty'], hy)
    R = []; C = []; V = []; idx = np.arange(nq)
    for a in range(3):
        for b in range(3):
            col = ((Q['kx'] + a) % n) * nys + Q['jy'] + b
            R += [idx, idx + nq]; C += [col, col]
            V += [(Nx[a] * Ny2[b] - Nx2[a] * Ny[b]) / 2 * sw, -Nx1[a] * Ny1[b] * sw]
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(2 * nq, nd))
    f0 = np.concatenate([0 * sw, sw / PER])
    return A, None, f0


def lsq(A, Fc, f0):
    """minimise |A u + c Fc + f0|^2; several regularised solves of the scaled normal equations, the best kept.  Returns u, c, value."""
    M = sp.hstack([A, sp.csr_matrix(Fc[:, None])]).tocsr() if Fc is not None else A
    if M.shape[1] > DENSE:
        import scipy.sparse.linalg as spl
        K = (M.T @ M).tocsc(); b = -(M.T @ f0); dg = K.diagonal(); dg[dg <= 0] = dg.max()
        lu = spl.splu((K + sp.diags(1e-10 * dg)).tocsc()); u = lu.solve(b)
        for _ in range(3): u = u + lu.solve(b - K @ u)
        return u, float(((M @ u + f0) ** 2).sum())
    K = (M.T @ M).toarray(); b = -(M.T @ f0)
    d = np.sqrt(np.diag(K)); live = d > 0; d[~live] = 1.0
    Ks = K / d[:, None] / d[None, :]; bs = b / d
    best = None
    try:
        lam, Vv = sla.eigh(Ks)
        cuts = (1e-15, 1e-13, 1e-11, 1e-9, 1e-7)
        for cut in cuts:
            keep = lam > cut * lam[-1]
            u = (Vv[:, keep] @ ((Vv[:, keep].T @ bs) / lam[keep])) / d
            val = float(((M @ u + f0) ** 2).sum())
            if best is None or val < best[1]: best = (u, val)
    except Exception:
        u = np.linalg.lstsq(Ks, bs, rcond=1e-12)[0] / d; best = (u, float(((M @ u + f0) ** 2).sum()))
    u, val = best
    return u, val


def value(A, Fc, f0, u):
    M = sp.hstack([A, sp.csr_matrix(Fc[:, None])]).tocsr() if Fc is not None else A
    return float(((M @ u + f0) ** 2).sum())


def bracket(geo, n, hy=None, y0=0.0, nsub=None, ngx=4, ngy=6, cn=1.0, wform='harm', cvar=0.0, blend='cubic',
            check=True, sides='ULA', dual_n=None, dual_hy=None):
    """returns dict: U, L, LA as solved with the given quadrature, and Uc, Lc, LAc re-integrated with a 4 times finer one."""
    hx = PER / n; hy = hx if hy is None else hy
    if nsub is None: nsub = int(max(4, np.ceil(16 * geo.m / n)))
    out = dict(n=n, hy=hy, y0=y0, nsub=nsub, ngx=ngx, ngy=ngy)
    Q = quad(geo, n, hy, y0, nsub, ngx, ngy)
    Qc = quad(geo, n, hy, y0, 4 * nsub, 6, ngy + 4) if check else None
    out['nq'] = len(Q['w']); out['area_err'] = float(Q['w'].sum() - geo.g0 * PER)
    if 'U' in sides:
        A, Fc, f0 = upper_rows(geo, Q, cn, wform, cvar, blend); u, val = lsq(A, Fc, f0)
        out['U'] = val; out['nU'] = A.shape[1] + 1; out['c'] = float(u[-1])
        if check: out['Uc'] = value(*upper_rows(geo, Qc, cn, wform, cvar, blend), u)
        out['_u'] = u
    dn = dual_n or n; dhy = dual_hy or (hy if dual_n is None else PER / dn)
    if dual_n or dual_hy:
        Q = quad(geo, dn, dhy, y0, int(max(4, np.ceil(16 * geo.m / dn))), ngx, ngy)
        Qc = quad(geo, dn, dhy, y0, 4 * int(max(4, np.ceil(16 * geo.m / dn))), 6, ngy + 4) if check else None
    if 'L' in sides:
        A, Fc, f0 = lower_rows(geo, Q); u, val = lsq(A, Fc, f0)
        out['L'] = 1 / val; out['nL'] = A.shape[1]
        if check: out['Lc'] = 1 / value(*lower_rows(geo, Qc), u)
    if 'A' in sides:
        A, Fc, f0 = lowerA_rows(geo, Q); u, val = lsq(A, Fc, f0)
        out['LA'] = 1 / val
        if check: out['LAc'] = 1 / value(*lowerA_rows(geo, Qc), u)
    return out


def leak_energy(geo, Q, u, delta, shape, cn=1.0, wform='harm'):
    """energy 2 |D v|^2 of v = curl psi + (delta * d/dy [m(x) B(q)], 0): walls kept, volume not.  m has the size of the mean flux."""
    A, Fc, f0 = upper_rows(geo, Q, cn, wform)
    nq = len(Q['w']); sw = np.sqrt(Q['w'])
    M = sp.hstack([A, sp.csr_matrix(Fc[:, None])]).tocsr(); r = M @ u + f0
    pxy2 = r[:nq] / sw; pyymxx = r[nq:] / sw          # 2 psi_xy, psi_yy - psi_xx
    x = Q['x']; g, g1, g2 = geo.g(x); k = 2 * np.pi * geo.m / PER
    if shape == 'gap': m = (g - geo.g0) / (geo.eps * geo.g0); m1 = g1 / (geo.eps * geo.g0)
    else: m = np.cos(k * x + geo.ph); m1 = -k * np.sin(k * x + geo.ph)
    m = m * geo.g0 / 2; m1 = m1 * geo.g0 / 2
    w0, w1, q, w, inv = weights(geo, Q, cn, wform); qq = q[0]
    # extra u = delta * m(x) B'(q) q_y ; its x and y derivatives
    B1 = 6 * qq - 6 * qq ** 2; B2 = 6 - 12 * qq
    ux = delta * (m1 * B1 * q[2] + m * (B2 * q[1] * q[2] + B1 * q[4]))
    uy = delta * m * (B2 * q[2] ** 2 + B1 * q[5])
    D11 = pxy2 / 2 + ux; D22 = -pxy2 / 2; D12 = (pyymxx + uy) / 2
    E = float((Q['w'] * 2 * (D11 ** 2 + D22 ** 2 + 2 * D12 ** 2)).sum())
    return E, float(np.sqrt((Q['w'] * ux ** 2).sum()))
