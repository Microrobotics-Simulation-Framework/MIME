"""One backward-Euler step in the unit box with regions that may change volume; two more velocity forms beside the rig's.
  N, T, V, Pen : as in av.py (same functions), integrated here by a cut-cell rule with positive weights
  M   : curl(psi) + W (I - t t') grad(phi) in each region, t = grad W turned by 90 degrees; W has slope 1 on the edge
  Mm  : planted, W (I + t t') grad(phi)
  L   : stream function chi (A(th) + s B(th)) at each surface + s^2 a_out outside + s^2 a_in inside; -s grad(phi) inside
  LnoB: L without B (planted);  Lmg: L with one spline set on both sides in place of a_in and a_out (planted)
blend: 'chi' = cut-off of a fixed width; 'film' = cubic to the other walls outside; 'wide' = that, and polynomials inside.
jp: how distances to several surfaces are joined, 1 / d^jp summed (1 or 2).
Optional: one number q times a source-sink field between two discs, lifted at the walls by a cubic blend."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
import av
from av import tens

class J:
    """value, gradient and second derivatives of a function at many points"""
    def __init__(s, v, x, y, xx, xy, yy): s.d = (v, x, y, xx, xy, yy)
    @staticmethod
    def of(o, like): z = np.zeros_like(like); return J(z + o, z, z, z, z, z)
    def _j(s, o): return o if isinstance(o, J) else J.of(o, s.d[0])
    def __add__(s, o): o = s._j(o); return J(*[a + b for a, b in zip(s.d, o.d)])
    __radd__ = __add__
    def __neg__(s): return J(*[-a for a in s.d])
    def __sub__(s, o): return s + (-s._j(o))
    def __rsub__(s, o): return s._j(o) - s
    def __mul__(s, o):
        if not isinstance(o, J): return J(*[a * o for a in s.d])
        a, ax, ay, axx, axy, ayy = s.d; b, bx, by, bxx, bxy, byy = o.d
        return J(a * b, ax * b + a * bx, ay * b + a * by, axx * b + 2 * ax * bx + a * bxx, axy * b + ax * by + ay * bx + a * bxy, ayy * b + 2 * ay * by + a * byy)
    __rmul__ = __mul__
    def f(s, f0, f1, f2):
        v, x, y, xx, xy, yy = s.d; return J(f0, f1 * x, f1 * y, f1 * xx + f2 * x * x, f1 * xy + f2 * x * y, f1 * yy + f2 * y * y)
    def pw(s, p): v = s.d[0]; return s.f(v ** p, p * v ** (p - 1), p * (p - 1) * v ** (p - 2))
    def __truediv__(s, o): return s * (o.pw(-1.0) if isinstance(o, J) else 1.0 / o)

def xyj(x, y): z = np.zeros_like(x); o = z + 1; return J(x, o, z, z, z, z), J(y, z, o, z, z, z)
def local(r, x, y):
    X, Y = xyj(x, y); c, s = np.cos(r['al']), np.sin(r['al']); dx, dy = X - r['c'][0], Y - r['c'][1]
    return (c * dx + s * dy) * (1 / r['a']), (c * dy - s * dx) * (1 / r['b'])            # ellipse -> unit circle
def sfun(r, x, y): p, q = local(r, x, y); return (p * p + q * q - 1) * (min(r['a'], r['b']) / 2)
def angle(p, q):
    rho2 = p * p + q * q; P, Q = p.d[0], q.d[0]; r2 = rho2.d[0]; th = np.arctan2(Q, P)
    tp, tq = -Q / r2, P / r2; tpp, tpq, tqq = 2 * P * Q / r2 ** 2, (Q * Q - P * P) / r2 ** 2, -2 * P * Q / r2 ** 2
    g = lambda a, b: tpp * p.d[a] * p.d[b] + tpq * (p.d[a] * q.d[b] + p.d[b] * q.d[a]) + tqq * q.d[a] * q.d[b]
    return J(th, tp * p.d[1] + tq * q.d[1], tp * p.d[2] + tq * q.d[2], g(1, 1), g(1, 2), g(2, 2))
def wn(r, x, y):
    """weight of slope 1 on the edge; the rig's own weight on a disc"""
    p, q = local(r, x, y); w0 = (1 - p * p - q * q) * 0.5; A = (p * p) * (1 / r['a'] ** 2) + (q * q) * (1 / r['b'] ** 2) + w0 * (2 / (r['a'] * r['b']))
    return w0 * A.pw(-0.5)

# ---------- cut-cell rule, positive weights ----------
def cutquad(n, regs, lev, ng=8, ngc=10, xb=()):
    """lev[k]: values of s whose level curves also split the cells.  Returns x, y, w, label (region index or -1)."""
    h = 1.0 / n; g, w = np.polynomial.legendre.leggauss(ng); gc, wc = np.polynomial.legendre.leggauss(ngc)
    cur = []
    for k, r in enumerate(regs):
        w0 = min(r['a'], r['b']) / 2; c, s = np.cos(r['al']), np.sin(r['al'])
        for l in [0.0] + list(lev[k]):
            f = np.sqrt(1 + l / w0); a, b = f * r['a'], f * r['b']
            axx, ayy, axy = c * c / a ** 2 + s * s / b ** 2, s * s / a ** 2 + c * c / b ** 2, c * s * (1 / a ** 2 - 1 / b ** 2)
            ex, ey = np.hypot(a * c, b * s), np.hypot(a * s, b * c); cur.append((r['c'][0], r['c'][1], axx, ayy, axy, ex, ey))
    touched = np.zeros((n, n), bool); G = []
    for (cx, cy, axx, ayy, axy, ex, ey) in cur:
        # x where the curve meets y = j h
        dy = np.arange(n + 1) * h - cy; D = (axy * dy) ** 2 - axx * (ayy * dy ** 2 - 1); ok = D >= 0; r_ = np.sqrt(np.where(ok, D, 0))
        G.append([np.array([cx + (-axy * dy[j] - r_[j]) / axx, cx + (-axy * dy[j] + r_[j]) / axx]) if ok[j] else np.zeros(0) for j in range(n + 1)])
        t = np.linspace(0, 2 * np.pi, 400 * n + 1); P = np.array([[axx, axy], [axy, ayy]]); Li = np.linalg.inv(np.linalg.cholesky(P)).T
        q = Li @ np.array([np.cos(t), np.sin(t)]); i, j = np.floor((cx + q[0]) * n).astype(int), np.floor((cy + q[1]) * n).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n); touched[i[ok], j[ok]] = True
    grow = touched.copy(); grow[1:] |= touched[:-1]; grow[:-1] |= touched[1:]; t2 = grow.copy(); grow[:, 1:] |= t2[:, :-1]; grow[:, :-1] |= t2[:, 1:]   # neighbours too: grazing cuts
    X, Y, W, Lb = [], [], [], []
    I, Jx = np.nonzero(~grow); x0 = (I[:, None, None] + 0.5 + 0.5 * g[None, :, None]) * h; y0 = (Jx[:, None, None] + 0.5 + 0.5 * g[None, None, :]) * h
    X.append(np.broadcast_to(x0, (len(I), ng, ng)).ravel()); Y.append(np.broadcast_to(y0, (len(I), ng, ng)).ravel())
    W.append(np.broadcast_to(w[None, :, None] * w[None, None, :] * h * h / 4, (len(I), ng, ng)).ravel())
    for i, j in zip(*np.nonzero(grow)):
        xa, xz, ya, yz = i * h, (i + 1) * h, j * h, (j + 1) * h; br = [np.array([xa, xz]), np.asarray(xb, float)]
        for C, gg in zip(cur, G): br += [gg[j], gg[j + 1], np.array([C[0] - C[5], C[0] + C[5]])]
        br = np.unique(np.concatenate(br)); br = br[(br >= xa) & (br <= xz)]; br = br[np.r_[True, np.diff(br) > 1e-15]]
        for p in range(len(br) - 1):
            dl = br[p + 1] - br[p]; xi = 0.5 + 0.5 * gc; xs = br[p] + dl * xi * xi * (3 - 2 * xi); wx = dl * 6 * xi * (1 - xi) * 0.5 * wc
            ys = [np.full(ngc, ya), np.full(ngc, yz)]
            for (cx, cy, axx, ayy, axy, ex, ey) in cur:
                dx = xs - cx; D = (axy * dx) ** 2 - ayy * (axx * dx ** 2 - 1)
                if D.max() <= 0: continue
                rt = np.sqrt(np.maximum(D, 0)); ys += [np.clip(cy + (-axy * dx - rt) / ayy, ya, yz), np.clip(cy + (-axy * dx + rt) / ayy, ya, yz)]
            ys = np.sort(np.array(ys), axis=0); d = np.diff(ys, axis=0); a, b = np.nonzero(d > 0)
            yy = ys[a, b][:, None] + d[a, b][:, None] * (0.5 + 0.5 * gc)[None, :]
            X.append(np.repeat(xs[b], ngc)); Y.append(yy.ravel()); W.append((wx[b][:, None] * d[a, b][:, None] * 0.5 * wc[None, :]).ravel())
    X, Y, W = map(np.concatenate, (X, Y, W)); Lb = np.full(len(X), -1)
    for k, r in enumerate(regs): Lb[sfun(r, X, Y).d[0] < 0] = k
    return X, Y, W, Lb

DER = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
def curlrows(P): return [P[2], -P[1], P[4], P[5], -P[3], -P[4]]                    # u1, u2, u1x, u1y, u2x, u2y from a stream function's jet
def sj(F, T):
    """jet (list of sparse) of F times each spline"""
    f, fx, fy, fxx, fxy, fyy = [sp.diags(a) for a in F.d]; t, tx, ty, txx, txy, tyy = T
    return [f @ t, fx @ t + f @ tx, fy @ t + f @ ty, fxx @ t + 2 * (fx @ tx) + f @ txx, fxy @ t + fx @ ty + fy @ tx + f @ txy, fyy @ t + 2 * (fy @ ty) + f @ tyy]

class GF:
    def __init__(s, n, form, regs, rho=1.0, mu=1.0, kapf=0.0, q=False, blend='chi', ng=8, ngc=10, xb=(), load=None, thr=0.0, Mfac=0.5, chunk=30000, jp=1.0):
        s.jp = jp
        s.n, s.form, s.regs, s.q, s.blend, s.load, s.thr = n, form, regs, q, blend, load, thr
        nb = n + 3; ii, jj = np.meshgrid(np.arange(nb), np.arange(nb), indexing='ij'); dr = 1 if form == 'Pen' else 2
        base = np.flatnonzero(((ii >= dr) & (ii < nb - dr) & (jj >= dr) & (jj < nb - dr)).ravel()); allb = np.arange(nb * nb)
        s.L = form[0] == 'L'; s.cw = [0.8 * min(r['a'], r['b']) / 2 for r in regs]; bl = []; K = range(len(regs))
        if form == 'Pen': bl += [('U1', base), ('U2', base)]
        elif s.L: bl += [('ao', base)] + ([('ai%d' % k, allb) for k in K] if form != 'Lmg' else [])
        else: bl += [('psi', base)]
        if form[0] in 'TML': bl += [('phi%d' % k, allb) for k in K]
        if form in ('V', 'Pen'): bl += [(v % k, allb) for k in K for v in ('v1_%d', 'v2_%d')]
        s.off = {}; o = 0
        for nm, ix in bl: s.off[nm] = (o, ix); o += len(ix)
        s.nm = []
        for r in regs:
            t = (np.arange(4000) + 0.5) * 2 * np.pi / 4000; per = np.mean(np.hypot(r['a'] * np.sin(t), r['b'] * np.cos(t))) * 2 * np.pi; s.nm.append(int(np.floor(per * n * Mfac / 2 + 1e-9)))
        if s.L:
            for k in K: s.off['A%d' % k] = (o, None); o += 2 * s.nm[k] + 1; s.off['B%d' % k] = (o, None); o += 2 * s.nm[k] + 1
        s.nq = o if q else None; s.N = o + (1 if q else 0)
        lev = [([-s.cw[k]] if blend != 'wide' else []) + ([s.cw[k]] if blend == 'chi' else []) if s.L else [] for k in K]
        x, y, w, lb = cutquad(n, regs, lev, ng, ngc, xb); s.npts = len(x)
        s.M = s.V = s.K = sp.csr_matrix((s.N, s.N)); s.l = np.zeros(s.N); s.th = [np.zeros(s.N) for _ in regs]
        for k in range(-1, len(regs)):
            ix = np.flatnonzero(lb == k); r = regs[k] if k >= 0 else dict(rho=rho, mu=mu, kap=kapf, p0=0.0)
            for c in range(0, len(ix), chunk):
                j = ix[c:c + chunk]; B = s.rows(x[j], y[j], k); wj = w[j]; M_, V_, K_ = av.Model._E(B, wj, r['rho'], r['mu'], r['kap'])
                s.M = s.M + M_; s.V = s.V + V_; s.K = s.K + K_
                if load: f1, f2 = load(x[j], y[j]); s.l += B[0].T @ (wj * f1) + B[1].T @ (wj * f2)
                if k >= 0: t = (B[2] + B[5]).T @ wj; s.th[k] += t; s.l += r['p0'] * t

    def put(s, nm, M):
        o, ix = s.off[nm]; M = (M.tocsc()[:, ix]).tocoo(); return sp.csr_matrix((M.data, (M.row, M.col + o)), shape=(M.shape[0], s.N))
    def putd(s, o, cols):
        """dense columns"""
        D = np.array(cols).T; m, c = D.shape; return sp.csr_matrix((D.ravel(), np.tile(np.arange(c) + o, m), np.arange(m + 1) * c), shape=(m, s.N))
    def walls(s, x, y, skip):
        X, Y = xyj(x, y); q = -s.jp; a = X.pw(q) + (1 - X).pw(q) + Y.pw(q) + (1 - Y).pw(q)
        for j, r in enumerate(s.regs):
            if j != skip: a = a + sfun(r, x, y).pw(q)
        return a.pw(1 / q)

    def rows(s, x, y, k):
        T = [tens(s.n, x, y, *d) for d in DER]; Z = sp.csr_matrix((len(x), s.N)); B = [Z] * 6; f = s.form
        add = lambda C: [a + b for a, b in zip(B, C)]
        if f == 'Pen': t, tx, ty = T[:3]; B = [s.put('U1', t), s.put('U2', t), s.put('U1', tx), s.put('U1', ty), s.put('U2', tx), s.put('U2', ty)]
        elif not s.L: B = [s.put('psi', M) for M in curlrows(T)]
        else:
            if k < 0 or f == 'Lmg':
                F = J.of(1.0, x)
                for r in s.regs: u = sfun(r, x, y); F = F * u * u
                B = add([s.put('ao', M) for M in curlrows(sj(F, T))])
            else: u = sfun(s.regs[k], x, y); B = add([s.put('ai%d' % k, M) for M in curlrows(sj(u * u, T))])
            for m, r in enumerate(s.regs):
                if k >= 0 and k != m: continue
                u = sfun(r, x, y); v = u.d[0]; cw = s.cw[m]
                if k >= 0 or s.blend == 'chi':
                    z = u * (1 / cw); e = 1 - z * z; e = J(*[np.where(np.abs(v) < cw, a, 0.0) for a in (e * e * e * e).d]); h0, h1 = e, u * e
                else: t = u / (u + s.walls(x, y, m)); t1 = 1 - t; h0, h1 = 1 - 3 * (t * t) + 2 * (t * t * t), u * t1 * t1
                if k >= 0 and s.blend == 'wide':                       # no width: the disc's (ellipse's) own polynomials inside
                    p, q = local(r, x, y); z = p.d[0] + 1j * q.d[0]; w0 = min(r['a'], r['b']) / 2; ca, cb = [[] for _ in range(6)], [[] for _ in range(6)]
                    for i in range(s.nm[m] + 1):
                        f0, f1, f2 = z ** i, i * z ** max(i - 1, 0), i * (i - 1) * z ** max(i - 2, 0); dz = [p.d[a] + 1j * q.d[a] for a in (1, 2)]
                        zj = (f0, f1 * dz[0], f1 * dz[1], f2 * dz[0] ** 2, f2 * dz[0] * dz[1], f2 * dz[1] ** 2)
                        for g in ([J(*[a.real for a in zj])] + ([J(*[a.imag for a in zj])] if i else [])):
                            for e_, a in zip(ca, curlrows((g * (1 - u * (i / (2 * w0)))).d)): e_.append(a)
                            for e_, a in zip(cb, curlrows((g * u).d)): e_.append(a)
                    B = add([s.putd(s.off['A%d' % m][0], c) for c in ca])
                    if f != 'LnoB': B = add([s.putd(s.off['B%d' % m][0], c) for c in cb])
                    continue
                near = np.flatnonzero(h0.d[0] != 0) if (k >= 0 or s.blend == 'chi') else np.arange(len(x))
                if len(near) == 0: continue
                p, q = local(r, x[near], y[near]); th = angle(p, q); cut = lambda h: J(*[a[near] for a in h.d])
                for nm, h in (('A%d' % m, cut(h0)), ('B%d' % m, cut(h1))):
                    if f == 'LnoB' and nm[0] == 'B': continue
                    cols = [[] for _ in range(6)]
                    for i in range(s.nm[m] + 1):
                        c_, s_ = np.cos(i * th.d[0]), np.sin(i * th.d[0])
                        for g in ([th.f(c_, -i * s_, -i * i * c_)] + ([th.f(s_, i * c_, -i * i * s_)] if i else [])):
                            for e_, a in zip(cols, curlrows((h * g).d)): e_.append(a)
                    S = sp.csr_matrix((np.ones(len(near)), (near, np.arange(len(near)))), shape=(len(x), len(near)))
                    B = add([S @ s.putd(s.off[nm][0], c) for c in cols])
        if k >= 0 and f != 'N':
            r = s.regs[k]
            if f in ('V', 'Pen'):
                W = -sfun(r, x, y); P = sj(W, T); a, b = 'v1_%d' % k, 'v2_%d' % k
                B = add([s.put(a, P[0]), s.put(b, P[0]), s.put(a, P[1]), s.put(a, P[2]), s.put(b, P[1]), s.put(b, P[2])])
            else:
                nm = 'phi%d' % k; t, tx, ty, txx, txy, tyy = T; dg = sp.diags
                if f in ('T', 'L', 'LnoB', 'Lmg'):
                    w0, wx, wy = (-sfun(r, x, y)).d[:3]; o = 0 * w0; T11 = (w0, wx, wy); T12 = (o, o, o); T22 = T11
                else:
                    w0, wx, wy, wxx, wxy, wyy = wn(r, x, y).d; sg = -1.0 if f == 'M' else 1.0            # t = (-wy, wx)
                    T11 = (w0 * (1 + sg * wy * wy), wx * (1 + sg * wy * wy) + sg * 2 * w0 * wy * wxy, wy * (1 + sg * wy * wy) + sg * 2 * w0 * wy * wyy)
                    T22 = (w0 * (1 + sg * wx * wx), wx * (1 + sg * wx * wx) + sg * 2 * w0 * wx * wxx, wy * (1 + sg * wx * wx) + sg * 2 * w0 * wx * wxy)
                    T12 = (-sg * w0 * wx * wy, -sg * (wx * wx * wy + w0 * (wxx * wy + wx * wxy)), -sg * (wy * wx * wy + w0 * (wxy * wy + wx * wyy)))
                v = lambda A, g: dg(A[0]) @ g[0]; vx = lambda A, g: dg(A[1]) @ g[0] + dg(A[0]) @ g[1]; vy = lambda A, g: dg(A[2]) @ g[0] + dg(A[0]) @ g[2]
                gx, gy = (tx, txx, txy), (ty, txy, tyy)
                B = add([s.put(nm, h(A, gx) + h(C, gy)) for h, A, C in ((v, T11, T12), (v, T12, T22), (vx, T11, T12), (vy, T11, T12), (vx, T12, T22), (vy, T12, T22))])
        if s.q: B = add([sp.csr_matrix((a, (np.arange(len(x)), np.full(len(x), s.nq))), shape=(len(x), s.N)) for a in s.source(x, y, k)])
        return B

    def source(s, x, y, k):
        c = [r['c'] for r in s.regs]
        if k >= 0:
            sg = 1 - 2 * k; R = s.regs[k]['a']; g = av._radial(x, y, c[k], lambda r2: (np.full_like(r2, 1 / (2 * np.pi * R * R)), np.zeros_like(r2)))
            g = sg * (g - av._point(x, y, c[1 - k])); return [g[0], g[1], g[2], g[3], g[4], g[5]]
        X, Y = xyj(x, y); th = [angle(X - p[0], Y - p[1]) for p in c]; Ps = (th[0] - th[1]) * (1 / (2 * np.pi)); v = np.mod(Ps.d[0] + 0.5, 1.0) - 0.5
        # the cut of v must lie on the segment between the centres: turn both angles to its direction (their difference is unchanged)
        Ps = J(v, *Ps.d[1:]); d = [((X - p[0]) * (X - p[0]) + (Y - p[1]) * (Y - p[1])).pw(0.5) for p in c]
        E = d[0] + d[1] - np.hypot(c[0][0] - c[1][0], c[0][1] - c[1][1]); a, b = sfun(s.regs[0], x, y), sfun(s.regs[1], x, y)
        j = s.jp; ap, bp, Ep = a.pw(j), b.pw(j), E.pw(j); wb = ((ap * bp * Ep) / (ap * bp + ap * Ep + bp * Ep)).pw(1 / j); xw, yw = X.pw(-j) + (1 - X).pw(-j), Y.pw(-j) + (1 - Y).pw(-j)
        t = wb / (wb + (xw + yw).pw(-1 / j)); return curlrows((Ps * (1 - 3 * (t * t) + 2 * (t * t * t))).d)

    def solve(s, dt=1.0, eig=False, l=None):
        A = (s.M / dt + s.V + dt * s.K).tocsr(); l = s.l if l is None else l; d = A.diagonal(); keep = d > 1e-300
        for nm, (o, ix) in s.off.items():
            if nm[:3] == 'phi':
                e = d[o:o + len(ix)]; keep[o + int(np.argmax(e))] = False
                if s.thr: keep[o:o + len(ix)] &= e > s.thr * e.max()
        ix = np.flatnonzero(keep); s.nn = len(ix); A = A[ix][:, ix].tocsc(); d = 1 / np.sqrt(d[ix]); D = sp.diags(d); As = (D @ A @ D).tocsc(); As = (As + As.T) * 0.5
        lu = spl.splu(As.tocsc()); b = d * l[ix]; z = lu.solve(b)
        for _ in range(2): z = z + lu.solve(b - As @ z)
        s.res = float(np.linalg.norm(As @ z - b) / max(np.linalg.norm(b), 1e-300)); u = np.zeros(s.N); u[ix] = d * z; s.eig = None
        if eig: e = np.linalg.eigvalsh(As.toarray()); s.eig = (float(e[0]), float(e[-1]))
        s.eigb = None
        if eig and s.L:                                                # the surface numbers (and q) scaled as one block
            o = min(s.off['A%d' % k][0] for k in range(len(s.regs))); jb = np.flatnonzero(ix >= o); F = As.toarray(); Q = np.linalg.cholesky(F[np.ix_(jb, jb)]); F[jb] = np.linalg.solve(Q, F[jb]); F[:, jb] = np.linalg.solve(Q, F[:, jb].T).T
            e = np.linalg.eigvalsh(F); s.eigb = (float(e[0]), float(e[-1]))
        s.P = float(s.l @ u); return u
