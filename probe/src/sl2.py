"""sl2.py: a small 2-D Stokes model on a square lattice with one polygonal body, written to study
the arithmetic of thin fluid slivers between a nearly lattice-parallel face and a lattice line.

Fields: u = sum_j c_j w phi_j + q V, phi_j biquadratic lattice functions, w a weight that vanishes on both
walls, q a share that is 1 on the body and 0 on the outer box. Energy: strain energy. One set of three rows
per wet cell (test functions 1, x, y in the box of the cell's fluid), written by parts.
Geometry arithmetic is selectable:
  abs  floats, absolute coordinates (lattice origin offset O)
  loc  floats, body vertices moved once (exactly) to an origin on a chosen corner line of each cell
  ex   exact rationals, results rounded once at the end
The linear system is solved in fixed-point integers (no rounding question), and in floats beside it.
"""
import sys, json, math
from fractions import Fraction as Fr
import numpy as np

FB = 384; ONE = 1 << FB

def fsqrt(x, bits=240):
    x = Fr(x); return Fr(math.isqrt((x.numerator << (2 * bits)) // x.denominator), 1 << bits)

def gauss_exact(n, bits=220):
    xs, _ = np.polynomial.legendre.leggauss(n); out = []
    for x0 in xs:
        x = Fr(float(x0))
        for _ in range(5):
            p0, p1 = Fr(1), x
            for k in range(2, n + 1): p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1); x = x - p1 / dp; x = Fr(round(x * (1 << bits)), 1 << bits)
        p0, p1 = Fr(1), x
        for k in range(2, n + 1): p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1); w = 2 / ((1 - x * x) * dp * dp); w = Fr(round(w * (1 << bits)), 1 << bits)
        out.append(((x + 1) / 2, w / 2))
    return out

class Arith:
    def __init__(s, exact, ng, nf):
        s.exact = exact; s.T = Fr if exact else float
        s.sqrt = fsqrt if exact else math.sqrt
        ge = lambda n: gauss_exact(n) if exact else [(float(a), float(b)) for a, b in gauss_exact(n)]
        s.gv = ge(ng); s.gf = ge(nf)

def edges(P): return [(P[k], P[(k + 1) % len(P)]) for k in range(len(P))]

def span(P, axis, v):
    """the polygon's extent along the other axis on the line coord[axis] = v, or None"""
    o = 1 - axis; z = []
    for A, B in edges(P):
        a, b = A[axis] - v, B[axis] - v
        if a == 0: z.append(A[o])
        if (a < 0 and b > 0) or (a > 0 and b < 0): z.append(A[o] + (B[o] - A[o]) * (v - A[axis]) / (B[axis] - A[axis]))
    return (min(z), max(z)) if len(z) >= 2 and max(z) > min(z) else None

def volume(P, bx, ar, rule=0.0, nsub=1):
    """strips in x; returns points [(x, y, W)], extents. rule > 0: the drop rule (merge 1*rule, strip 2*rule, height 1*rule)."""
    x0, x1, y0, y1 = bx; br = [x0, x1]
    for A, B in edges(P):
        if x0 < A[0] < x1: br.append(A[0])
        if A[0] != B[0] and A[1] != B[1]:
            for yy in (y0, y1):
                if (A[1] - yy) * (B[1] - yy) < 0:
                    x = A[0] + (B[0] - A[0]) * (yy - A[1]) / (B[1] - A[1])
                    if x0 < x < x1: br.append(x)
    br = sorted(br)
    if rule > 0:
        b2 = [br[0]]
        for b in br[1:]:
            if b - b2[-1] > rule: b2.append(b)
        br = b2
    if nsub > 1: br = [u + (v - u) * k / nsub for u, v in zip(br[:-1], br[1:]) for k in range(nsub)] + [br[-1]]
    pts = []; ext = None
    for u, v in zip(br[:-1], br[1:]):
        if v - u <= 0 or (rule > 0 and v - u < 2 * rule): continue
        m = (u + v) / 2; lo = hi = None
        for A, B in edges(P):
            if A[0] == B[0]: continue
            if min(A[0], B[0]) <= u and max(A[0], B[0]) >= v:
                f = (lambda x, A=A, B=B: A[1] + (B[1] - A[1]) * (x - A[0]) / (B[0] - A[0]))
                if lo is None: lo = f
                elif f(m) < lo(m): hi = lo; lo = f
                else: hi = f
        iv = []
        cy0 = lambda x: y0
        cy1 = lambda x: y1
        if lo is None or hi is None: iv.append((cy0, cy1))
        else:
            if lo(m) >= y1 or hi(m) <= y0: iv.append((cy0, cy1))
            else:
                if lo(m) > y0: iv.append((cy0, lo))
                if hi(m) < y1: iv.append((hi, cy1))
        for fa, fb in iv:
            if rule > 0 and fb(m) - fa(m) < rule: continue
            for e in (u, v):
                a, b = fa(e), fb(e)
                if b < a: b = a
                ext = [u, v, a, b] if ext is None else [min(ext[0], u), max(ext[1], v), min(ext[2], a), max(ext[3], b)]
            for tx, wx in ar.gv:
                x = u + (v - u) * tx; a = fa(x); H = fb(x) - a
                if H < 0: H = H * 0
                for ty, wy in ar.gv: pts.append((x, a + H * ty, (v - u) * wx * H * wy))
    return pts, ext

def faces(P, bx, ar):
    """wet parts of the four faces: [(x, y, W, axis of the normal, sign)]"""
    x0, x1, y0, y1 = bx; out = []
    for axis, v, sg, (a, b) in ((0, x0, -1, (y0, y1)), (0, x1, 1, (y0, y1)), (1, y0, -1, (x0, x1)), (1, y1, 1, (x0, x1))):
        s = span(P, axis, v); iv = []
        if s is None: iv.append((a, b))
        else:
            lo, hi = s
            if lo >= b or hi <= a: iv.append((a, b))
            else:
                if lo > a: iv.append((a, lo))
                if hi < b: iv.append((hi, b))
        for c, d in iv:
            for t, w in ar.gf:
                z = c + (d - c) * t; out.append(((v, z) if axis == 0 else (z, v)) + ((d - c) * w, axis, sg))
    return out

def walls(P, bx, ar):
    """the body's edges inside the cell: [(x, y, W, nx, ny)], n = outward normal of the FLUID (into the body)"""
    x0, x1, y0, y1 = bx; out = []
    for A, B in edges(P):
        d = (B[0] - A[0], B[1] - A[1]); ln = ar.sqrt(d[0] * d[0] + d[1] * d[1]); br = [ar.T(0), ar.T(1)]
        for ax, vals in ((0, (x0, x1)), (1, (y0, y1))):
            if d[ax] != 0:
                for v in vals:
                    t = (v - A[ax]) / d[ax]
                    if 0 < t < 1: br.append(t)
        br = sorted(br); n = (-d[1] / ln, d[0] / ln)          # polygon counter-clockwise: outward normal is (d_y, -d_x) / ln
        for u, v in zip(br[:-1], br[1:]):
            if v - u <= 0: continue
            m = (u + v) / 2; mx, my = A[0] + d[0] * m, A[1] + d[1] * m
            if not (x0 < mx < x1 and y0 < my < y1): continue
            for t, w in ar.gf:
                s = u + (v - u) * t; out.append((A[0] + d[0] * s, A[1] + d[1] * s, (v - u) * ln * w, n[0], n[1]))
    return out

def dist(P, p, ar):
    """distance to the convex polygon from outside and its gradient"""
    best = None
    for A, B in edges(P):
        d = (B[0] - A[0], B[1] - A[1]); ln = ar.sqrt(d[0] * d[0] + d[1] * d[1]); n = (d[1] / ln, -d[0] / ln)
        s = n[0] * (p[0] - A[0]) + n[1] * (p[1] - A[1])
        if best is None or s > best[0]: best = (s, n, A, B, d, ln)
    s, n, A, B, d, ln = best; t = ((p[0] - A[0]) * d[0] + (p[1] - A[1]) * d[1]) / (ln * ln)
    if 0 <= t <= 1: return (s if s > 0 else s * 0), n
    V = A if t < 0 else B; e = (p[0] - V[0], p[1] - V[1]); r = ar.sqrt(e[0] * e[0] + e[1] * e[1])
    if r == 0: return r, n
    return r, (e[0] / r, e[1] / r)

def dy(v, bits=400):
    v = Fr(v); return Fr((v.numerator << bits) // v.denominator, 1 << bits)

def rows_exact(VX, FX, WX, lx, ly, comp):
    """the three rows of a cell and the lift's data, summed in rational arithmetic and rounded once"""
    VX, FX, WX = [[[Fr(x) for x in e] for e in Z] for Z in (VX, FX, WX)]; lx, ly = Fr(lx), Fr(ly)
    def fld(e):
        tx, sx, ty, sy, s0, _, _, s1 = e[:8]; w = dy(s0 * s1 / (s0 * s1 + s0 + s1)); q = dy(s1 / (s0 + s1))
        a = (sx * (sx - tx), 4 * tx * sx, tx * (tx - sx)); b = (sy * (sy - ty), 4 * ty * sy, ty * (ty - sy))
        return w, (q if not comp else q - 1), [dy(b[j] * a[i]) for j in range(3) for i in range(3)]
    sw = sum(e[12] for e in VX); mean = [0, dy(sum(e[12] * e[10] for e in VX) / sw), dy(sum(e[12] * e[11] for e in VX) / sw)]; l = (None, lx, ly)
    R = [[Fr(0)] * 18 for _ in range(3)]; gl = [Fr(0)] * 3; fv = [fld(e) for e in VX]; ff = [fld(e) for e in FX]
    for k in range(3):
        acc = Fr(0)
        for e, (w, lf, ph) in zip(FX, ff):
            qk = 1 if k == 0 else e[9 + k] - mean[k]; c = dy(qk * e[12] * e[14]); ax = int(e[13]); cw = dy(c * w)
            for j in range(9): R[k][2 * j + ax] += cw * ph[j]
            if ax == 1: acc += c * lf
        if k > 0:
            for e, (w, lf, ph) in zip(VX, fv):
                cw = dy(e[12] * w / l[k])
                for j in range(9): R[k][2 * j + k - 1] -= cw * ph[j]
                if k == 2: acc -= dy(e[12] / l[k]) * lf
        if not comp:
            for e in WX: acc += (1 if k == 0 else e[9 + k] - mean[k]) * e[12] * e[14]
        gl[k] = -acc
    return np.array([[float(v) for v in r] for r in R]), np.array([float(v) for v in gl])

def shape(t, s):
    return np.array([s * (s - t), 4 * t * s, t * (t - s)]), np.array([t - 3 * s, 4 * (s - t), 3 * t - s])

class Model:
    def __init__(m, N, Pabs, O, mode, org='low', rule=0.0, ng=5, nf=5, lift='q', plant=None, nsub=1, rowform='parts', rex=False):
        """Pabs: body vertices as floats in absolute coordinates (counter-clockwise). O: integer origin offset.
        mode abs | loc | ex; org: which corner line of a cell is the origin in loc/ex ('low' or 'top' in y).
        lift: 'q' rows of q V with the wall term; 'c' rows of -(1 - q) V in cells that hold a wall of the body.
        plant: (cell i, cell j, eps, seed): volume weights of that cell times 1 + eps * uniform(-1/2, 1/2), one draw a column."""
        m.N = N; m.O = O; m.mode = mode; ar = m.ar = Arith(mode == 'ex', ng, nf); T = ar.T
        nn = 2 * N + 1; m.nn = nn; nu = 2 * nn * nn; Kd = np.zeros(nu); m.cells = []; cl = []; m.rowform = rowform; m.rex = bool(rex)
        for i in range(N):
            for j in range(N):
                if mode == 'abs': fx, fy = 0, 0
                else: fx, fy = i + O, (j + O if org == 'low' else j + 1 + O)
                P = [(T(a) - fx, T(b) - fy) for a, b in Pabs] if mode == 'ex' else [(a - fx, b - fy) for a, b in Pabs]
                bx = (T(i + O - fx), T(i + 1 + O - fx), T(j + O - fy), T(j + 1 + O - fy))
                vp, ext = volume(P, bx, ar, rule, nsub)
                if not vp or ext is None: continue
                ax, lx, ay, ly = ext[0], ext[1] - ext[0], ext[2], ext[3] - ext[2]
                def ev(p):
                    x, y = p[0], p[1]; tx, sx, ty, sy = x - bx[0], bx[1] - x, y - bx[2], bx[3] - y
                    s0, n = dist(P, (x, y), ar); X, Y = x + fx - O, y + fy - O      # lattice coordinates in [0, N]
                    s1 = 4 * X * (N - X) * Y * (N - Y) / N ** 3; g1 = (4 * (N - 2 * X) * Y * (N - Y) / N ** 3, 4 * X * (N - X) * (N - 2 * Y) / N ** 3)
                    return [tx, sx, ty, sy, s0, n[0], n[1], s1, g1[0], g1[1], (x - ax) / lx, (y - ay) / ly]
                fl = lambda L: [float(v) for v in L]
                VX = [ev(p) + [p[2]] for p in vp]; V = np.array([fl(e) for e in VX])
                fp = faces(P, bx, ar); FX = [ev(p) + [p[2], p[3], p[4]] for p in fp]; F = np.array([fl(e) for e in FX]) if fp else np.zeros((0, 15))
                wp = walls(P, bx, ar); WX = [ev(p) + [p[2], p[3], p[4]] for p in wp]; W = np.array([fl(e) for e in WX]) if wp else np.zeros((0, 15))
                m.exact_rows = getattr(m, 'exact_rows', {})
                if m.rex: m.exact_rows[i, j] = rows_exact(VX, FX, WX, lx, ly, lift == 'c' and len(wp) > 0)
                if plant and (i, j) == tuple(plant[:2]):
                    rng = np.random.default_rng(plant[3]); u, k = np.unique(V[:, 0], return_inverse=True); V[:, 12] *= 1 + plant[2] * rng.uniform(-.5, .5, len(u))[k]
                cl.append((i, j, V, F, W, float(lx), float(ly), len(wp) > 0))
        m.geo = cl; m.lift = lift; m.assemble()

    def fields(m, A):
        s0, n, s1, g1 = A[:, 4], A[:, 5:7], A[:, 7], A[:, 8:10]; den = s0 * s1 + s0 + s1
        w = s0 * s1 / den; dw = (s1[:, None] ** 2 * n + s0[:, None] ** 2 * g1) / den[:, None] ** 2
        q = s1 / (s0 + s1); dq = (s0[:, None] * g1 - s1[:, None] * n) / (s0 + s1)[:, None] ** 2
        ph = np.empty((len(A), 9)); dph = np.empty((len(A), 9, 2))
        for r in range(len(A)):
            a, da = shape(A[r, 0], A[r, 1]); b, db = shape(A[r, 2], A[r, 3])
            ph[r] = np.outer(b, a).ravel(); dph[r, :, 0] = np.outer(b, da).ravel(); dph[r, :, 1] = np.outer(db, a).ravel()
        return w, dw, q, dq, ph, dph

    def assemble(m):
        nn = m.nn; m.D = []; m.rows = []; m.info = []
        for (i, j, V, F, W, lx, ly, haswall) in m.geo:
            idx = np.array([[2 * ((2 * j + b) * nn + 2 * i + a) + c for c in (0, 1)] for b in range(3) for a in range(3)])  # [9, 2]
            w, dw, q, dq, ph, dph = m.fields(V); Wt = V[:, 12]; sq = np.sqrt(Wt); npt = len(V)
            g = dw[:, None, :] * ph[:, :, None] + w[:, None, None] * dph            # grad of w phi_k
            D = np.zeros((3 * npt, 18)); r2 = math.sqrt(2.)
            D[0::3, 0::2] = r2 * g[:, :, 0] * sq[:, None]; D[1::3, 1::2] = r2 * g[:, :, 1] * sq[:, None]
            D[2::3, 0::2] = g[:, :, 1] * sq[:, None]; D[2::3, 1::2] = g[:, :, 0] * sq[:, None]
            dL = np.zeros(3 * npt); dL[1::3] = r2 * dq[:, 1] * sq; dL[2::3] = dq[:, 0] * sq      # lift q e_y
            m.D.append((idx.ravel(), D, dL))
            tq = [np.ones(npt), V[:, 10], V[:, 11]]; mean = [0., Wt @ V[:, 10] / Wt.sum(), Wt @ V[:, 11] / Wt.sum()]; l = (None, lx, ly)
            wF, _, qF, _, phF, _ = m.fields(F)
            R = np.zeros((3, 18)); gl = np.zeros(3); terms = {}
            comp = m.lift == 'c' and haswall
            for k in range(3):
                # functions: faces, then volume
                if len(F):
                    qk = np.ones(len(F)) if k == 0 else F[:, 9 + k] - mean[k]
                    for ax in (0, 1):
                        s = F[:, 13] == ax
                        R[k, ax::2] += ((qk * F[:, 12] * F[:, 14] * wF)[s, None] * phF[s]).sum(0)
                    s = F[:, 13] == 1; lf = (qF if not comp else -(1 - qF))
                    fc = float((qk * F[:, 12] * F[:, 14] * lf)[s].sum())
                else: fc = 0.
                vol = 0.; wl = 0.
                if k > 0:
                    R[k, (k - 1)::2] -= ((Wt * w)[:, None] * ph).sum(0) / l[k]
                    if k == 2: vol = -float((Wt * (q if not comp else -(1 - q))).sum()) / l[k]
                if len(W) and not comp:
                    qk = np.ones(len(W)) if k == 0 else W[:, 9 + k] - mean[k]; wl = float((qk * W[:, 12] * W[:, 14]).sum())
                if m.rowform == 'vol' and k > 0:
                    qv = tq[k] - mean[k]; R[k] = 0.
                    for ax in (0, 1): R[k, ax::2] = ((Wt * qv)[:, None] * g[:, :, ax]).sum(0)
                    fc = float((Wt * qv * dq[:, 1]).sum()); vol = wl = 0.
                gl[k] = -(fc + vol + wl); terms[k] = (fc, wl, vol)
            if m.rex: R, gl = m.exact_rows[i, j]
            m.rows.append((idx.ravel(), R, gl)); m.info.append(dict(i=i, j=j, area=float(Wt.sum()), lx=lx, ly=ly, terms=terms, haswall=haswall))

    def solve(m, exact=True):
        nu = 2 * m.nn ** 2; Kd = np.zeros(nu)
        for idx, D, dL in m.D: np.add.at(Kd, idx, (D ** 2).sum(0))
        act = np.flatnonzero(Kd > 0); pos = -np.ones(nu, int); pos[act] = np.arange(len(act)); n = len(act)
        ex = np.round(-0.5 * np.log2(Kd[act])).astype(int); S = np.ldexp(1.0, ex)               # power-of-two column scale
        rows = []
        for c, (idx, R, gl) in enumerate(m.rows):
            for k in range(3):
                if c == 0 and k == 0: continue
                p = pos[idx]; ok = p >= 0; r = np.zeros(n); np.add.at(r, p[ok], R[k, ok]); r *= S; nr = np.linalg.norm(r)
                if nr == 0: continue
                e = int(np.round(-np.log2(nr))); rows.append((np.ldexp(r, e), math.ldexp(gl[k], e)))
        mm = len(rows); B = np.array([r for r, _ in rows]); g = np.array([q for _, q in rows]); m.n, m.m = n, mm
        if not exact:
            K = np.zeros((n, n)); f = np.zeros(n); aLL = 0.
            for idx, D, dL in m.D:
                p = pos[idx]; ok = p >= 0; Ds = D[:, ok] * S[p[ok]]; K[np.ix_(p[ok], p[ok])] += Ds.T @ Ds; f[p[ok]] += Ds.T @ dL; aLL += dL @ dL
            A = np.block([[K, B.T], [B, np.zeros((mm, mm))]]); x = np.linalg.solve(A, np.r_[-f, g]); return aLL + f @ x[:n] - g @ x[n:]
        tofix = np.frompyfunc(lambda x: int(math.ldexp(x, FB)), 1, 1)
        A = np.zeros((n + mm, n + mm), object); A[:] = 0; f = np.zeros(n, object); f[:] = 0; aLL = 0
        for idx, D, dL in m.D:
            p = pos[idx]; ok = p >= 0; Df = tofix(D[:, ok] * S[p[ok]]); dLf = tofix(dL)
            Kc = Df.T.dot(Df); fc = Df.T.dot(dLf); pp = p[ok]
            for a in range(len(pp)):
                A[pp[a], pp] += Kc[a] // ONE; f[pp[a]] += fc[a] // ONE
            aLL += int(dLf.dot(dLf)) // ONE
        Bf = tofix(B); A[n:, :n] = Bf; A[:n, n:] = Bf.T; rhs = np.concatenate([-f, tofix(g)]); x = fixsolve(A, rhs)
        E = aLL + (int(f.dot(x[:n])) - int(tofix(g).dot(x[n:]))) // ONE
        return float(Fr(E, ONE))

def fixsolve(A, b):
    n = len(b); A = A.copy(); b = b.copy()
    for k in range(n):
        col = A[k:, k]; p = k + max(range(n - k), key=lambda r: abs(col[r]))
        if A[p, k] == 0: raise ZeroDivisionError('singular at %d of %d' % (k, n))
        if p != k: A[[k, p]] = A[[p, k]]; b[[k, p]] = b[[p, k]]
        piv = A[k, k]; rws = np.flatnonzero(A[k + 1:, k] != 0) + k + 1
        if len(rws) == 0: continue
        cols = np.flatnonzero(A[k, k + 1:] != 0) + k + 1
        mlt = (A[rws, k] * ONE) // piv
        if len(cols): A[np.ix_(rws, cols)] -= np.multiply.outer(mlt, A[k, cols]) // ONE
        b[rws] -= (mlt * b[k]) // ONE; A[rws, k] = 0
    x = np.zeros(n, object)
    for k in range(n - 1, -1, -1):
        s = b[k] - (int(A[k, k + 1:].dot(x[k + 1:])) // ONE if k < n - 1 else 0); x[k] = (s * ONE) // A[k, k]
    return x

def body(N, O, Y, dl, dr, xl=Fr(6, 5), xr=Fr(24, 5), yb=Fr(12, 5)):
    """trapezoid: bottom at yb, sides at xl, xr, top from (xl, Y - dl) to (xr, Y - dr); floats in absolute coordinates"""
    return [(float(x + O), float(y + O)) for x, y in ((xl, yb), (xr, yb), (xr, Fr(Y) - Fr(dr)), (xl, Fr(Y) - Fr(dl)))]

def case(spec):
    """spec: dict(N, L, Y, delta, tilt, mode, org, rule, lift, plant, xc). delta, tilt as strings; depth L -> O = Y (2^L - 1)."""
    N = spec.get('N', 6); Y = spec.get('Y', 4); L = spec.get('L', 0); O = spec.get('O', Y * (2 ** L - 1))
    d, th = Fr(spec['delta']), Fr(spec['tilt']); xc = Fr(spec.get('xc', '3'))
    xl, xr = Fr(spec.get('xl', '6/5')), Fr(spec.get('xr', '24/5')); dl, dr = d + th * (xc - xl), d - th * (xr - xc)
    if 'dl' in spec: dl, dr = Fr(spec['dl']), Fr(spec['dr'])
    P = body(N, O, Y, dl, dr, xl, xr)
    return Model(N, P, O, spec.get('mode', 'abs'), spec.get('org', 'top'), float(spec.get('rule', 0.)), ng=spec.get('ng', 5), nf=spec.get('nf', 5), lift=spec.get('lift', 'q'), plant=spec.get('plant'), nsub=spec.get('nsub', 1), rowform=spec.get('rowform', 'parts'), rex=spec.get('rex', 0))

def marks(m, Y=4):
    """thin-direction row of the lift in the cells under the line: |total| / |volume term|, and thickness"""
    out = []
    for c in m.info:
        if c['j'] == Y - 1 and c['ly'] < 1e-3:
            fc, wl, vol = c['terms'][2]; out.append(dict(i=c['i'], ly=c['ly'], area=c['area'], rel=abs(fc + wl + vol) / max(abs(vol), 1e-300), fc=fc, wl=wl, vol=vol))
    return out

def run(out, specs):
    for spec in specs:
        m = case(spec); mk = marks(m, spec.get('Y', 4)); r = dict(spec=spec, marks=mk)
        try: r['drag'] = m.solve(True)
        except ZeroDivisionError as e: r['drag'] = None; r['err'] = str(e)
        if spec.get('fl', 1):
            try: r['drag_float'] = float(m.solve(False))
            except Exception as e: r['drag_float'] = None
        r['n'] = m.n; r['m'] = m.m; open(out, 'a').write(json.dumps(r) + '\n')
        print(spec.get('name', ''), spec.get('mode'), 'nf', spec.get('nf', 5), 'rule', spec.get('rule', 0), 'lift', spec.get('lift', 'q'), 'org', spec.get('org', 'top'), 'rex', spec.get('rex', 0), spec.get('rowform', 'parts'), 'nsub', spec.get('nsub', 1), 'O', spec.get('O'), 'delta', spec['delta'], 'tilt', spec['tilt'], 'L', spec.get('L', 0), 'drag %r float %r' % (r['drag'], r.get('drag_float')), 'rel', ['%.1e' % q['rel'] for q in mk], 'ly', ['%.2e' % q['ly'] for q in mk], flush=True)

if __name__ == '__main__':
    run(sys.argv[1], [json.loads(a) for a in sys.argv[2:]])
