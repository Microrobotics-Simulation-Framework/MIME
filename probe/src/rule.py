"""rule.py: one film rule, read at the point. Slow flow (and one step from rest) of two rigid bodies in a closed room, as a stream function.
psi = wA (motion of A + functions of A) + wB (motion of B + functions of B) + wR room functions + slope terms; wA + wB + wR = 1.
wA = fA (1 - fB h(tA)), tA = DA/(DA + DB), h the cubic step, f the fade of a body's layer. One energy, one symmetric matrix."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from taylor import T, H3, H5, poly
from shapes import Disc, Box, Star, bspl, tens, bis, gauss
from tri import Tri
import os
PCUT = float(os.environ.get('PCUT', 0)); NG = int(os.environ.get('NG', 5)); FINE = os.environ.get('FINE', '1') == '1'; UNSPLIT = float(os.environ.get('UNSPLIT', 0))
ROOM = tuple(map(float, os.environ.get('ROOM', '-2,2,-1.75,3.75').split(','))); HR = float(os.environ.get('HR', .25))      # room, its cell at level 0
THICK = float(os.environ.get('THICK', 0)); FADE = (.3 * THICK, THICK) if THICK else (.10, .34); MEAS = (.88 * THICK, 1.32 * THICK) if THICK else (.30, .45); LAY = 1.32 * THICK if THICK else .45
class Room:
    def __init__(s, lev):
        def ax(a, b): n = int(round((b - a) / HR)); k = np.linspace(a, b, n + 1); return bis(np.sort(np.r_[k, a + .03, a + .1, b - .03, b - .1]), lev)
        s.x = ax(*ROOM[:2]); s.y = ax(*ROOM[2:]); p = lambda k: np.r_[[k[0]] * 3, k, [k[-1]] * 3]
        s.tx = p(s.x); s.ty = p(s.y); s.nx = len(s.tx) - 8; s.ny = len(s.ty) - 8; s.n = s.nx * s.ny
    def funcs(s, X):
        i, N, N1, N2 = bspl(s.tx, X[:, 0]); j, M, M1, M2 = bspl(s.ty, X[:, 1]); one = np.ones(len(X)); z = 0 * one
        V = tens(N, (N1, N2), M, (M1, M2), (one, z), (z, one), (z, z, z), (z, z, z))
        I = i[:, None] + np.arange(4) - 2; J = j[:, None] + np.arange(4) - 2; ok = ((I >= 0) & (I < s.nx))[:, :, None] & ((J >= 0) & (J < s.ny))[:, None, :]
        return np.where(ok, I[:, :, None] * s.ny + J[:, None, :], -1).reshape(len(X), 16), V
    def points(s, ng):
        x, wx = gauss(s.x, ng); y, wy = gauss(s.y, ng); X, Y = np.meshgrid(x, y, indexing='ij'); return np.stack([X.ravel(), Y.ravel()], 1), np.outer(wx, wy).ravel()

def radial(b, o, F, N, ng, L, cut, upto=None):
    """points on each normal: breaks at b's own cells, at the partner's skin and near it; panels inside the partner dropped."""
    n = len(F); B = [np.tile(b.knots(), (n, 1)), np.full((n, 1), L)]
    if upto is not None: B.append(np.minimum(upto, L)[:, None])
    if o is not None:
        v = o.c - F; m = (v * N).sum(1); q = m * m - (v * v).sum(1) + o.R**2; hit = (q > 0) & (m > 0); S = np.sqrt(np.maximum(q, 0))
        d1 = np.where(hit, m - S, m); d2 = np.where(hit, m + S, m); off = (o.hmin / 2) * 2.0**np.arange(0, 16); off = off[off < L]
        B += [d1[:, None], d2[:, None], d1[:, None] - off, d2[:, None] + off]
    B = np.sort(np.clip(np.concatenate(B, 1), 0, L), 1); l = np.diff(B, axis=1); mid = (B[:, 1:] + B[:, :-1]) / 2
    ok = l > 1e-12
    if upto is not None: ok &= mid < upto[:, None]
    if cut and o is not None: ok &= ~(hit[:, None] & (mid > d1[:, None]) & (mid < d2[:, None]))
    r, p = np.nonzero(ok); x, w = np.polynomial.legendre.leggauss(ng)
    d = B[r, p][:, None] + l[r, p][:, None] * (x + 1) / 2; return np.repeat(r, ng), d.ravel(), (l[r, p][:, None] * w / 2).ravel()

def body_points(b, o, hmax, ng):
    L = max(.66, 1.45 * LAY) if isinstance(b, (Box, Star)) else b.L
    F, N, w, kap = b.rays(o, hmax, ng); r, d, wd = radial(b, o, F, N, ng, L, True, getattr(b, 'upto', None)); fan = np.isinf(kap[r])
    jac = np.where(fan, d, 1 + np.where(fan, 0, kap[r]) * d); return F[r] + d[:, None] * N[r], w[r] * wd * jac

def fade(D, lim): return 1 - H5((D - lim[0]) * (1 / (lim[1] - lim[0])))

class Pair:
    def __init__(s, A, B, lev, slope=True, step='cubic', own=(1, 1), ng=8, ngs=None, swap=False, thin=1.0):
        s.A, s.B, s.R = A, B, Room(lev); s.slope = slope; s.step = step; s.lev = lev; s.off = (0, A.n, A.n + B.n); s.n = A.n + B.n + s.R.n
        hm = .2 / 2**lev; P = []
        first, second = (A, B) if swap else (B, A)                   # whose normals carry the film's sums
        s.m1, s.m2 = first, second
        ngs = ngs or (ng, ng, max(2, ng - 3))
        X, w = first.points(second, NG, FINE) if isinstance(first, Tri) else body_points(first, second if isinstance(second, Disc) else None, hm / thin, ngs[0]); P.append((X, w, 0))
        X, w = body_points(second, None, hm, ngs[1]); P.append((X, w, 1))
        X, w = s.R.points(ngs[2]); P.append((X, w, 2))
        s.K = [0, 0]; s.npts = 0; s.area = 0
        for X, w, kind in P:
            o = ~(A.inside(X) | B.inside(X)) & (X[:, 0] > ROOM[0]) & (X[:, 0] < ROOM[1]) & (X[:, 1] > ROOM[2]) & (X[:, 1] < ROOM[3]); X, w = X[o], w[o]
            for c in range(0, len(X), 20000): s.add(X[c:c + 20000], w[c:c + 20000], kind)
        if UNSPLIT:                                                  # control: the three pieces of a triangle held to one cubic
            i, j, v, m = B.onepiece(); e = sp.csr_matrix((v, (i, j + s.off[1])), shape=(m, s.n + 8)); s.K0 = [s.K[0]]; s.K[0] = s.K[0] + UNSPLIT * (e.T @ e)
    def fields(s, X):
        x, y = T.xy(X); A, B = s.A, s.B; DA, DB = A.dist(x, y), B.dist(x, y); g = DA + DB; t = DA * g.inv()
        h = H3(t) if s.step == 'cubic' else (H5(t) if s.step == 'quintic' else t)
        fA, fB = fade(DA, FADE), fade(DB, FADE); wA = fA - fA * fB * h; wB = fB - fA * fB * (1 - h); wR = (1 - fA) * (1 - fB)
        k = fA * fB * (t * (1 - t)) * (t * (1 - t)) * g * (-2.); lf = []
        for b, D, w in ((A, DA, wA), (B, DB, wB)):
            X1, Y1 = x - b.c[0], y - b.c[1]; l = [Y1, -X1, (X1 * X1 + Y1 * Y1) * (-.5)]
            sl_ = [D.dy(), -D.dx(), -(X1 * D.dx() + Y1 * D.dy())]
            lf += [(w * a + k * q if s.slope else w * a) for a, q in zip(l, sl_)] + [w]
        return DA, DB, wA.d2(), wB.d2(), wR.d2(), [q.d2() for q in lf]
    def rows(s, X):
        """value and slopes of every function at X: index (n, 56), values (6, n, 56)."""
        DA, DB, wA, wB, wR, lf = s.fields(X); I, V = [], []
        for w, b, off in ((wA, s.A, s.off[0]), (wB, s.B, s.off[1]), (wR, s.R, s.off[2])):
            m = np.nonzero(np.abs(w).max(0) > 0)[0]; K = np.full((len(X), 16), -1); P = np.zeros((6, len(X), 16))
            if len(m):
                k, v = b.funcs(X[m]); u = w[:, m, None]; q = np.stack([u[0] * v[0], u[0] * v[1] + u[1] * v[0], u[0] * v[2] + u[2] * v[0],
                    u[0] * v[3] + 2 * u[1] * v[1] + u[3] * v[0], u[0] * v[4] + u[1] * v[2] + u[2] * v[1] + u[4] * v[0], u[0] * v[5] + 2 * u[2] * v[2] + u[5] * v[0]])
                K[m] = np.where(k >= 0, k + off, -1); P[:, m] = np.where(k >= 0, q, 0)
            I.append(K); V.append(P)
        I.append(np.tile(s.n + np.arange(8), (len(X), 1))); V.append(np.stack(lf, 2)); return DA, DB, np.concatenate(I, 1), np.concatenate(V, 2)
    def add(s, X, w, kind):
        DA, DB, I, V = s.rows(X)
        f1, f2 = [H5((D - MEAS[0]) * (1 / (MEAS[1] - MEAS[0]))).c[0] for D in ((DB, DA) if s.m1 is s.B else (DA, DB))]     # 0 near the body
        w = w * [1 - f1, f1 * (1 - f2), f1 * f2][kind]; k = w > 0; I = I[k]; V = V[:, k]; w = w[k]; n = len(w); s.npts += n; s.area += w.sum()
        if not n: return
        r, c = np.nonzero(I >= 0); N = s.n + 8; col = I[r, c]; E = lambda q: sp.csr_matrix((q[r, c], (r, col)), shape=(n, N)); W = sp.diags(w)
        for m, qs in ((0, (V[3] - V[5], 2 * V[4])), (1, (V[1], V[2]))):
            for q in qs: e = E(q); s.K[m] = s.K[m] + e.T @ (W @ e)
    def solve(s, a=0.0, cond=False, cg=False, own=(1, 1)):
        K = (s.K[0] + a * s.K[1]).tocsc(); d = K.diagonal(); free = np.r_[np.arange(s.n), s.n + 3, s.n + 7]
        if not own[0]: free = free[(free >= s.off[1])]
        if not own[1]: free = free[(free < s.off[1]) | (free >= s.off[2])]
        d0 = (s.K0[0] + a * s.K[1]).diagonal() if UNSPLIT else d; free = free[d0[free] > 1e-14 * np.median(d0[free])]
        if PCUT and isinstance(s.B, Tri): k = s.K[0].diagonal()[s.off[1]:s.off[2]] < PCUT * s.B.alone; free = np.setdiff1d(free, s.off[1] + np.nonzero(k)[0])     # by place: hidden behind the partner
        mo = s.n + np.array([0, 1, 2, 4, 5, 6]); q = 1 / np.sqrt(d[free])
        Kf = K[free][:, free].multiply(q[:, None]).multiply(q[None, :]).tocsc(); F = -(K[free][:, mo].toarray() * q[:, None])
        lu = sl.splu(Kf, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.0); c = lu.solve(F); c += lu.solve(F - Kf @ c)
        # energy of the whole field: right to second order in any solver error
        U = np.zeros((s.n + 8, 6)); U[free] = c * q[:, None]; U[mo, range(6)] = 1; R = U.T @ (K @ U); o = dict(R=(R + R.T) / 2, n=len(free), npts=s.npts, area=s.area, res=abs(Kf @ c - F).max(), U=U)
        if cond: e = np.linalg.eigvalsh(Kf.toarray()); o['cond'] = e[-1] / max(e[0], 1e-300); o['emin'] = e[0]; o['small'] = int((e < 1e-8 * e[-1]).sum())
        if cg:
            it = [0]; F1 = F @ np.array([0, 0, 0, 1., 1., 1.])
            def cb(_): it[0] += 1
            sl.cg(Kf, F1, rtol=1e-8, maxiter=20000, callback=cb); o['cg'] = it[0]
        return o
def scene(name, gap, dx=0.0, lev=1, true=False):
    """disc A of radius 1 at the origin. B: 'd0.05' a disc; 'b0.5x0.5@0.785' a box, half sides and angle. Its lowest point is at (dx, 1 + gap)."""
    A = Disc([0, 0], 1.0, lev, 48, .1, L=LAY)
    if name[0] == 'd' and 'r' in name: r, t = map(float, name[1:].split('r')); return A, Disc([(1 + gap + r) * np.sin(t) + dx * np.cos(t), (1 + gap + r) * np.cos(t) - dx * np.sin(t)], r, lev, 16, .2, L=LAY)      # the pair turned by t
    if name[0] == 'd': r = float(name[1:]); return A, Disc([dx, 1 + gap + r], r, lev, 48 if r > .5 else 16, .2, L=LAY)
    if name[0] == 'p': from polys import outline; return A, Tri(*outline(name, gap, dx), outline(name, 1., 0.), lev, true=true)
    s, t = name[1:].split('@'); a, b = map(float, s.split('x')); t = float(t); c, n = np.cos(t), np.sin(t)
    x = a * c - b * n if 0 < t < 1.57 else 0.0; y = a * abs(n) + b * abs(c)              # lowest corner under the centre by (-x, -y) for 0 < t < pi/2
    return A, Box([dx + x, 1 + gap + y], a, b, lev, t, true=true)
def show(R):
    """approach, slide and turn of B with A held; then the same for A with B held."""
    return R[[4, 3, 5, 1, 0, 2], [4, 3, 5, 1, 0, 2]]
if __name__ == '__main__':
    import sys, time
    name, gap, lev = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); t = time.time(); np.set_printoptions(precision=6, linewidth=160)
    p = Pair(*scene(name, gap, lev=lev), lev); print('assembled', time.time() - t, p.npts, 'area', p.area)
    for a in (0., 1280.): o = p.solve(a, cond=p.n < 5000, cg=True); print(a, o['n'], show(o['R']), 'res %.1e' % o['res'], {k: o[k] for k in ('cond', 'cg', 'small') if k in o}, time.time() - t, flush=True)
