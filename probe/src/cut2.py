"""2-D Stokes and Navier-Stokes beside thin slots. Boxes in the unit box.
FE: fitted Q2 / discontinuous P1 on a graded tensor grid (reference).  Cut: weight x Q2 on a coarse lattice, volume rows (1, x, y) for each connected bit,
node unknowns by connected fluid; all integrals on the reference's own graded grid, so both fields live at the same points."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla


def gl(n):
    x, w = np.polynomial.legendre.leggauss(n); return .5 * (x + 1), .5 * w


def q2(s): return np.stack([(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)], -1), np.stack([4 * s - 3, 4 - 8 * s, 4 * s - 1], -1)


def graded(marks, others, hmax, hmin, r):
    """lines through all marks and others, graded geometrically away from the marks"""
    fix = np.unique(np.round(np.r_[0., 1., marks, others], 15)); fix = fix[np.r_[True, np.diff(fix) > 1e-13]]; M = np.array(sorted(marks)); size = lambda x: np.minimum(hmax, hmin + (r - 1) * np.abs(M - x).min()); out = [0.]
    for a, b in zip(fix[:-1], fix[1:]):
        L = b - a; p = [a]
        while p[-1] < b - 1e-15:                       # step by the size at the far end or the near one, the smaller
            x = p[-1]; d = size(x); d = min(d, size(min(x + d, b))) if True else d; p.append(x + d)
        p = np.array(p); p = a + (p - a) * L / (p[-1] - a); out += p[1:-1].tolist() + [b]
    return np.array(out)


class Scene:
    """boxes: (x0, x1, y0, y1); mov: index of the moving one or None; src: rows (x0,x1,y0,y1,strength of div)"""
    def __init__(s, boxes, N, mov=0, src=(), hmin=1e-4, hmax=.04, r=1.6, xs=None, ys=None, nq=4, kind='int', H=None, meas=None):
        s.boxes, s.mov, s.src = boxes, mov, src; s.LX = np.linspace(0, 1, N + 1) if xs is None else np.asarray(xs); s.LY = np.linspace(0, 1, N + 1) if ys is None else np.asarray(ys); s.N = N; s.H = 1 / N if H is None else H; s.meas = np.linspace(0, 1, (meas or N) + 1); s.kind = kind
        bx = [b for q in boxes for b in q[:2] if 0 < b < 1]; by = [b for q in boxes for b in q[2:] if 0 < b < 1]; s.nq = nq
        s.gx = graded([0., 1.] + bx, np.r_[s.LX, s.meas, [z for q in src for z in q[:2]]], hmax, hmin, r); s.gy = graded([0., 1.] + by, np.r_[s.LY, s.meas, [z for q in src for z in q[2:4]]], hmax, hmin, r)
        cx, cy = .5 * (s.gx[1:] + s.gx[:-1]), .5 * (s.gy[1:] + s.gy[:-1]); wet = np.ones((len(cx), len(cy)), bool)
        for a, b, c, d in boxes: wet &= ~((cx > a)[:, None] & (cx < b)[:, None] & (cy > c) & (cy < d))
        s.wet = wet; s.I, s.J = np.nonzero(wet); s.ne = len(s.I); x, w = gl(nq); s.t = x
        dx, dy = np.diff(s.gx)[s.I], np.diff(s.gy)[s.J]; s.dx, s.dy = dx, dy
        s.X = (s.gx[s.I][:, None] + dx[:, None] * np.repeat(x, nq)); s.Y = (s.gy[s.J][:, None] + dy[:, None] * np.tile(x, nq)); s.W = (dx * dy)[:, None] * np.outer(w, w).ravel()
        s.g = np.zeros(s.X.shape)
        for a, b, c, d, v in src: s.g += v * ((s.X > a) & (s.X < b) & (s.Y > c) & (s.Y < d))
        s.lc = np.stack([np.searchsorted(s.LX, cx[s.I]) - 1, np.searchsorted(s.LY, cy[s.J]) - 1], 1)          # lattice cell of a fine cell
        s.mc = np.stack([np.searchsorted(s.meas, cx[s.I]) - 1, np.searchsorted(s.meas, cy[s.J]) - 1], 1)

    def body(s, X, Y):
        """velocity of the moving box: 1 along y"""
        return np.zeros_like(X), np.ones_like(X)


class Field:
    """values, gradients at the points of a scene; u (2, ne, q), du[c][d]"""
    def __init__(s, sc, u, du): s.sc, s.u, s.du = sc, u, du


class FE:
    def __init__(s, sc):
        s.sc = sc; nx, ny = 2 * len(sc.gx) - 1, 2 * len(sc.gy) - 1; id_ = lambda i, j: i * ny + j
        a, da = q2(sc.t); n = sc.nq; f = np.einsum('ai,bj->abij', a, a).reshape(n * n, 9); fx = np.einsum('ai,bj->abij', da, a).reshape(n * n, 9); fy = np.einsum('ai,bj->abij', a, da).reshape(n * n, 9); s.f, s.fx, s.fy = f, fx, fy
        s.dof = np.stack([id_(2 * sc.I + i, 2 * sc.J + j) for i in range(3) for j in range(3)], 1); s.nn = nx * ny
        bd = np.ones((nx, ny), int) * -1                                           # -1 free, 0 fixed, 1 moving
        bd[[0, -1]] = 0; bd[:, [0, -1]] = 0; X = np.zeros(nx); X[::2] = sc.gx; X[1::2] = .5 * (sc.gx[1:] + sc.gx[:-1]); Y = np.zeros(ny); Y[::2] = sc.gy; Y[1::2] = .5 * (sc.gy[1:] + sc.gy[:-1]); s.X, s.Y = X, Y
        for k, (p, q, r, t) in enumerate(sc.boxes): m = np.ix_((X >= p - 1e-14) & (X <= q + 1e-14), (Y >= r - 1e-14) & (Y <= t + 1e-14)); bd[m] = 1 if k == sc.mov else 0
        use = np.zeros(s.nn, bool); use[s.dof.ravel()] = True; s.free = np.flatnonzero(use & (bd.ravel() < 0)); s.m = np.flatnonzero(use & (bd.ravel() == 1)); s.assemble()

    def assemble(s):
        sc = s.sc; w = np.outer(gl(sc.nq)[1], gl(sc.nq)[1]).ravel(); dx, dy = sc.dx, sc.dy; f, fx, fy = s.f, s.fx, s.fy; ax = np.einsum('q,qi,qj->ij', w, fx, fx); ay = np.einsum('q,qi,qj->ij', w, fy, fy); xy = np.einsum('q,qi,qj->ij', w, fx, fy)
        s.ii = np.repeat(s.dof[:, :, None], 9, 2).ravel(); s.jj = np.repeat(s.dof[:, None, :], 9, 1).ravel(); A = lambda z: sp.csr_matrix((z.ravel(), (s.ii, s.jj)), (s.nn, s.nn))
        xx, yy, xy_ = (dy / dx)[:, None, None] * ax, (dx / dy)[:, None, None] * ay, np.ones(sc.ne)[:, None, None] * xy
        s.K = sp.bmat([[A(2 * xx + yy), A(xy_.transpose(0, 2, 1))], [A(xy_), A(xx + 2 * yy)]]).tocsr()
        P = np.stack([np.ones(sc.nq**2), np.repeat(sc.t, sc.nq) - .5, np.tile(sc.t, sc.nq) - .5], 1); r = np.repeat((3 * np.arange(sc.ne)[:, None] + np.arange(3))[:, :, None], 9, 2); c = np.repeat(s.dof[:, None, :], 3, 1)
        bx, by = np.einsum('q,qk,qi->ki', w, P, fx), np.einsum('q,qk,qi->ki', w, P, fy); s.B = sp.csr_matrix((np.r_[(dy[:, None, None] * bx).ravel(), (dx[:, None, None] * by).ravel()], (np.r_[r.ravel(), r.ravel()], np.r_[c.ravel(), c.ravel() + s.nn])), (3 * sc.ne, 2 * s.nn)); s.rg = np.einsum('eq,eq,qk->ek', sc.W, sc.g, P).ravel()

    def conv(s, a, M=0.):
        """skew transport by the field a (2, ne, q)"""
        sc = s.sc; Gx = s.fx[None] / sc.dx[:, None, None]; Gy = s.fy[None] / sc.dy[:, None, None]; g = a[0][..., None] * Gx + a[1][..., None] * Gy; z = .5 * np.einsum('eq,qi,eqj->eij', sc.W, s.f, g); z = z - z.transpose(0, 2, 1); C = sp.csr_matrix((z.ravel(), (s.ii, s.jj)), (s.nn, s.nn)); return sp.block_diag([C, C]).tocsr()

    def solve(s, C=None, load=None):
        fr = np.r_[s.free, s.free + s.nn]; K = s.K if C is None else s.K + C; g = np.zeros(2 * s.nn)
        if len(s.m): g[s.m + s.nn] = 1.
        s.gb = g; f = -(K @ g) + (0 if load is None else load); y = s.rg - s.B @ g; A = K[fr][:, fr]; B = s.B[1:][:, fr]; n = len(fr); m = B.shape[0]
        d = 1 / np.sqrt(np.abs(A.diagonal())); Bs = B @ sp.diags(d); e = 1 / np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel()); Bs = sp.diags(e) @ Bs; Z = sp.bmat([[sp.diags(d) @ A @ sp.diags(d), Bs.T], [Bs, None]]).tocsc(); rhs = np.r_[d * f[fr], e * y[1:]]
        lu = sla.splu((Z + sp.diags(np.r_[np.zeros(n), -np.full(m, 1e-13)])).tocsc(), permc_spec='COLAMD', diag_pivot_thresh=.1); x = lu.solve(rhs)
        for _ in range(5): x += lu.solve(rhs - Z @ x)
        s.res = abs(rhs - Z @ x).max() / abs(rhs).max(); s.u = g.copy(); s.u[fr] += d * x[:n]; s.p = np.r_[0, -e * x[n:]]; s.R = float(s.u @ (s.K @ s.u)); s.force = float(g @ (K @ s.u) - g @ (s.B.T @ s.p) - (0 if load is None else g @ load)); return s

    def field(s):
        sc = s.sc; U = [s.u[s.dof], s.u[s.dof + s.nn]]; return Field(sc, np.array([z @ s.f.T for z in U]), np.array([[z @ s.fx.T / sc.dx[:, None], z @ s.fy.T / sc.dy[:, None]] for z in U]))

    def at(s, x, y):
        sc = s.sc; i, j = np.clip(np.searchsorted(sc.gx, x) - 1, 0, len(sc.gx) - 2), np.clip(np.searchsorted(sc.gy, y) - 1, 0, len(sc.gy) - 2); a = q2((x - sc.gx[i]) / np.diff(sc.gx)[i])[0]; b = q2((y - sc.gy[j]) / np.diff(sc.gy)[j])[0]; f = np.einsum('ki,kj->kij', a, b).reshape(-1, 9)
        ny = 2 * len(sc.gy) - 1; d = np.stack([(2 * i + p) * ny + 2 * j + q for p in range(3) for q in range(3)], 1); return np.stack([(s.u[d] * f).sum(1), (s.u[d + s.nn] * f).sum(1)])


def seg(x, y, x0, x1, y0, y1):
    """(1/pi) int 1/r^2 over the outline of a box, with gradient"""
    F = np.zeros(x.shape); Fx = np.zeros_like(F); Fy = np.zeros_like(F)
    for ax, fix, a, b in ((0, y0, x0, x1), (0, y1, x0, x1), (1, x0, y0, y1), (1, x1, y0, y1)):
        xi, et = (x, y - fix) if ax == 0 else (y, x - fix); p, q = a - xi, b - xi; A = np.maximum(abs(et), np.where(p * q > 0, 1e-7, 1e-300)); sg = np.where(et >= 0, 1., -1.); f = np.arctan2(A * (q - p), A * A + p * q) / A; f1, f2 = 1 / (p * p + A * A), 1 / (q * q + A * A); dxi = f1 - f2; dA = -(q * f2 - p * f1 + f) / A * sg
        F += f / np.pi; u, v = (dxi, dA) if ax == 0 else (dA, dxi); Fx += u / np.pi; Fy += v / np.pi
    return F, Fx, Fy


def dist(x, y, x0, x1, y0, y1, inner):
    if inner:
        F = 0; Fx = 0; Fy = 0
        for d, a, b in ((x - x0, 1, 0), (x1 - x, -1, 0), (y - y0, 0, 1), (y1 - y, 0, -1)): F = F + 1 / d; Fx = Fx - a / d**2; Fy = Fy - b / d**2
        return F, Fx, Fy
    u = np.maximum(x - x1, 0) - np.maximum(x0 - x, 0); v = np.maximum(y - y1, 0) - np.maximum(y0 - y, 0); r = np.hypot(u, v); return 1 / r, -u / r**3, -v / r**3


class Cut:
    """form: rows 'P' = 1, x, y for each bit; 'M' = 1 only.  split: node unknowns by connected fluid.  bub: one bubble a bit.  gauge: lift by a stream function that blends between the outlines, plus one flux number a body.  gd: weight of (div u)^2 in the energy.  mat: matrix weight w (I - h^2 grad w grad w^T), whose normal part goes like the square of the distance.  piece: the rows (not the functions) of a bit are parted at the planes of the moving box's ends"""
    def __init__(s, sc, rows='P', split=True, bub=False, gauge=False, gd=0., mat=False, piece=False):
        s.mat = mat; s.sc, s.o, s.gd = sc, dict(rows=rows, split=split, bub=bub, gauge=gauge), gd; s.ow = [(0., 1., 0., 1.)] + list(sc.boxes); s.grp = [0]
        for a, b, c, d in sc.boxes: s.grp.append(0 if a <= 0 or b >= 1 or c <= 0 or d >= 1 else max(s.grp) + 1)
        s.mov = None if sc.mov is None else s.grp[1 + sc.mov]; X, Y = sc.X, sc.Y; P = s.pots(X, Y); s.w, s.wx, s.wy = s.weight(P)
        lc = sc.lc; NX, NY = len(sc.LX) - 1, len(sc.LY) - 1; s.NX, s.NY = NX, NY; ne = sc.ne; at = -np.ones(sc.wet.shape, int); at[sc.I, sc.J] = np.arange(ne)
        # bits: connected fine cells in a lattice cell; joints: fine faces between lattice cells
        A = [(at[:-1][m := (at[:-1] >= 0) & (at[1:] >= 0)], at[1:][m]), (at[:, :-1][m := (at[:, :-1] >= 0) & (at[:, 1:] >= 0)], at[:, 1:][m])]; A0 = A; p = np.r_[A[0][0], A[1][0]]; q = np.r_[A[0][1], A[1][1]]; same = (lc[p] == lc[q]).all(1)
        cc = lambda p, q, n: sp.csgraph.connected_components(sp.csr_matrix((np.ones(len(p)), (p, q)), (n, n)), directed=False); s.nb, s.bit = cc(p[same], q[same], ne); bc = np.zeros((s.nb, 2), int); bc[s.bit] = lc; s.bc = bc; jo = np.unique(np.stack([s.bit[p[~same]], s.bit[q[~same]]], 1), axis=0); cy_ = .5 * (sc.gy[sc.J] + sc.gy[sc.J + 1]); pc = np.digitize(cy_, sc.boxes[sc.mov][2:]) if piece else np.zeros(ne, int); tight = same & (pc[p] == pc[q]); s.nr, s.rb = cc(p[tight], q[tight], ne); s.rj = np.unique(np.stack([s.rb[p[~tight]], s.rb[q[~tight]]], 1), axis=0)
        cells = {}
        for b, c in enumerate(bc): cells.setdefault(tuple(c), []).append(b)
        nbr = [set() for _ in range(s.nb)]
        for a, b in jo: nbr[a].add(b); nbr[b].add(a)
        loc = np.zeros((s.nb, 9), int); n = 0; s.nodes = []
        for i in range(2 * NX + 1):
            for j in range(2 * NY + 1):
                cs = [(a, b) for a in {(i - 1) // 2, i // 2} for b in {(j - 1) // 2, j // 2} if 0 <= a < NX and 0 <= b < NY and i - 2 * a <= 2 and j - 2 * b <= 2]; bs = [b for c in cs for b in cells.get(c, [])]
                if not bs: continue
                lab = {}
                if split:
                    for b in bs:
                        if b in lab: continue
                        st = [b]; lab[b] = n
                        while st:
                            for z in nbr[st.pop()]:
                                if z in bs and z not in lab: lab[z] = n; st.append(z)
                        s.nodes.append((i, j)); n += 1
                else: lab = {b: n for b in bs}; s.nodes.append((i, j)); n += 1
                for b in bs: loc[b, 3 * (i - 2 * bc[b, 0]) + j - 2 * bc[b, 1]] = lab[b]
        s.loc = loc; s.lx, s.ly = np.diff(sc.LX), np.diff(sc.LY); f, fx, fy = s.poly(X, Y, lc); k = 9
        if bub: S, V = (X - sc.LX[lc[:, 0]][:, None]) / s.lx[lc[:, 0]][:, None], (Y - sc.LY[lc[:, 1]][:, None]) / s.ly[lc[:, 1]][:, None]; g, h = 4 * S * (1 - S), 4 * V * (1 - V); f = np.concatenate([f, ((g * h)**2)[..., None]], -1); fx = np.concatenate([fx, (2 * g * h * h * 4 * (1 - 2 * S) / s.lx[lc[:, 0]][:, None])[..., None]], -1); fy = np.concatenate([fy, (2 * h * g * g * 4 * (1 - 2 * V) / s.ly[lc[:, 1]][:, None])[..., None]], -1); loc = np.c_[loc, n + np.arange(s.nb)]; n += s.nb; k = 10
        s.n = n; s.loc2 = loc; d = loc[s.bit]; np_ = X.size; r = np.repeat(np.arange(np_), k); c = np.repeat(d[:, None, :], X.shape[1], 1).ravel(); mk = lambda z: sp.csr_matrix((z.ravel(), (r, c)), (np_, n))
        A, Ax, Ay = s.tensor(X, Y); pr = lambda a, f: mk(a[..., None] * f); E = [[pr(A[i, j], f) for j in (0, 1)] for i in (0, 1)]; s.U_ = [sp.hstack(e).tocsr() for e in E]
        s.D_ = [[sp.hstack([mk(G[i, j][..., None] * f + A[i, j][..., None] * q) for j in (0, 1)]).tocsr() for G, q in ((Ax, fx), (Ay, fy))] for i in (0, 1)]            # D_[c][d]: derivative along d of component c
        s.jp, s.jq, s.jax = np.r_[A0[0][0], A0[1][0]][~tight], np.r_[A0[0][1], A0[1][1]][~tight], np.r_[np.zeros(len(A0[0][0]), int), np.ones(len(A0[1][0]), int)][~tight]
        L = [s.lift(P, X, Y)]                                                         # columns: lift of the motion, gauge function
        if gauge: L += [s.stream(P, X, Y, b, 'one') for b in range(1, max(s.grp) + 1)]
        s.L = L; s.form()

    def pots(s, X, Y):
        """one potential for each connected outline: boxes that touch the room belong to it"""
        out = []
        for k, b in enumerate(s.ow):
            p = seg(X, Y, *b) if s.sc.kind == 'int' else dist(X, Y, *b, inner=k == 0)
            if s.grp[k] < len(out): out[s.grp[k]] = tuple(x + y for x, y in zip(out[s.grp[k]], p))
            else: out.append(p)
        return out

    def weight(s, P): h = s.sc.H; F, Fx, Fy = [sum(p[k] for p in P) for k in range(3)]; w = 1 / (1 + h * F); return w, -h * w * w * Fx, -h * w * w * Fy

    def poly(s, X, Y, lc):
        sc = s.sc; hx, hy = s.lx[lc[:, 0]][:, None], s.ly[lc[:, 1]][:, None]; a, da = q2((X - sc.LX[lc[:, 0]][:, None]) / hx); b, db = q2((Y - sc.LY[lc[:, 1]][:, None]) / hy); e = lambda p, q: (p[..., :, None] * q[..., None, :]).reshape(X.shape + (9,)); return e(a, b), e(da, b) / hx[..., None], e(a, db) / hy[..., None]

    def lift(s, P, X, Y):
        o = np.zeros(X.shape)
        if s.sc.mov is None: return np.array([o, o]), np.array([[o, o], [o, o]])
        if s.o['gauge']: return s.stream(P, X, Y, s.mov, 'move')
        h = s.sc.H; w, wx, wy = s.weight(P); F, Fx, Fy = P[s.mov]; return np.array([o, h * w * F]), np.array([[o, o], [h * (wx * F + w * Fx), h * (wy * F + w * Fy)]])

    def stream(s, P, X, Y, b, what):
        """u = curl(psi S(t)), t = share of outline b in the potential, S = t^2 (3 - 2t); psi = 1, or minus x for a unit motion along y. Derivatives of the velocity by complex-free differences of exact first ones: t needs second ones, taken from the potential by central steps"""
        F = sum(p[0] for p in P); d = None
        def first(x, y):
            Q = s.pots(x, y); F, Fx, Fy = [sum(p[k] for p in Q) for k in range(3)]; G, Gx, Gy = Q[b]; t = G / F; tx = Gx / F - G * Fx / F**2; ty = Gy / F - G * Fy / F**2; S, D = t * t * (3 - 2 * t), 6 * t * (1 - t)
            return (D * ty, -D * tx) if what == 'one' else (-(x - .5) * D * ty, S + (x - .5) * D * tx)                       # u = (psi_y, -psi_x)
        u = first(X, Y); f = 1e-4 / F; g = [first(X + f, Y), first(X - f, Y), first(X, Y + f), first(X, Y - f)]; g2 = [first(X + 2 * f, Y), first(X - 2 * f, Y), first(X, Y + 2 * f), first(X, Y - 2 * f)]
        D = lambda c, k: (8 * (g[k][c] - g[k + 1][c]) - (g2[k][c] - g2[k + 1][c])) / (12 * f); return np.array(u), np.array([[D(0, 0), D(0, 2)], [D(1, 0), D(1, 2)]])

    def tensor(s, X, Y):
        """matrix weight A (2, 2, ...) and its derivatives along x and y"""
        def first(x, y):
            w, a, b = s.weight(s.pots(x, y)); h = s.sc.H if s.mat else 0.; return np.array([[w * (1 - (h * a)**2), -w * h * h * a * b], [-w * h * h * a * b, w * (1 - (h * b)**2)]])
        if not s.mat: o = np.zeros(X.shape); d = lambda z: np.array([[z, o], [o, z]]); return tuple(d(z) for z in s.weight(s.pots(X, Y)))
        f = 1e-4 / sum(p[0] for p in s.pots(X, Y)); g = lambda m, a, b: first(X + m * a * f, Y + m * b * f); D = lambda a, b: (8 * (g(1, a, b) - g(-1, a, b)) - (g(2, a, b) - g(-2, a, b))) / (12 * f); return first(X, Y), D(1, 0), D(0, 1)

    def flux(s):
        """mean rows from the flux through the joints of the bits, at one set of points for both sides, and through the moving walls: no volume is made by the rule"""
        sc = s.sc; x, w = gl(8); r, c, v = [], [], []; bL = np.zeros((s.nr, len(s.L)))
        for ax in (0, 1):
            m = s.jax == ax; p, q = s.jp[m], s.jq[m]; i, j = sc.I[p], sc.J[p]
            if ax == 0: X = np.repeat(sc.gx[i + 1][:, None], 8, 1); Y = sc.gy[j][:, None] + sc.dy[p][:, None] * x; W = sc.dy[p][:, None] * w
            else: Y = np.repeat(sc.gy[j + 1][:, None], 8, 1); X = sc.gx[i][:, None] + sc.dx[p][:, None] * x; W = sc.dx[p][:, None] * w
            f = s.poly(X, Y, sc.lc[p])[0]; A = s.tensor(X, Y)[0]
            if s.o['bub']: f = np.concatenate([f, np.zeros(X.shape + (1,))], -1)
            d = s.loc2[s.bit[p]]; P = s.pots(X, Y); Ls = [s.lift(P, X, Y)] + ([s.stream(P, X, Y, b, 'one') for b in range(1, max(s.grp) + 1)] if s.o['gauge'] else [])
            for e, sg in ((p, 1.), (q, -1.)):
                b = s.rb[e]
                for k in (0, 1): z = sg * np.einsum('fq,fq,fqi->fi', W, A[ax, k], f); r.append(np.repeat(b, d.shape[1])); c.append((d + k * s.n).ravel()); v.append(z.ravel())
                for n, l in enumerate(Ls): np.add.at(bL[:, n], b, sg * (W * l[0][ax]).sum(1))
        if sc.mov is not None:
            a, b, y0, y1 = sc.boxes[sc.mov]; e = np.arange(sc.ne); lo, hi = sc.gy[sc.J], sc.gy[sc.J + 1]; inx = (sc.gx[sc.I] > a - 1e-13) & (sc.gx[sc.I + 1] < b + 1e-13)
            for m, sg in ((inx & (abs(lo - y1) < 1e-13), -1.), (inx & (abs(hi - y0) < 1e-13), 1.)): np.add.at(bL[:, 0], s.rb[m], sg * sc.dx[m])
        return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (s.nr, 2 * s.n)), bL

    def form(s):
        sc = s.sc; W = sp.diags(sc.W.ravel()); (xx, xy), (yx, yy) = s.D_; S = xy + yx; dv = xx + yy; s.dv = dv; G = s.gd; s.K = (2 * xx.T @ W @ xx + 2 * yy.T @ W @ yy + S.T @ W @ S + G * (dv.T @ W @ dv)).tocsr()
        s.KL = np.stack([s.dual(l[1]) for l in s.L], 1); W_ = sc.W; en = lambda a, b: float((W_ * (2 * a[0, 0] * b[0, 0] + 2 * a[1, 1] * b[1, 1] + (a[0, 1] + a[1, 0]) * (b[0, 1] + b[1, 0]))).sum()); eg = lambda a, b: en(a, b) + G * float((W_ * (a[0, 0] + a[1, 1]) * (b[0, 0] + b[1, 1])).sum()); s.LL = np.array([[eg(a[1], b[1]) for b in s.L] for a in s.L]); s.en, s.eg = en, eg
        k = 3 if s.o['rows'] == 'P' else 1; s.k = k; e = np.repeat(np.arange(sc.ne), sc.nq**2); b = s.rb[e]; X, Y = sc.X.ravel(), sc.Y.ravel(); bc = np.zeros((s.nr, 2), int); bc[s.rb] = sc.lc; hx, hy = s.lx[bc[:, 0]], s.ly[bc[:, 1]]; cx, cy = sc.LX[bc[:, 0]] + hx / 2, sc.LY[bc[:, 1]] + hy / 2; w = sc.W.ravel(); B0, b0 = s.flux(); B = [B0]; bL = [b0]; g = [np.bincount(b, w * sc.g.ravel(), s.nr)]; at = [np.arange(s.nr) * k]
        for i, z in enumerate(((X - cx[b]) / hx[b], (Y - cy[b]) / hy[b])[:k - 1]): T = sp.csr_matrix((z * w, (b, np.arange(X.size))), (s.nr, X.size)); B.append(T @ dv); bL.append(np.stack([T @ (l[1][0, 0] + l[1][1, 1]).ravel() for l in s.L], 1)); g.append(T @ sc.g.ravel()); at.append(np.arange(s.nr) * k + i + 1)
        o = np.argsort(np.concatenate(at)); s.B = sp.vstack(B).tocsr()[o]; s.bL = np.concatenate(bL)[o]; s.rg = np.concatenate(g)[o]

    def dual(s, du): g = lambda z: (s.sc.W * z).ravel(); (xx, xy), (yx, yy) = s.D_; q = s.gd * (du[0, 0] + du[1, 1]); z = g(du[0, 1] + du[1, 0]); return xx.T @ g(2 * du[0, 0] + q) + yy.T @ g(2 * du[1, 1] + q) + xy.T @ z + yx.T @ z

    def solve(s, conv=None):
        """conv: advecting field at the points; skew transport"""
        sc = s.sc; n = 2 * s.n; K = s.K; KL = s.KL; LK = KL.T; LL = s.LL; ng = len(s.L) - 1
        if conv is not None:
            W = sc.W; Wd = sp.diags(W.ravel()); D = [sp.diags(conv[0].ravel()) @ s.D_[c][0] + sp.diags(conv[1].ravel()) @ s.D_[c][1] for c in (0, 1)]; C = sum(.5 * (s.U_[c].T @ Wd @ D[c]) for c in (0, 1)); K = (K + C - C.T).tocsr()
            aL = [conv[0] * l[1][:, 0] + conv[1] * l[1][:, 1] for l in s.L]; G = np.stack([.5 * sum(s.U_[c].T @ (W * a[c]).ravel() - D[c].T @ (W * l[0][c]).ravel() for c in (0, 1)) for a, l in zip(aL, s.L)], 1)
            H = np.array([[.5 * float((W * ((a * m[0]).sum(0) - (b * l[0]).sum(0))).sum()) for b, m in zip(aL, s.L)] for a, l in zip(aL, s.L)]).T; KL = KL + G; LK = LK - G.T; LL = LL + H         # H[i, j]: test i, trial j
        U = np.zeros((n, 1)); area = np.bincount(s.rb, sc.W.sum(1)); keep = np.ones(s.k * s.nr, bool); lab = sp.csgraph.connected_components(sp.csr_matrix((np.ones(len(s.rj)), s.rj.T), (s.nr,) * 2), directed=False)[1]
        for r in np.unique(lab): b = np.flatnonzero(lab == r); keep[s.k * b[np.argmax(area[b])]] = False
        B = s.B[keep]; y = (s.rg - s.bL[:, 0])[keep]; f = -KL[:, 0]
        if ng: K = sp.bmat([[K, KL[:, 1:]], [LK[1:], LL[1:, 1:]]]).tocsr(); B = sp.hstack([B, sp.csr_matrix(s.bL[keep][:, 1:] * 0)]).tocsr(); f = np.r_[f, -LL[1:, 0]]
        n = len(f); d = 1 / np.sqrt(K.diagonal() + 1e-300); Bs = B @ sp.diags(d); e = 1 / np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel()); Bs = sp.diags(e) @ Bs; Z = sp.bmat([[sp.diags(d) @ K @ sp.diags(d), Bs.T], [Bs, None]]).tocsc(); rhs = np.r_[d * f, e * y]
        lu = sla.splu((Z + sp.diags(np.r_[np.full(n, 1e-14), -np.full(len(e), 1e-14)])).tocsc(), permc_spec='COLAMD', diag_pivot_thresh=.1); x = lu.solve(rhs)
        for _ in range(8): x += lu.solve(rhs - Z @ x)
        s.res = abs(rhs - Z @ x).max() / abs(rhs).max(); U = d * x[:n]; s.U = U[:2 * s.n]; s.c = np.r_[1., U[2 * s.n:]]; s.rowerr = float(abs(s.B @ s.U + s.bL @ s.c - s.rg)[keep].max()); s.p = -(e * x[n:]); f_ = s.field(); s.R = s.eg(f_.du, f_.du); return s

    def field(s):
        g = lambda M: (M @ s.U).reshape(s.sc.X.shape); u = np.array([g(s.U_[c]) for c in (0, 1)]) + sum(c * l[0] for c, l in zip(s.c, s.L)); du = np.array([[g(s.D_[c][d]) for d in (0, 1)] for c in (0, 1)]) + sum(c * l[1] for c, l in zip(s.c, s.L)); return Field(s.sc, u, du)

    def at(s, x, y):
        """velocity at wet points"""
        sc = s.sc; i, j = np.clip(np.searchsorted(sc.gx, x) - 1, 0, len(sc.gx) - 2), np.clip(np.searchsorted(sc.gy, y) - 1, 0, len(sc.gy) - 2); at = -np.ones(sc.wet.shape, int); at[sc.I, sc.J] = np.arange(sc.ne); e = at[i, j]; ok = e >= 0; e = np.where(ok, e, 0); X, Y = x[:, None], y[:, None]
        P = s.pots(X, Y); A = s.tensor(X, Y)[0][..., 0]; f = s.poly(X, Y, sc.lc[e])[0][:, 0]; d = s.loc[s.bit[e]]; u = np.einsum('ijk,jk->ik', A, np.stack([(f * s.U[d]).sum(1), (f * s.U[d + s.n]).sum(1)])); L = [s.lift(P, X, Y)] + ([s.stream(P, X, Y, b, 'one') for b in range(1, max(s.grp) + 1)] if s.o['gauge'] else []); u = u + sum(c * l[0][:, :, 0] for c, l in zip(s.c, L)); return np.where(ok, u, 0.)


def means(F, only=None):
    """mean velocity over the wet part of each measuring cell: dict cell -> (2,), area"""
    sc = F.sc; k = sc.mc[:, 0] * 1000 + sc.mc[:, 1]; q, inv = np.unique(k, return_inverse=True); a = np.bincount(inv, sc.W.sum(1)); m = np.stack([np.bincount(inv, (sc.W * F.u[c]).sum(1)) for c in (0, 1)], 1) / a[:, None]; r = np.sqrt(np.bincount(inv, (sc.W * (F.u**2).sum(0)).sum(1)) / a); return {(int(z) // 1000, int(z) % 1000): (m[i], a[i], r[i]) for i, z in enumerate(q)}
