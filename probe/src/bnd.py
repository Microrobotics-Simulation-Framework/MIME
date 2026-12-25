"""Two-sided energy bounds for the resistance matrix of rigid bodies in steady Stokes flow (2-D, no slip on every wall), computed beside an answer.
upper(): R <= RU from an exactly divergence-free field (stream function = lift + C1 lattice function times a doubly vanishing weight).
lower(): RL <= R from an exactly divergence-free stress (rows = curl of two lattice functions, continuous but for a unit jump under each body), integrated
exactly over a polygon that contains the fluid.  Both orders are those of quadratic forms: v'RL v <= v'R v <= v'RU v for all rigid motions v."""
import numpy as np, scipy.sparse as sp, geo as G, space as Sp
from geo import jit
from space import spans
from pot2 import pot2
from solve import Fac
from front import Front, cell_centres
# ---- declared numbers
C = dict(ng=8, qtol=1e-6, chk=((12, 1e-8), (16, 1e-9)), parts=16, reg=1e-13, regq=1e-26, pad=1)

# ---- products and functions of 2-jets: arrays [..., 6] = v, x, y, xx, xy, yy
def mul(a, b):
    v, w = a, b; o = np.empty(np.broadcast_shapes(a.shape, b.shape)); A = lambda i: v[..., i]; B = lambda i: w[..., i]
    o[..., 0] = A(0) * B(0); o[..., 1] = A(1) * B(0) + A(0) * B(1); o[..., 2] = A(2) * B(0) + A(0) * B(2)
    o[..., 3] = A(3) * B(0) + 2 * A(1) * B(1) + A(0) * B(3); o[..., 4] = A(4) * B(0) + A(1) * B(2) + A(2) * B(1) + A(0) * B(4); o[..., 5] = A(5) * B(0) + 2 * A(2) * B(2) + A(0) * B(5); return o
def fun(f, f1, f2, a):
    o = np.empty(a.shape); x, y = a[..., 1], a[..., 2]; o[..., 0] = f; o[..., 1] = f1 * x; o[..., 2] = f1 * y
    o[..., 3] = f1 * a[..., 3] + f2 * x * x; o[..., 4] = f1 * a[..., 4] + f2 * x * y; o[..., 5] = f1 * a[..., 5] + f2 * y * y; return o
def inv(a): u = 1 / a[..., 0]; return fun(u, -u * u, 2 * u**3, a)
def strain(j): return np.stack([2 * j[..., 4], j[..., 5] - j[..., 3]])                      # sqrt(mu) times these two: the dissipation is their square

class Fluid:
    """weights of the pieces (bodies 0..nr-1, walls nr) as 2-jets: w_b = 1 / potential, unit slope on its own wall"""
    def __init__(s, scene, geom): s.s, s.g, s.nr = scene, geom, scene.nr; s.c = np.array([scene.body[b]['c'] for b in scene.rigid])
    def jets(s, X):
        A = pot2(s.g.N, s.g.nown, X); w = [inv(A[:, b]) for b in range(s.g.nown)]; n = len(w); P = []
        for b in range(n):
            p = None
            for k in range(n):
                if k != b: p = w[k] if p is None else mul(p, w[k])
            P.append(p)
        D = inv(sum(P)); q = [mul(p, D) for p in P]; wt = mul(mul(P[0], w[0]), D)
        pair = sum(inv(w[k] + w[l]) for k in range(n) for l in range(k)); return q, mul(mul(wt, wt), pair)
    def lifts(s, X, q):
        """columns: for every body Vx, Vy, omega (rigid motion), then its free constant"""
        o = np.zeros((4 * s.nr, len(X), 6)); one = np.zeros((len(X), 6)); one[:, 0] = 1
        for b in range(s.nr):
            v = q[b][:, 0]; B = fun(v * v * (3 - 2 * v), 6 * v * (1 - v), 6 - 12 * v, q[b]); r = X - s.c[b]; k = np.zeros((3, len(X), 6))
            k[0, :, 0] = r[:, 1]; k[0, :, 2] = 1; k[1, :, 0] = -r[:, 0]; k[1, :, 1] = -1; k[2, :, 0] = -.5 * (r**2).sum(1); k[2, :, 1:3] = -r; k[2, :, 3] = k[2, :, 5] = -1
            for i in range(3): o[3 * b + i] = mul(B, k[i])
            o[3 * s.nr + b] = B
        return o

class Fast(Sp.Geom):
    """the same geometry; the weight for the quadrature's own test by this file's faster sums"""
    def __init__(s, g): s.__dict__.update(g.__dict__)
    def fields(g, X, mat):
        N = len(X); A = pot2(g.N, g.nown, X); P, dP = A[:, :, 0].sum(1), A[:, :, 1:3].sum(1); r = np.isin(mat, g.bodyof[g.bodyof >= 0]); s = A[:, :, 0] / P[:, None]; d = (A[:, :, 1:3] - s[:, :, None] * dP[:, None]) / P[:, None, None]
        for b in range(g.nown): m = mat == g.bodyof[b]; s[r, b] = 0; d[r, b] = 0; s[m, b] = 1
        P[r] = np.inf; dP[r] = 0; return P, dP, s, d

def bspl(t, h): return (np.stack([.5 * (1 - t)**2, .5 + t - t * t, .5 * t * t], -1), np.stack([t - 1, 1 - 2 * t, t], -1) / h, np.stack([1 + 0 * t, -2 + 0 * t, 1 + 0 * t], -1) / h**2)

class Splines:
    """C1 quadratic tensor splines on a tree: a function of level k is kept if no wet part of its support lies in a coarser leaf and some wet leaf of level k does"""
    def __init__(s, tr, wetleaf):
        s.t = tr; n = len(tr.lev); wet = np.zeros(n, bool); lf = np.zeros(n, bool); lf[wetleaf] = True; wet[wetleaf] = True
        for k in range(tr.K, 0, -1): c = np.arange(tr.off[k], tr.off[k + 1]); wet[tr.par[c[wet[c]]]] = True
        s.fn = []; s.n = 0; a, b = np.meshgrid(np.arange(3), np.arange(3), indexing='ij'); s.ab = np.stack([a.ravel(), b.ravel()], 1); dead = np.zeros((0, 2), int)
        for k in range(tr.K + 1):
            c = np.arange(tr.off[k], tr.off[k + 1]); L = tr.ij[c[lf[c]]]; f = np.unique(Sp.code((L[:, None] - s.ab).reshape(-1, 2))) if len(L) else np.zeros(0, int)
            if len(dead) and len(f): f = f[~np.isin(f, np.unique(Sp.code((dead[:, None] - s.ab).reshape(-1, 2))))]                 # a wet cell of this level that is not laid here (inside a coarser leaf)
            s.fn.append((f, s.n)); s.n += len(f)
            if k < tr.K:                                                                                            # the wet coarser leaves, cut to the next level, near the cells laid there only
                d = np.concatenate([dead, L]) if len(L) else dead; d = (2 * d[:, None] + np.array([(0, 0), (0, 1), (1, 0), (1, 1)])).reshape(-1, 2); m = tr.ij[tr.off[k + 1]:tr.off[k + 2]]
                if len(d): near = np.unique(Sp.code((m[:, None] + np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing='ij'), -1).reshape(-1, 2)).reshape(-1, 2))); d = d[np.isin(Sp.code(d), near)]
                dead = d
    def at(s, leaf, X):
        """dofs and 2-jets [point, dof, 6] of the splines alive on one leaf"""
        t = s.t; D, J = [], []; c = leaf
        while c >= 0:
            k = t.lev[c]; f, o = s.fn[k]
            if len(f):
                id = Sp.code(t.ij[c] - s.ab); p = np.minimum(np.searchsorted(f, id), len(f) - 1); m = np.flatnonzero(f[p] == id)
                if len(m):
                    H = t.h / 2.**k; x = X / H - t.ij[c]; (A, A1, A2), (B, B1, B2) = bspl(x[:, 0], H), bspl(x[:, 1], H)
                    # function index i = cell - q (q = 0, 1, 2) sees the cell as its q-th; its piece there is the (2 - q)-th local polynomial
                    a, b = 2 - s.ab[m, 0], 2 - s.ab[m, 1]
                    J.append(np.stack([A[:, a] * B[:, b], A1[:, a] * B[:, b], A[:, a] * B1[:, b], A2[:, a] * B[:, b], A1[:, a] * B1[:, b], A[:, a] * B2[:, b]], -1)); D.append(o + p[m])
            c = t.par[c]
        return (np.concatenate(D), np.concatenate(J, 1)) if D else (np.zeros(0, int), np.zeros((len(X), 0, 6)))

def assemble(n, E):
    """sum of local grams R'R; E = list of (dofs, gram)"""
    m = np.array([len(d) for d, _ in E]); I = np.concatenate([np.repeat(d, len(d)) for d, _ in E]); J = np.concatenate([np.tile(d, len(d)) for d, _ in E]); V = np.concatenate([k.ravel() for _, k in E]); return sp.csr_matrix((V, (I, J)), (n, n))
def psolve(K, B, reg):
    """K x = B for a semi-definite K: unit diagonal, a tiny shift, corrections; any x gives a valid bound"""
    d = K.diagonal(); i = np.flatnonzero(d > 0); s = 1 / np.sqrt(d[i]); S = sp.diags(s); A = (S @ K[i][:, i] @ S).tocsr(); b = s[:, None] * B[i]; F = Fac(A + reg * sp.eye(len(i)), 2); x = np.zeros(b.shape); r = b
    for _ in range(8): x = x + F(r).reshape(b.shape); r = b - A @ x
    nz = int(F.P.get_iparm(18)) if hasattr(F.P, 'get_iparm') else -1; F.free(); X = np.zeros(B.shape); X[i] = s[:, None] * x; return X, dict(unknowns=len(i), nnz=int(sp.triu(A).nnz), fac=nz, res=float(abs(r).max() / max(abs(b).max(), 1e-300)))
def qsolve(EL, n, B, xy, pin, reg):
    """the same problem from the elements' own square roots (orthogonal factorisation, no squaring): films whose force is 1e12 and more"""
    d = np.zeros(n)
    for D, R in EL: np.add.at(d, D, (R * R).sum(0))
    ok = d > 0; ok[pin] = False; i = np.flatnonzero(ok); sc = 1 / np.sqrt(d[i]); q = np.sqrt(reg) * np.sqrt(d); E = []
    for D, R in EL: E.append((D, np.vstack([np.linalg.qr(R, 'r') if len(R) > len(D) else R, np.diag(q[D])])))
    H = Front(E, xy, i, sc); b = sc[:, None] * B[i]; X = np.zeros(B.shape); x = H.upper(H.lower(b)); info = dict(unknowns=len(i), fac=int(sum(len(a) * (len(a) + 1) // 2 + len(a) * len(c) for a, c, *_ in H.F)), least=float(H.mind))
    for _ in range(3):
        X[i] = sc[:, None] * x; r = -B.copy()
        for D, R in EL: r[D] += R.T @ (R @ X[D])
        x = x - H.upper(H.lower(sc[:, None] * r[i]))
    X[i] = sc[:, None] * x; return X, info
def groups(leaf): c = np.flatnonzero(np.diff(leaf)) + 1; return np.r_[0, c], np.r_[c, len(leaf)]
def tree_of(s, opt=None, pad=None):
    o = s.opt; s.opt = {**o, **(opt or {})}; stop = getattr(s, 'stop', None); p = C['pad'] if pad is None else pad; T = Sp.Tree(ORIG(s, None, None, (s.lo - p, s.hi + p)), o['h']); s.opt = o; s.stop = stop; return T
import model as _M
ORIG = _M.Scene.cells

def upper(s, g, mu=1., opt=None, tree=None, chk=True):
    g = Fast(g); fl = Fluid(s, g); tr = tree or tree_of(s, opt); nr = fl.nr; ng = 3 * nr; X, W, leaf, mat, _ = Sp.quadrature(tr, g, C['qtol'], C['ng']); a, b = groups(leaf); S = Splines(tr, leaf[a]); n = S.n
    def rows(X, W, leaf, fn):
        a, b = groups(leaf); step = max(1, len(a) // max(1, len(X) // 200000))
        for q in range(0, len(a), step):
            e = min(q + step, len(a)); z = slice(a[q], b[e - 1]); qj, Wt = fl.jets(X[z]); L = strain(fl.lifts(X[z], qj)); w = np.sqrt(W[z] * mu)
            for i in range(q, e):
                t = slice(a[i] - a[q], b[i] - a[q]); D, J = S.at(leaf[a[i]], X[z][t]); R = strain(mul(Wt[t][:, None], J)) * w[t][None, :, None]; F = L[:, :, t] * w[t]; fn(D, R.reshape(-1, len(D)), np.moveaxis(F, 1, 2).reshape(-1, L.shape[1]))
    E = []; B = np.zeros((n, 4 * nr)); GG = np.zeros((4 * nr,) * 2)
    def add(D, R, F): E.append((D, R.T @ R)); B[D] += R.T @ F; GG[:] += F.T @ F
    rows(X, W, leaf, add); K = assemble(n, E); E.clear(); Z, info = psolve(K, -B, C['reg'])
    H = GG + B.T @ Z; H = .5 * (H + H.T); k = np.arange(ng, 4 * nr); r = np.arange(ng); c = -np.linalg.solve(H[np.ix_(k, k)], H[np.ix_(k, r)]); Y = np.vstack([np.eye(ng), c]); Z = Z @ Y; out = []
    def val(X, W, leaf):
        M = np.zeros((ng, ng))
        def ad(D, R, F): e = R @ Z[D] + F @ Y; M[:] += e.T @ e
        rows(X, W, leaf, ad); return M
    out.append(val(X, W, leaf)); pts = [len(X)]
    for ngq, tol in (C['chk'] if chk else ()): q = Sp.quadrature(tr, g, tol, ngq); pts.append(len(q[0])); out.append(val(*q[:3]))
    sol = dict(fluid=fl, splines=S, Z=Z, Y=Y, tree=tr); return out[-1], dict(info, points=pts, leaves=len(a), RUs=out, c=c), sol

def psi_at(sol, X):
    """2-jets of the solved stream functions at free points"""
    fl, S, Z, Y = (sol[k] for k in ('fluid', 'splines', 'Z', 'Y')); q, W = fl.jets(X); o = np.einsum('cpj,cm->pmj', fl.lifts(X, q), Y); l = sol['tree'].locate(X)
    for c in np.unique(l): i = np.flatnonzero(l == c); D, J = S.at(c, X[i]); o[i] += np.einsum('pdj,dm->pmj', mul(W[i][:, None], J), Z[D])
    return o

# ---- the lower side
def polygonal(P, own, tr, parts):
    """straight pieces inside the solid: chords of an arc whose solid is its inside, tangents of the others; `parts` pieces an arc, and an arc is first cut so that no part turns more than a quarter turn"""
    o = []
    for p, w in zip(P, own):
        if p[0] == 0: q = p.copy(); q[1] = w; o.append(q); continue
        x0, y0, x1, y1 = G.ends(p); a0, a1 = (p[5], p[6]) if p[7] > 0 else (p[6], p[5]); L = p[4] * abs(a1 - a0); H = tr.h / 2.**tr.lev[np.maximum(tr.locate(np.stack([p[2] + p[4] * np.cos(np.linspace(a0, a1, 65)), p[3] + p[4] * np.sin(np.linspace(a0, a1, 65))], 1)), 0)]
        # parts: as many a leaf crossed as a whole arc gets at least (local leaf size, graded along the arc)
        dens = np.r_[0, np.cumsum(np.maximum(1 / (.5 * (H[1:] + H[:-1])), 1 / L) * L / 64)]; n = int(np.ceil(dens[-1] * parts)); th = np.interp(np.linspace(0, dens[-1], n + 1), dens, np.linspace(a0, a1, 65)); r = p[4]; e = lambda t, f=1.: np.stack([p[2] + r * f * np.cos(t), p[3] + r * f * np.sin(t)], -1)
        if p[7] > 0: V = e(th)
        else: V = np.empty((2 * n + 1, 2)); V[0::2] = e(th); V[1::2] = e(.5 * (th[1:] + th[:-1]), (1 / np.cos(.5 * np.diff(th)))[:, None].T[0])
        V[0] = (x0, y0); V[-1] = (x1, y1)
        for i in range(len(V) - 1): o.append(np.array([0, w, *V[i], *V[i + 1], 0, 0]))
    return np.array(o)

@jit
def _cuts(P, B, bb, tmp, I, T, n):
    e = 1e-12
    for i in range(len(B)):
        x0, x1, y0, y1 = B[i]
        for j in range(len(P)):
            if bb[j, 0] <= x1 + e and bb[j, 1] >= x0 - e and bb[j, 2] <= y1 + e and bb[j, 3] >= y0 - e:
                for q in range(spans(P[j], x0, x1, y0, y1, tmp)):
                    if n + 2 > len(I): return -1
                    I[n] = j; T[n] = tmp[q, 0]; I[n + 1] = j; T[n + 1] = tmp[q, 1]; n += 2
    return n

@jit
def perbox(B, bb):
    """most outline pieces whose own box meets one cell (at least what the quadrature stores)"""
    r = 0; e = 1e-12
    for i in range(len(B)):
        m = 0
        for j in range(len(bb)): m += bb[j, 0] <= B[i, 1] + e and bb[j, 1] >= B[i, 0] - e and bb[j, 2] <= B[i, 3] + e and bb[j, 3] >= B[i, 2] - e
        r = max(r, m)
    return r

def lower(s, g, mu=1., opt=None, tree=None, ng=6, chk=False):
    tr = tree or tree_of(s, opt); nr = s.nr; c0 = np.array([s.body[b]['c'] for b in s.rigid]); P, st, kind, own = [], [0], [], []
    kind = g.kind; q = []; st = [0]
    for i in range(len(kind)): r = slice(g.st[i], g.st[i + 1]); z = polygonal(g.P[r], g.own[r], tr, C['parts']); q.append(z); st.append(st[-1] + len(z))
    P = np.concatenate(q); st = np.array(st); own = P[:, 1].astype(int); E = P; bb = Sp.bbox(E); t1, w1 = np.polynomial.legendre.leggauss(ng); t1, w1 = .5 * (t1 + 1), .5 * w1; lf = np.flatnonzero(tr.leaf); H = tr.h / 2.**tr.lev[lf]; c = tr.ij[lf] * H[:, None]
    B = np.stack([c[:, 0], c[:, 0] + H, c[:, 1], c[:, 1] + H], 1); most = int(perbox(B, bb)); X, W, ib, ist, M, bad = Sp.boxpoints(B, E, bb, t1, w1); assert not bad.any(); mm = Sp.classify(P, st, kind, M); k = mm[ist] == -1; X, W, leaf = X[k], W[k], lf[ib[k]]
    N = len(X); z0 = np.zeros(N); arm = Sp.ARM; Sp.ARM = 'B0'; bx = tr.box; tr.box = None; o = Sp.Ops(tr, X, W, leaf, np.full(N, -1), (z0, np.zeros((N, 2)), None, None), np.zeros((N, 2, 1)), np.zeros((N, 2, 2, 1))); Sp.ARM = arm; nn = tr.n; n = 2 * nn + 2 * nr
    # force under body b: row = curl of a lattice step H_b(X) (coefficients 0 left of the body's centre, 1 right of it), used below the centre only.
    # above it, in the fluid, H_b is constant; every other step of the same lattice differs from it by a lattice function, so the choice changes nothing
    pos = np.zeros(nn)
    for k in range(tr.K + 1): d = tr.node[tr.off[k]:tr.off[k + 1]]; m = d >= 0; pos[d[m]] = tr.nxy[k][tr.nid[k][m], 0]
    HB = (pos[:, None] > c0[None, :, 0]).astype(float); f = np.zeros((nr, N, 2))
    for i in range(len(o.gl)):
        a, b = o.gp[i], o.gp[i + 1]; D = o.D[o.dp[i]:o.dp[i + 1]]; h = HB[D]
        for e in np.flatnonzero(np.ptp(h, 0) > 0):
            low = X[a:b, 1] < c0[e, 1]; assert low.all() or not low.any(), 'force column leaves the body'
            if low.all(): v = h[:, e] - h[0, e]; f[e, a:b, 0] = o.Gx[o.bp[i]:o.bp[i + 1]].reshape(-1, len(D)) @ v; f[e, a:b, 1] = o.Gy[o.bp[i]:o.bp[i + 1]].reshape(-1, len(D)) @ v
    EL = []; sw = np.sqrt(W / mu); r2 = np.sqrt(.5)
    def loc(i):
        a, b = o.gp[i], o.gp[i + 1]; D = o.D[o.dp[i]:o.dp[i + 1]]; m = len(D); w = sw[a:b, None]; x = o.Gx[o.bp[i]:o.bp[i + 1]].reshape(-1, m) * w; y = o.Gy[o.bp[i]:o.bp[i + 1]].reshape(-1, m) * w; Q = np.flatnonzero(f[:, a:b].any((1, 2))); Fx, Fy = f[Q, a:b, 0].T * w, f[Q, a:b, 1].T * w; O = 0 * x; Z = 0 * Fx
        return np.r_[D, D + nn, 2 * nn + 2 * Q, 2 * nn + 2 * Q + 1], np.vstack([np.hstack([y * r2, x * r2, Fy * r2, Fx * r2]), np.hstack([-x, O, -Fx, Z]), np.hstack([O, y, Z, Fy])])
    ne = len(o.gl)
    # power of the stress on rigid motions, by integrals over the bodies' polygons
    J = np.flatnonzero(own < nr); Pb = P[J]; bbb = Sp.bbox(Pb); cap = 1 << 16; tmp = np.empty((20, 2))
    while True:
        I, T = np.empty(cap, np.int64), np.empty(cap); m = _cuts(Pb, B, bbb, tmp, I, T, 0)
        if m >= 0: break
        cap *= 4
    I, T = I[:m], T[:m]
    I = np.concatenate([I, np.arange(len(Pb)), np.arange(len(Pb))]); T = np.concatenate([T, np.zeros(len(Pb)), np.ones(len(Pb))]); od = np.lexsort((T, I)); I, T = I[od], T[od]
    k = np.flatnonzero((I[1:] == I[:-1]) & (np.diff(T) > 1e-15)); j, ta, tb = I[k], T[k], T[k + 1]; g1, gw = np.polynomial.legendre.leggauss(6); tt = .5 * (ta + tb)[:, None] + .5 * (tb - ta)[:, None] * g1; A0, dl = Pb[j, 2:4], Pb[j, 4:6] - Pb[j, 2:4]; Xe = (A0[:, None] + tt[..., None] * dl[:, None]); wd = .5 * (tb - ta)[:, None] * gw
    mid = A0 + .5 * (ta + tb)[:, None] * dl; lm = tr.locate(mid); Xe = Xe.reshape(-1, 2); le = np.repeat(lm, 6); oj = np.repeat(own[J][j], 6); dx, dy = (wd * dl[:, :1]).ravel(), (wd * dl[:, 1:]).ravel(); od = np.argsort(le, kind='stable'); Xe, le, oj, dx, dy = Xe[od], le[od], oj[od], dx[od], dy[od]
    ne_ = len(Xe); z0 = np.zeros(ne_); Sp.ARM = 'B0'; oe = Sp.Ops(tr, Xe, np.ones(ne_), le, np.full(ne_, -1), (z0, np.zeros((ne_, 2)), None, None), np.zeros((ne_, 2, 1)), np.zeros((ne_, 2, 2, 1))); Sp.ARM = arm; tr.box = bx; BW = np.zeros((n, 3 * nr))
    F2 = np.zeros((ne_, 2)); gr = [np.zeros((ne_, nr)) for _ in (0, 1)]; Sp._apply(oe.gp, oe.dp, oe.bp, oe.D, oe.Gx, HB, gr[0]); Sp._apply(oe.gp, oe.dp, oe.bp, oe.D, oe.Gy, HB, gr[1]); dH = np.where(Xe[:, 1:] < c0[None, :, 1], gr[0] * dx[:, None] + gr[1] * dy[:, None], 0.); area = np.zeros(nr)
    for b in range(nr):
        m = oj == b; F2[:] = 0; F2[m, 0] = -dy[m]; F2[m, 1] = dx[m]; r = np.zeros((nn, 2)); Sp._applyT(oe.gp, oe.dp, oe.bp, oe.D, oe.V, F2, r); BW[:nn, 3 * b + 2] = r[:, 0]; BW[nn:2 * nn, 3 * b + 2] = r[:, 1]; rx, ry = Xe[:, 0] - c0[b, 0], Xe[:, 1] - c0[b, 1]; area[b] = .5 * np.sum((rx * dy - ry * dx)[m])
        for e in range(nr): fe = dH[:, e] * m; BW[2 * nn + 2 * e, 3 * b] = BW[2 * nn + 2 * e + 1, 3 * b + 1] = -fe.sum(); BW[2 * nn + 2 * e, 3 * b + 2] = (fe * ry).sum(); BW[2 * nn + 2 * e + 1, 3 * b + 2] = -(fe * rx).sum()
    dg = np.zeros(n)
    for i in range(ne): D, R = loc(i); EL.append((D, np.linalg.qr(R, 'r') if len(R) > len(D) else R)); np.add.at(dg, D, (R * R).sum(0))
    dead = dg <= 0; lost = float(abs(BW[dead]).max()) if dead.any() else 0.; BW[dead] = 0
    # the three stress potentials without stress (two constants and the pressure's) are held by three nodes: one corner value of each field, one more of the first
    py = np.zeros(nn)
    for k in range(tr.K + 1): d = tr.node[tr.off[k]:tr.off[k + 1]]; m = d >= 0; py[d[m]] = tr.nxy[k][tr.nid[k][m], 1]
    al = np.flatnonzero(~dead[:nn]); a0 = al[np.argmin(py[al])]; a1 = al[np.argmax(py[al])]; b0 = al[~dead[nn + al]][0]; Z, info = qsolve(EL, n, BW, cell_centres(tr, o.gl), [a0, a1, nn + b0], C['regq']); EL.clear(); CC = np.zeros((3 * nr,) * 2)
    for i in range(ne): D, R = loc(i); e = R @ Z[D]; CC += e.T @ e
    WW = Z.T @ BW; dc = 1 / np.sqrt(np.diag(CC)); T = dc[:, None] * np.linalg.lstsq(dc[:, None] * CC * dc, dc[:, None] * WW, rcond=1e-13)[0]            # the best mixture of the solved stresses; any T is valid
    RL = WW.T @ T + T.T @ WW - T.T @ CC @ T; RL[np.arange(2, 3 * nr, 3), np.arange(2, 3 * nr, 3)] += 2 * mu * area; return .5 * (RL + RL.T), dict(info, points=N, leaves=ne, lost=lost, area=area.tolist(), wet=float(W.sum()), parts=len(P), perbox=most, gap=float(np.abs(1 - np.diag(CC) / np.diag(WW)).max())), dict(ops=o, Z=Z)

def world(s, R):
    """lattice frame to world frame (forces and velocities by body; torque unchanged)"""
    Q = np.eye(R.shape[0])
    for b in range(s.nr): Q[3 * b:3 * b + 2, 3 * b:3 * b + 2] = s.f.Q
    return Q @ R @ Q.T
