"""stream-function form on a cut lattice: psi = normalised blend x (rigid stream functions + one constant a body) + weight^2 x bicubic splines,
with the corner devices of the wedge functions or of splines on halved lattices under smooth windows. Points come from the cut-cell solver's integration."""
import time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sla
from present import steps
import zc, model as M, space as SP, filmlift as FL
from zc import T, Sq
from wedge import wedge_modes, chi
from scenes import scene, corners, radii, tree_cells, strip, wave

OPT = {**M.OPT, 'K_max': 0, 'levels': 0, 'r0': 4., 'sing': 0, 'rho_w': 0., 'count': 0, 'kind': 'hermn', 'deep': 0, 'wm': 6, 'share': .25, 'strip': 0., 'ends': 0., 'slide': -1}


class Rect:
    """one formula: smooth join of the four outer half planes"""
    def __init__(s, c, a, b, t, piece): s.c, s.a, s.b, s.co, s.si, s.piece = c, a, b, np.cos(t), np.sin(t), piece
    def w(s, X, Y):
        x = (X - s.c[0]) * s.co + (Y - s.c[1]) * s.si; y = (Y - s.c[1]) * s.co - (X - s.c[0]) * s.si; j = lambda p, q: p + q + Sq(p * p + q * q)
        return j(j(x - s.a, -x - s.a), j(y - s.b, -y - s.b))


class Circ:
    """wall from outside: a circle"""
    def __init__(s, c, R): s.c, s.R, s.piece = c, R, 0
    def w(s, X, Y): return (-((X - s.c[0]) * (X - s.c[0]) + (Y - s.c[1]) * (Y - s.c[1])) + s.R ** 2) / (2 * s.R)


class Wave:
    """wall y = f(x): (y - f) / sqrt(1 + f'^2)"""
    def __init__(s, f, amp, length): s.f, s.amp, s.k, s.piece = f, amp, 2 * np.pi / length, 0
    def w(s, X, Y):
        c, i, o = np.cos(s.f.a), np.sin(s.f.a), s.f.o; X, Y = X + o[0], Y + o[1]; x, y = X * c - Y * i, X * i + Y * c
        v = x.c[0]; d = [wave(v, k, s.amp, s.k) for k in range(5)]; f, p = x.comp(*d[:4]), x.comp(*d[1:]); return (y - f) / Sq(p * p + 1.)


def surfaces(sc, f):
    S, cen = [], {}
    for q in sc['lines'] if not sc['ring'] else (): p = f.X(np.array(q[:2])); n = f.v(np.array(q[2:])); S.append(zc.Line(*p, *n, 0))
    if sc['ring']: S.append(Circ(f.X(np.array([0., sc['ring']])), sc['ring']))
    if sc['wave']: S.append(Wave(f, *sc['wave']))
    for i, q in enumerate(sc['bodies']):
        c = f.X(np.array(q[1])); cen[i + 1] = tuple(c)
        S.append(zc.Disc(*c, q[2], i + 1) if q[0] == 'disc' else zc.Ellipse(*c, q[2], q[3], q[4] - f.a, i + 1) if q[0] == 'ellipse' else Rect(c, q[2], q[3], q[4] - f.a, i + 1))
    return S, cen


def angle(X, Y, c, cut):
    """angle about c with its cut in direction cut"""
    x, y = X - c[0], Y - c[1]; r2 = x * x + y * y; u, v = cut; t = np.arctan2(-(-v * x + u * y), -(u * x + v * y)); Z = np.zeros((10, len(X)))
    Z[0], Z[1], Z[2], Z[3], Z[4], Z[5] = t, -y / r2, x / r2, x * y / r2 ** 2, (y * y - x * x) / r2 ** 2, -x * y / r2 ** 2; return T(Z)


def step(u):
    """smooth step from 0 to 1 with five vanishing derivatives at both ends"""
    v = np.clip(u.c[0], 0, 1); return u.comp(v ** 6 * (462 - 1980 * v + 3465 * v ** 2 - 3080 * v ** 3 + 1386 * v ** 4 - 252 * v ** 5), 2772 * v ** 5 * (1 - v) ** 5, 13860 * v ** 4 * (1 - v) ** 4 * (1 - 2 * v), 0 * v)


class Pot(zc.Model):
    def __init__(s, sc, f, h, X, W, opt, P, an, rad, el):
        S, cen = surfaces(sc, f); s.geo = zc.Geo(S, None, cen); s.h, s.kind, s.lift, s.alpha, s.opt, s.sc = h, opt['kind'], (not sc['sharp']) if opt['slide'] < 0 else bool(opt['slide']), 0., opt, sc; s.nb = len(cen)
        lo, hi = X.min(0), X.max(0); s.ox, s.oy = np.floor(lo / h) * h; s.nc = np.ceil((hi - [s.ox, s.oy]) / h - 1e-12).astype(int); s.ncx, s.ncy = s.nc; s.nphi = (s.ncx + 3) * (s.ncy + 3)
        s.P, s.an = P, an; s.rad, s.el = rad, el; s.off = [0]
        for l in range(len(s.rad) + 1): s.off.append(s.off[-1] + (s.ncx * 2 ** l + 3) * (s.ncy * 2 ** l + 3))
        s.modes = wedge_modes(.75 * np.pi)[:opt['sing']] if len(P) else []; s.nw = len(P) * len(s.modes); s.nf = s.off[-1] + s.nw + s.nb; s.nt = s.nf + 3 * s.nb + (1 if sc['swell'] else 0); s.X, s.Y, s.Wt = X[:, 0], X[:, 1], W

    def local(s, X, Y, w, l):
        """rows of the splines of level l times the jet w"""
        h = s.h / 2 ** l; nx, ny = s.ncx * 2 ** l, s.ncy * 2 ** l; n = len(X); w0, wx, wy, wxx, wxy, wyy = w
        i = np.clip(np.floor((X - s.ox) / h).astype(int), 0, nx - 1); j = np.clip(np.floor((Y - s.oy) / h).astype(int), 0, ny - 1); a, da, dda = zc.bsp((X - s.ox) / h - i); b, db, ddb = zc.bsp((Y - s.oy) / h - j)
        pr = lambda p, q: (p[:, None] * q[None]).reshape(16, n); N, Nx, Ny, Nxx, Nxy, Nyy = pr(a, b), pr(da, b) / h, pr(a, db) / h, pr(dda, b) / h ** 2, pr(da, db) / h ** 2, pr(a, ddb) / h ** 2
        r1 = 2 * (wxy * N + wx * Ny + wy * Nx + w0 * Nxy); r2 = wyy * N + 2 * wy * Ny + w0 * Nyy - wxx * N - 2 * wx * Nx - w0 * Nxx
        return ((i + np.arange(4)[:, None])[:, None] * (ny + 3) + (j + np.arange(4)[:, None])[None]).reshape(16, n) + s.off[l], r1, r2

    def swell(s, X, Y):
        a, b = s.sc['swell']; c1, c2 = (np.array(s.geo.centres[i + 1]) for i in (a, b)); R = s.sc['bodies'][a][2]; e = (c2 - c1) / np.hypot(*(c2 - c1)); sh = s.geo.W_s(T.var(X, 0), T.var(Y, 1))[1]; q = s.opt['share']; k = lambda z: step((z + (-q)) / (1 - q))
        f = (angle(X, Y, c1, e) - angle(X, Y, c2, e)) * R; near1, near2 = angle(X, Y, c2, e) * (-R), angle(X, Y, c1, -e) * R; s0 = 1.0 - sum((sh[i] for i in s.geo.pieces[1:]), sh[s.geo.pieces[0]])
        return f - k(s0) * f - k(sh[a + 1]) * near1 - k(sh[b + 1]) * near2

    def rows(s, X, Y, Wq):
        n = len(X); W2, cc, cU = s.particular(X, Y); sq = np.sqrt(Wq); R, C, V = [], [], []; w = W2.d()
        def put(idx, col, r1, r2): m = len(idx); I = np.broadcast_to(idx, col.shape).ravel(); R.extend([I, I + n]); C.extend([col.ravel()] * 2); V.extend([(r1 * sq[idx]).ravel(), (r2 * sq[idx]).ravel()])
        put(np.arange(n), *s.local(X, Y, w, 0)); xt, yt = T.var(X, 0), T.var(Y, 1); rj = [Sq((xt - p[0]) * (xt - p[0]) + (yt - p[1]) * (yt - p[1]) + 1e-300) for p in s.P]; m = s.opt['wm']
        for l, r in enumerate(s.rad, 1):
            eta = None
            if s.el:
                c, co, si, A, B, _ = s.el; x, y = ((xt - c[0]) * co + (yt - c[1]) * si) * (1 / A), ((yt - c[1]) * co - (xt - c[0]) * si) * (1 / B); u = x * x + y * y; v = np.clip(1 - u.c[0], 0, None); eta = u.comp(v ** 4, -4 * v ** 3, 12 * v ** 2, -24 * v)
            for q in rj if not s.el else (): t = q.c[0] / r; e = q.comp(chi(t, 0, m), chi(t, 1, m) / r, chi(t, 2, m) / r ** 2, 0 * t); eta = e if eta is None else eta + e
            k = np.flatnonzero(eta.c[0] > 0)
            if len(k): put(k, *s.local(X[k], Y[k], [z[k] for z in (W2 * eta).d()], l))
        dense = []
        for p, an, r in zip(s.P, s.an, rj):
            co, si = np.cos(an), np.sin(an); dx, dy = X - p[0], Y - p[1]; th = np.arctan2(-si * dx + co * dy, co * dx + si * dy); rv = r.c[0]; r2 = rv ** 2; z = np.zeros((10, n)); z[:6] = th, -dy / r2, dx / r2, dx * dy / r2 ** 2, (dy * dy - dx * dx) / r2 ** 2, -dx * dy / r2 ** 2; tj = T(z)
            rho = s.opt['rho_w']; t = rv / rho if rho else 0 * rv
            cut = r.comp(chi(t, 0, 6), chi(t, 1, 6) / rho, chi(t, 2, 6) / rho ** 2, 0 * t) if rho else None; ot = None
            for q in [q for q in s.geo.surfs if q.piece == 0]: ww = q.w(xt, yt); ot = ww.recip() if ot is None else ot + ww.recip()
            sg = ((r * ot) + 1.).recip() if ot is not None else None; bl = sg * sg * (3.0 - 2.0 * sg)
            for lam, fn in s.modes:
                q = r.comp(rv ** (lam + 1), (lam + 1) * rv ** lam, (lam + 1) * lam * rv ** (lam - 1), 0 * rv) * tj.comp(fn(lam, th, .75 * np.pi), fn(lam, th, .75 * np.pi, 1), fn(lam, th, .75 * np.pi, 2), 0 * th) * cut * bl; q.c[:, t >= 1] = 0.; dense.append(q)
        dense += cc + cU + ([s.swell(X, Y)] if s.sc['swell'] else [])
        for k, q in enumerate(dense): v = q.d(); put(np.arange(n), np.full(n, s.off[-1] + k), 2 * v[4], v[5] - v[3])
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), (z := np.unique(np.concatenate(C), return_inverse=True))[1])), (2 * n, len(z[0]))), z[0]

    def assemble(s, chunk=30000):
        s.entries = 0; ids, Q = np.zeros(0, np.int64), None                # only the columns that occur are numbered
        for a in range(0, len(s.X), chunk):
            z, u = s.rows(s.X[a:a + chunk], s.Y[a:a + chunk], s.Wt[a:a + chunk]); s.entries += z.nnz; z = (z.T @ z).tocoo(); new = np.union1d(ids, u); m = len(new); k = np.searchsorted(new, u); q = sp.csr_matrix((z.data, (k[z.row], k[z.col])), (m, m))
            if Q is not None: o = Q.tocoo(); k = np.searchsorted(new, ids); q = q + sp.csr_matrix((o.data, (k[o.row], k[o.col])), (m, m))
            ids, Q = new, q
        s.nf = int((ids < s.nf).sum()); s.Q = (.5 * (Q + Q.T)).tocsr()

    def solve(s, eps=1e-13):
        nf = s.nf; d = s.Q.diagonal()[:nf]; act = np.flatnonzero(d > 0); D = sp.diags(1 / np.sqrt(d[act])); K = (D @ s.Q[act][:, act] @ D).tocsc(); F = D @ s.Q[act][:, nf:].toarray(); P = s.Q[nf:][:, nf:].toarray()
        lu = spl.splu(K + eps * sp.eye(len(act)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); z = -lu.solve(F)
        for _ in range(3): z -= lu.solve(K @ z + F)
        res = float(abs(K @ z + F).max() / abs(F).max()); R = P + z.T @ F + F.T @ z + z.T @ (K @ z); out = dict(unknowns=int(len(act)), nnz=int(K.nnz), fill=int(lu.L.nnz), residual=res)
        if s.opt['count']:
            out.update(zip(('it6', 'it8'), steps(K, -F[:, 1], spl.cg)))
            if len(act) < 7000: w = sla.eigvalsh(K.toarray()); out.update(cond=float(w[-1] / w[0]), least=float(w[0]))
        return .5 * (R + R.T), out


def solve(name, pose, plant=1., **kw):
    opt = {**OPT, **kw}; t0 = time.time(); SP.WAY, SP.ARM, SP.ZERO, SP.HOOK, SP.SEE = (4, 3, 1), 'B0', 1, None, None; h = opt['h']
    sc = scene(name, plant); s = M.Scene(sc['case'], pose, opt); g = s.geom(); P, an = corners(sc, s.f); el = strip(sc, s.f, opt); rad = [0.] * opt['levels'] if el else radii(opt['r0'], h, opt['levels']) if len(P) else []
    if sc['sharp']: SP.FILMQ, SP.GRADE, SP.CORNERS = 1, 1, list(P)
    else: films = FL.Films(s, g); SP.FILMQ, SP.GRADE, SP.SEE = 1, 0, [np.concatenate([q.Me for q in films.ring]), 6. * np.concatenate([np.r_[l, l[-1]] for l in (np.diff(q.s) for q in films.ring)])]
    if name.startswith('fin'):                                          # the weight has a ridge as wide as the body along its mid-line, out to the walls: boxes there no longer than twice that width
        q = sc['bodies'][0]; w = 2 * q[3]; x = np.arange(-20., 20., w / 2); SP.SEE = [s.f.X(np.array(q[1]) + np.outer(x, [np.cos(q[4]), np.sin(q[4])])), np.full(len(x), 2 * w)]
    tr = SP.Tree(tree_cells(s, h, P, rad, el), h); X, W, leaf, mat, F = SP.quadrature(tr, g, opt['qtol'], int(opt['ng'])); SP.GRADE = 0
    m = Pot(sc, s.f, h, X, W, opt, P, an, rad, el); m.assemble(); R, rec = m.solve(); nr = m.nb; Q = np.eye(len(R))
    for i in range(nr): Q[3 * i:3 * i + 2, 3 * i:3 * i + 2] = s.f.Q
    rec.update(R=dict(p=(Q @ R @ Q.T).tolist()), rows=0, points=len(W), entries=int(m.entries), area=float(W.sum()), levels=len(rad), wedge=m.nw, wall=round(time.time() - t0, 1)); return rec
