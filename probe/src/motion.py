import numpy as np, scipy.sparse as sp, time, gc, json
import geo as G, space as Sp, model as M
from solve import System
from front import cell_elements, cell_centres, Front
OPT = dict(M.OPT, dt=None, transport=1, ttol=1e-10, steps=None, arcs=0.5, threads=1, match=0, asload=0, save=None, load=None, budget=0, arm='N0', zero=0, only=None)
LOOSE = dict(qtol=0.0001, ng=6, r=1000000.0, stop=1e-09)
SKIP = 0
LIGHT = 0      # 2: as 1 for the body, and the fluid's old field is carried by the area-keeping map of mapj.py (transport by the velocity relative to it); 1: the body is its own carrier of momentum (true mass in the transport, reads no fluid); fluid born behind takes the dead fluid's field
MXG = None
MTG = None     # the bodies' true mass matrix (one stored number each)
UXG = None
LEDGER = []
STEP = {}
import numba as nb
_phi = nb.njit(nogil=True)(G.phi.py_func)

def threads(n):
    if n <= 1:
        return
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(n)

    def phi(P, k, X):
        c = np.array_split(np.arange(len(X)), n)
        return np.concatenate(list(ex.map(lambda i: _phi(P, k, X[i]), c))) if len(X) > 2000 else _phi(P, k, X)
    Sp.phi = phi

class Moving(M.Scene):
    own = {}

    def lift(s, X, F, body=None, vw=None):
        T, dT = super().lift(X, F, body, vw)
        for i, (fn, body_) in s.own.items():
            sh, ds = (F[2][:, i], F[3][:, i])
            f = s.f
            x = f.x(X)
            e = 1e-05
            E = f.v(fn(x))
            g = np.stack([f.v(fn(f.x(X + d)) - fn(f.x(X - d))) / (2 * e) for d in (np.array([e, 0]), np.array([0, e]))], 2)
            T[:, :, 3 * i:3 * i + 3] = 0
            dT[:, :, :, 3 * i:3 * i + 3] = 0
            T[:, :, 3 * i] = sh[:, None] * E
            dT[:, :, :, 3 * i] = E[:, :, None] * ds[:, None, :] + sh[:, None, None] * g
        return (T, dT)

def arcs(B, m):
    out = []
    for i, q in enumerate(B.segs):
        n = max(4, int(np.ceil(float(np.max(B.speed(i + np.linspace(0, 0.999, 33)))) * m)))
        t = i + np.linspace(1e-13, 1 - 1e-13, 2 * n + 1)
        out += list(G.biarcs(B.point(t), B.tangent(t)))
    return [np.array(out)]

def edges(s, tree, g):
    lf = np.flatnonzero(tree.leaf)
    H = tree.h / 2.0 ** tree.lev[lf]
    o = tree.ij[lf] * H[:, None]
    A, B, N, P, Q = ([], [], [], [], [])
    for ax in (0, 1):
        for sd in (0, 1):
            p = o.copy()
            p[:, ax] += sd * H
            q = p.copy()
            q[:, 1 - ax] += H
            m = 0.5 * (p + q)
            m[:, ax] += (2 * sd - 1) * 1e-07 * H
            n = tree.locate(m)
            ln = np.where(n >= 0, tree.lev[np.maximum(n, 0)], -1)
            keep = (ln < tree.lev[lf]) | (ln == tree.lev[lf]) & (sd == 0)
            e = np.zeros((len(p), 2))
            e[:, ax] = 2 * sd - 1
            A.append(p[keep])
            B.append(q[keep])
            N.append(e[keep])
            P.append(lf[keep])
            Q.append(n[keep])
    A, B, N, P, Q = map(np.concatenate, (A, B, N, P, Q))
    t, w = np.polynomial.legendre.leggauss(12)
    L = np.hypot(*(B - A).T)
    br = [np.zeros(len(A)), np.ones(len(A))]
    ids = [np.arange(len(A))] * 2
    d = B - A
    for c in g.P:
        if c[0] == 0:
            u = c[4:6] - c[2:4]
            den = d[:, 0] * u[1] - d[:, 1] * u[0]
            r = c[2:4] - A
            with np.errstate(all='ignore'):
                z = (r[:, 0] * u[1] - r[:, 1] * u[0]) / den
            zs = [z]
        else:
            r = A - c[2:4]
            b = (r * d).sum(1) / L ** 2
            k = b * b - ((r * r).sum(1) - c[4] ** 2) / L ** 2
            k = np.sqrt(np.where(k > 0, k, np.nan))
            zs = [-b - k, -b + k]
        for z in zs:
            i = np.flatnonzero((z > 1e-12) & (z < 1 - 1e-12))
            br.append(z[i])
            ids.append(i)
    br, ids = (np.concatenate(br), np.concatenate(ids))
    od = np.lexsort((br, ids))
    br, ids = (br[od], ids[od])
    k = np.flatnonzero((ids[1:] == ids[:-1]) & (np.diff(br) > 1e-13))
    z = br[k][:, None] + np.diff(br)[k][:, None] * (t + 1) / 2
    i = np.repeat(ids[k], len(t))
    X = A[i] + z.ravel()[:, None] * d[i]
    W = (np.diff(br)[k][:, None] * w / 2).ravel() * L[i]
    N, P, Q = (N[i], P[i], Q[i])
    m = g.mat(X) != -2
    X, W, N, P, Q = (X[m], W[m], N[m], P[m], Q[m])
    for q, _ in s.box:
        for c in q:
            a, b = (c[2:4], c[4:6])
            u = b - a
            l = np.hypot(*u)
            hf = tree.h / 2 ** tree.K
            z = [0.0, 1.0]
            for ax in (0, 1):
                if abs(u[ax]) > 1e-12:
                    j = np.arange(np.floor(min(a[ax], b[ax]) / hf), np.ceil(max(a[ax], b[ax]) / hf) + 1) * hf
                    z += list((j - a[ax]) / u[ax])
            z = np.unique(np.clip(z, 0, 1))
            z = z[np.r_[True, np.diff(z) > 1e-13]]
            y = (z[:-1, None] + np.diff(z)[:, None] * (t + 1) / 2).ravel()
            n = np.array([-u[1], u[0]]) / l
            x = a + y[:, None] * u
            c_ = tree.locate(a + 0.5 * (z[:-1] + z[1:])[:, None] * u - 1e-09 * n)
            c_ = np.repeat(c_, len(t))
            X = np.r_[X, x]
            W = np.r_[W, (np.diff(z)[:, None] * w / 2).ravel() * l]
            N = np.r_[N, np.tile(n, (len(x), 1))]
            P = np.r_[P, c_]
            Q = np.r_[Q, np.full(len(x), -1)]
    return (X, W, N, P, Q)

class Flux:

    def __init__(f, s, tree, g, o):
        X, W, N, P, Q = edges(s, tree, g)
        on = np.zeros(len(tree.leaf), bool)
        f.o = o
        f.nb = len(o.gl)
        num = np.full(len(tree.leaf), -1)
        num[o.gl] = np.arange(f.nb)
        f.blk = np.repeat(np.arange(f.nb), np.diff(o.gp))
        f.A = np.bincount(f.blk, o.W, f.nb)
        mt = g.mat(X)
        mt = np.where(mt == -2, -1, mt)
        e = f.e = s.ops(tree, g, X, np.ones(len(X)), mat=mt)
        k = e.order
        f.WN = (W[:, None] * N)[k]
        f.p = num[P[k]]
        f.q = np.where(Q[k] >= 0, num[np.maximum(Q[k], 0)], -1)
        assert (f.p >= 0).all()

    def spread(f, v):
        r = np.zeros((f.nb + 1,) + v.shape[1:])
        np.add.at(r, f.p, v)
        np.add.at(r, f.q, -v)
        return r[:-1]

    def grad(f, a):
        o = f.o
        g = o.grad(a)
        d = f.spread(f.e.val(a)[:, :, None] * f.WN[:, None]) - f.mean(g, 0)
        return g + (d / f.A[:, None, None])[f.blk]

    def mean(f, v, div=1):
        r = np.stack([np.bincount(f.blk, f.o.W * v[:, i, j], f.nb) for i in (0, 1) for j in (0, 1)], 1).reshape(-1, 2, 2)
        return r / f.A[:, None, None] if div else r

    def tgrad(f, v):
        m = f.mean(v)
        z = np.concatenate([m, np.zeros((1, 2, 2))])
        d = z[f.p] - z[f.q]
        return f.o.tgrad(v - m[f.blk]) + f.e.tval(np.einsum('qij,qj->qi', d, f.WN))

@G.jit
def _cols(gp, dp, D, n):
    out = np.empty(n, np.int64)
    q = 0
    for g in range(len(gp) - 1):
        for i in range(gp[g], gp[g + 1]):
            for j in range(dp[g], dp[g + 1]):
                out[q] = D[j]
                q += 1
    return out

def sparse(o, grad=True):
    N = len(o.X)
    n = o.n
    ip = np.r_[0, np.cumsum(np.repeat(np.diff(o.dp), np.diff(o.gp)))]
    J = _cols(o.gp, o.dp, o.D, ip[-1])
    Z = sp.csr_matrix((N, n))
    f = lambda v, c, T: sp.hstack([sp.csr_matrix((v, J, ip), (N, n)) if c == 0 else Z, sp.csr_matrix((v, J, ip), (N, n)) if c == 1 else Z, sp.csr_matrix(T)], format='csr')
    return ([f(o.V, c, o.T[:, c]) for c in (0, 1)], [[f((o.Gx, o.Gy)[d], c, o.dT[:, c, d]) for d in (0, 1)] for c in (0, 1)] if grad else None)

def transport(s, tree, g, o, a, rho, dt, fixed, opt, info, ends=()):
    if not opt['transport']:
        return a
    u = o.val(a)
    if not np.abs(u).max() > 0:
        return a
    if LIGHT == 2:
        import mapj
        b_ = s.body[s.rigid[0]]
        Ub_ = a[-o.nU:]
        u = u - mapj.w(np.asarray(o.X), np.asarray(b_['c']), Ub_[:2], float(Ub_[2])) * (np.asarray(o.mat) < 0)[:, None]
    F = Flux(s, tree, g, o)
    V, Gd = sparse(o)
    Ve, _ = sparse(F.e, False)
    nb = F.nb
    k = np.arange(len(F.p))
    Wt = o.W * (np.asarray(o.mat) < 0) if LIGHT else o.W
    w = sp.diags(Wt)
    B = sp.csr_matrix((o.W, (F.blk, np.arange(len(o.W)))), (nb, len(o.W)))
    m = F.q >= 0
    n = len(a)
    P = sp.csr_matrix((n, n))
    M_ = sp.csr_matrix((n, n))
    iA = sp.diags(1 / F.A)
    one = sp.csr_matrix((np.ones(len(o.W)), (np.arange(len(o.W)), F.blk)), (len(o.W), nb))
    for c in (0, 1):
        H = sp.csr_matrix((len(o.W), n))
        for d in (0, 1):
            E = sp.csr_matrix((np.r_[F.WN[:, d], -F.WN[m, d]], (np.r_[F.p, F.q[m]], np.r_[k, k[m]])), (nb, len(k)))
            Cr = iA @ (E @ Ve[c] - B @ Gd[c][d])
            H = H + sp.diags(u[:, d]) @ Gd[c][d]
            P = P + V[c].T @ sp.diags(Wt * u[:, d]) @ one @ Cr
        P = P + V[c].T @ (w @ H)
        M_ = M_ + V[c].T @ (w @ V[c])
    N = rho / 2 * (P - P.T)
    for e, nn in ends:
        Vo, _ = sparse(e, False)
        q = sp.diags(rho / 2 * e.W * (e.val(a) @ nn))
        N = N + Vo[0].T @ (q @ Vo[0]) + Vo[1].T @ (q @ Vo[1])
    if opt.get('chk'):
        v = o.val(a)
        q = o.tval(rho / 2 * np.einsum('qij,qj->qi', F.grad(a), u)) - F.tgrad(rho / 2 * v[:, :, None] * u[:, None, :])
        g1 = F.grad(a)
        print('chk', np.abs(N @ a - q).max(), np.abs(q).max(), np.abs(g1).max(), [np.abs(np.stack([Gd[c][d] @ a for d in (0, 1)], 1) - o.grad(a)[:, c]).max() for c in (0, 1)], [np.abs(V[c] @ a - v[:, c]).max() for c in (0, 1)], [np.abs(Ve[c] @ a - F.e.val(a)[:, c]).max() for c in (0, 1)])
    M_ = rho * M_
    if LIGHT and MTG is not None:
        M_ = (M_ + sp.diags(np.r_[np.zeros(n - len(MTG)), np.diag(MTG)])).tocsr()
    d = M_.diagonal()
    ok = d > 0
    ok[fixed] = False
    i = np.flatnonzero(ok)
    sc = 1 / np.sqrt(d[i])
    D = sp.diags(sc)
    Z = (D @ (M_ + dt / 2 * N).tocsr()[i][:, i] @ D).tocsr()
    Z.sort_indices()
    b = -dt * sc * (N @ a)[i]
    if opt.get('chk'):
        j = np.argsort(-abs(b))[:4]
        print('b', b[j], 'd', d[i[j]], 'dof', i[j] % o.n, 'N', (N @ a)[i[j]], 'least d', np.sort(d[i])[:4])
        el, x = cell_elements(o, np.full(len(o.W), rho), np.zeros((len(o.W), 4, 4)))
        q = Front(el, x, i, sc)
        print('R^-T b', np.linalg.norm(q.lower(b[:, None])), 'E', a @ (M_ @ a), 'area dev', (F.A - (tree.h / 2.0 ** tree.lev[o.gl]) ** 2).max(), 'A least', np.sort(F.A)[:3])
    from pypardiso import PyPardisoSolver
    ps = PyPardisoSolver(mtype=11)
    if not opt['match']:
        for j, v in ((1, 1), (2, 2), (8, 0), (10, 13), (11, 0), (13, 0), (21, 1), (24, 0)):
            ps.set_iparm(j, v)
    y = ps.solve(Z, b)
    r = b - Z @ y
    for _ in range(2):
        y2 = y + ps.solve(Z, r)
        r2 = b - Z @ y2
        if not np.abs(r2).max() < np.abs(r).max():
            break
        y, r = (y2, r2)
    ps.free_memory(everything=True)
    a2 = a.copy()
    a2[i] += sc * y
    info['tres'] = max(info.get('tres', 0), float(np.linalg.norm(r) / np.linalg.norm(b))) if np.linalg.norm(b) > 0 else info.get('tres', 0)
    info['tE'] = max(info.get('tE', 0), abs(float(a2 @ (M_ @ a2)) / float(a @ (M_ @ a)) - 1)) if s.vw @ s.vw == 0 else 0.0
    return a2

def transport_cg(s, tree, g, o, a, rho, dt, fixed, opt, info):
    if not opt['transport'] or not np.abs(o.val(a)).max() > 0:
        return a
    F = Flux(s, tree, g, o)
    u = o.val(a)
    n = len(a)
    el, x = cell_elements(o, np.full(len(o.W), rho), np.zeros((len(o.W), 4, 4)))
    d = np.zeros(n)
    for k, R in el:
        np.add.at(d, k, (R * R).sum(0))
    ok = d > 0
    ok[fixed] = False
    i = np.flatnonzero(ok)
    sc = 1 / np.sqrt(d[i])
    H = Front(el, x, i, sc)
    info['tpiv'] = min(info.get('tpiv', 1), H.mind)

    def N(b):
        v = o.val(b)
        return o.tval(rho / 2 * np.einsum('qij,qj->qi', F.grad(b), u)) - F.tgrad(rho / 2 * v[:, :, None] * u[:, None, :])

    def S(y):
        z = np.zeros(n)
        z[i] = sc * H.upper(y[:, None])[:, 0]
        return dt / 2 * H.lower((sc * N(z)[i])[:, None])[:, 0]
    q = H.lower((-dt * sc * N(a)[i])[:, None])[:, 0]
    b = q - S(q)
    y = np.zeros(len(i))
    r = b
    p = r
    rr = r @ r
    r0 = rr
    k = 0
    while rr > opt['ttol'] ** 2 * r0 and k < 400:
        Ap = p - S(S(p))
        al = rr / (p @ Ap)
        y = y + al * p
        r = r - al * Ap
        r1 = r @ r
        p = r + r1 / rr * p
        rr = r1
        k += 1
    info['tit'] = max(info.get('tit', 0), k)
    a = a.copy()
    a[i] += sc * H.upper(y[:, None])[:, 0]
    return a

def zero_row(o, B):
    Bc = sp.coo_matrix(B)
    r1 = (Bc.row % 3 == 0) & (Bc.col < 2 * o.n)
    cnt = np.bincount(Bc.col[r1], minlength=2 * o.n)
    z = r1.copy()
    z[r1] = cnt[Bc.col[r1]] == 1
    q, inv = o.r[:2]
    cell = np.empty(o.r[3], np.int64)
    cell[inv] = o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[q]]
    P = o.free_faces
    if len(P):
        t = o.t
        H = t.h / 2.0 ** t.lev[cell]
        c = t.ij[cell] * H[:, None]
        tmp = np.empty((20, 2))
        x = np.array([any((Sp.spans(p, a, a + l, b, b + l, tmp) > 0 for p in P)) for (a, b), l in zip(c, H)])
        z &= ~x[Bc.row // 3]
    STEP['zeroed'] = int(z.sum())
    STEP['zmax'] = float(abs(Bc.data[z]).max()) if z.any() else 0.0
    Bc.data[z] = 0.0
    return Bc.tocsr()

def note_pieces(o):
    q, inv, _, nr = o.r
    w = o.W[q]
    A = np.bincount(inv, w, nr)
    cell = np.empty(nr, np.int64)
    cell[inv] = o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[q]]
    f = A / (o.t.h / 2.0 ** o.t.lev[cell]) ** 2
    j = int(np.argmin(f))
    STEP['piece'] = float(f[j])
    STEP['at'] = [float(np.bincount(inv, w * o.X[q, k], nr)[j] / A[j]) for k in (0, 1)]
    STEP['lev'] = int(o.t.lev[cell[j]])

def implicit(o, cm, C, inside, MU, lab, comp, f, b, a0, fr, opt, p0=None, old=None):
    n = len(f)
    nU = o.nU
    B, m = o.rows(lab)
    B = zero_row(o, B) if opt['zero'] else B
    note_pieces(o)
    cr = np.where(inside, 0.0, cm)
    byrow = old is not None and (not opt['direct']) and (not opt['asload'])
    dat = None
    if old is not None and (not byrow):
        f = f + o.tval(cm[:, None] * old[0])
        f[-nU:] += old[1]
    if byrow:
        el, x, project = __import__('soft').cell_rows(o, cr, C)
        dat = project(np.zeros((len(cm), 2, 2, 1)), old[0][:, :, None])
    else:
        el, x = cell_elements(o, cr, C)
    mI = np.einsum('q,qik,qil->kl', np.where(inside, cm, 0) * o.W, o.T, o.T) + MU
    e, V = np.linalg.eigh(mI)
    STEP['mIneg'] = float(e.min() / max(e.max(), 1e-300))
    assert LIGHT or e.min() > -1e-09 * max(e.max(), 1e-300), 'mass of the bodies'
    el.append((n - nU + np.arange(nU), np.sqrt(np.maximum(e, 0))[:, None] * V.T))
    if byrow:
        qU = V.T @ (np.einsum('q,qik,qi->k', np.where(inside, cm, 0) * o.W, o.T, old[0]) + old[1])
        dat.append(np.where(e > 0, qU / np.sqrt(np.where(e > 0, e, 1)), 0)[:, None])
    x = np.concatenate([x, x[:1]])
    A = o.matrix(cm, C) + sp.block_diag([sp.csr_matrix((n - nU,) * 2), MU], format='csr') if opt['direct'] else None
    if LIGHT and old is not None and MTG is not None and UXG is not None:
        assert opt['direct'] and not byrow
        fb_ = MTG.diagonal() > 0
        dl_ = np.where(fb_[:, None] & fb_[None, :], MTG * float(cm.max()) - mI, 0.0) if MXG.any() else 0 * mI
        A = (A + sp.block_diag([sp.csr_matrix((n - nU,) * 2), dl_], format='csr')).tocsr()
        f = f.copy()
        f[-nU:] += dl_ @ UXG
        mI = mI + dl_
        e, V = np.linalg.eigh(mI)
    S = System(A, B, m, comp, free=fr, rows=(el, x))
    blk = np.repeat(np.arange(len(o.gl)), np.diff(o.gp))
    xr = cell_centres(o.t, o.gl[blk[o.r[0]]][np.unique(o.r[1], return_index=True)[1]])
    live = np.array([np.isin(k, S.i, assume_unique=True).any() for k, _ in el])
    L = np.flatnonzero(live)
    x[~live] = x[L[np.arange((~live).sum()) % len(L)]]
    S.xr = xr
    j = np.diff(B.tocsr()[:, S.i].tocsr().indptr).reshape(-1, 3).sum(1) == 0
    S.xr[j] = x[L[np.arange(j.sum()) % len(L)]]
    if opt['direct']:
        a, p = S.direct(f, b, a0)
        S.react = f - A @ a - B.T @ p
        S.iters, S.ok, S.least, res = (0, S.res < 1e-06, 0.0, S.res)
        S.free()
    else:
        a, p = S.spd(b, a0, f, r=opt['r'], stop=opt['stop'], p0=p0, rows=(el, x) if dat is None else (el, x, dat))
        S.react = S.react.reshape(-1)
        res = 0.0
    return (a, p, dict(react=S.react, iters=int(S.iters), ok=bool(S.ok), least=float(S.least), n=len(S.i), res=float(res), B=B, m=m))

def run(case, pose, **kw):
    if any((B.get('kind') == 'soft' for B in case['bodies'])):
        import softmove
        return softmove.run(case, pose, **kw)
    opt = {**OPT, **kw}
    threads(int(opt['threads']))
    t0 = time.time()
    dt = float(opt['dt'] or case['dt'])
    steps = int(opt['steps'] or round(case['T'] / dt))
    s = Moving(case, pose, opt)
    f = s.f
    Sp.ARM = opt['arm']
    rho = float(case.get('rho', 1.0))
    quasi = case['eq'] == 'quasi'
    mu = opt['mu']
    nU = 3 * s.nr + 1
    W0 = [dict(b, curves=list(b['curves'])) for b in s.body]
    ths = [0.0] * len(s.body)
    info = {}
    k3 = lambda i: slice(3 * i, 3 * i + 3)
    pz, shape = (case.get('pose'), case.get('shape'))
    free = [bool(case['bodies'][b].get('free')) for b in s.rigid]
    Vb = f.v(case.get('drift', (0.0, 0.0))) if case.get('box_moves') else np.zeros(2)
    T = dt * steps
    lo = np.minimum(s.lo, s.lo + Vb * T)
    hi = np.maximum(s.hi, s.hi + Vb * T)
    th0 = pz(0.0)[1] if pz else 0.0
    c0 = [b['c'].copy() for b in W0]
    box0 = s.box
    opn0 = s.open

    def place(st, t):
        B = []
        for i, b in enumerate(s.rigid):
            if shape:
                B.append(dict(W0[b], curves=[G.turn(q, f.a, f.o) for q in arcs(shape(t), opt['arcs'])]))
                continue
            if free[i]:
                c, th = st[i]
            elif pz and i == 0:
                z = pz(t)
                c, th = (f.X(z[0]), z[1] - th0)
            else:
                c, th = (c0[b], 0.0)
            B.append(dict(W0[b], curves=[G.move(q, c0[b], c, th) for q in W0[b]['curves']], c=np.asarray(c), th=th))
        d = Vb * t
        return (B, [(np.concatenate([G.move(q[k:k + 1], np.zeros(2), d, 0.0) for k in range(len(q))]), v) for q, v in box0])

    def build(B, X):
        s.body, s.box = (B, X)
        g = s.geom()
        C = s.cells(ext=(lo, hi))
        return (g, Sp.Tree(C, opt['h']))

    def ops_(g, tr, extra=None, both=None):
        Z = Sp.quadrature(both or tr, g, opt['qtol'], int(opt['ng']), extra=() if extra is None else (extra,), inside=not quasi)
        return s.ops(tr, g, Z[0], Z[1], mat=Z[3], F=Z[4]) if both is not None and both is not tr else s.ops(tr, g, *Z)

    def ops(g, tr, extra=None, both=None):
        o = ops_(g, tr, extra, both)
        if Sp.FACE:
            assert tr.K == 0
            X, W, N, leaf, m, F = Sp.sides(tr, g, int(opt['ng']))
            o.fa = (s.ops(tr, g, X, W, leaf, m, F), N[:, 0], N[:, 1])
        return o

    def given(t, st):
        U = np.zeros(nU)
        U[-1] = 1.0
        if shape:
            U[0] = 1.0
            return U
        if pz:
            z = pz(t)
            U[:2], U[2] = (f.v(z[2]), z[3])
        return U
    fr3 = np.zeros(nU, bool)
    MX = np.zeros((nU, nU))
    area = []
    fo = np.zeros(nU)
    for i, b in enumerate(s.rigid):
        m = [G.area_moments(q) for q in s.body[b]['curves']]
        A = sum((z[0] for z in m))
        J = sum((z[2] + z[0] * ((z[1] - s.body[b]['c']) ** 2).sum() for z in m))
        area.append((A, J))
        if free[i]:
            q = case['bodies'][b]
            fr3[k3(i)] = True
            MX[k3(i), k3(i)] = np.diag([q['mass'], q['mass'], q['inertia']]) - rho * np.diag([A, A, J])
            fo[3 * i:3 * i + 2] = f.v(q.get('force', (0.0, 0.0)))
    MX_ = np.zeros((nU, nU))
    for i in range(s.nr):
        j = np.arange(3 * i, 3 * i + 3)
        MX_[j, j] = np.diag(MX[k3(i), k3(i)]) if MX[k3(i), k3(i)].ndim == 2 else MX[j, j]
    MX = MX_
    global MXG, MTG, UXG
    MXG = MX
    MTG = np.zeros((nU, nU))
    for i in range(s.nr):
        if free[i]:
            MTG[k3(i), k3(i)] = MX[k3(i), k3(i)] + rho * np.diag([area[i][0], area[i][0], area[i][1]])
    st = [(s.body[b]['c'].copy(), 0.0) for b in s.rigid]
    own = lambda t: {0: (lambda x: case['surface_velocity'](x, t), None)} if shape else {}
    s.own = own(0.0)
    B0, X0 = place(st, 0.0)
    g, tr = build(B0, X0)
    rec = dict(motion='-', h=opt['h'], dt=dt, pose=list(map(float, pose)), K_max=int(opt['K_max']))
    lev, nun, its, ok, least, res = ([tr.K], [], [], True, 1.0, 0.0)
    cap = s.stop['cells']
    import types
    out = types.SimpleNamespace(F=[], T=[], t=[], c=[], th=[], U=[], Om=[], E=[], W=[], F2=[], diag=[])
    tm = dict(quad=0.0, trans=0.0, solve=0.0)

    def spec(o):
        ins = o.mat >= 0
        return (ins, np.where(ins, -1, 0), M.dev(np.where(ins, 0.0, mu)))
    a = o = None
    n0 = 0
    KEEP = ('lev', 'nun', 'its', 'ok', 'least', 'res', 'cap')
    K = lambda o, a: float(rho / 2 * (o.W @ (o.val(a) ** 2).sum(1)) + 0.5 * a[-nU:] @ MX @ a[-nU:])
    if LIGHT:
        K = lambda o, a: float(rho / 2 * ((o.W * (np.asarray(o.mat) < 0)) @ (o.val(a) ** 2).sum(1)) + 0.5 * a[-nU:] @ MTG @ a[-nU:])
    PM = lambda o, a, U: [float(rho * (o.W @ o.val(a)[:, 0]) + MX[0, 0] * U[0]), float(rho * (o.W @ o.val(a)[:, 1]) + MX[1, 1] * U[1])]
    if LIGHT:
        PM = lambda o, a, U: [float(rho * ((o.W * (np.asarray(o.mat) < 0)) @ o.val(a)[:, j]) + MTG[j, j] * U[j]) for j in (0, 1)]
    if opt['load']:
        z = np.load(opt['load'])
        m = json.loads(str(z['meta']))
        assert m['dt'] == dt and m['pose'] == rec['pose'], 'another run'
        n0 = m['n']
        lev, nun, its, ok, least, res, cap = (m[k] for k in KEEP)
        info = m['info']
        vars(out).update(m['out'])
        st = [(q[:2].copy(), float(q[2])) for q in z['st']]
        stp = [(q[:2].copy(), float(q[2])) for q in z['stp']]
        if not quasi:
            a = z['a']
            s.own = own(m['tep'])
            go, tro = build(*place(stp, m['tep']))
            s.own = own(m['te'])
            g, tr = build(*place(st, m['te']))
            o = ops(g, tr, go, Sp.union(tr, tro))
    elif not quasi:
        o = ops(g, tr)
        a = np.zeros(2 * tr.n + nU)
        a[-nU:] = given(0.0, st)
        if 'V0' in case:
            u0 = f.v(__import__('cases25').start_velocity(case, f.x(o.X))) if 'start_velocity' not in case else f.v(case['start_velocity'](f.x(o.X)))
            U0 = np.zeros(nU)
            U0[:2], U0[2] = (f.v(case['V0']), case['Om0'])
            o.free_faces = g.P[g.own < 0]
            ins, lab, _ = spec(o)
            fr = np.ones(len(a), bool)
            fr[-nU:] = fr3
            q = np.zeros(len(a))
            a0 = np.zeros(len(a))
            a0[-nU:] = np.where(fr3, 0, a[-nU:])
            a, p, z = implicit(o, np.full(len(o.W), rho), np.zeros((len(o.W), 4, 4)), ins, MX, lab, None, q, np.zeros(3 * o_rows(o, lab)), a0, fr, opt, old=(u0, MX @ U0))
            ok &= z['ok']
            its.append(z['iters'])
        elif 'drift' in case:
            for i in range(s.nr):
                a[2 * tr.n + 3 * i:2 * tr.n + 3 * i + 2] = f.v(case['drift'])
        out.E.append(K(o, a))
    te, last = (0.0, int(opt.get('upto') or steps))
    steps = min(steps, last)
    if opt['load']:
        te = m['te']
    for n in range(n0, steps):
        if opt['only'] is not None and n not in opt['only']:
            assert quasi and (not any(free))
            continue
        gc.collect()
        stp, tep = (st, te)
        t = (n + 1) * dt
        tq = time.time()
        Uo = np.zeros(nU) if a is None else a[-nU:].copy()
        if not quasi:
            ap = transport(s, tr, g, o, a, rho, dt, np.array([len(a) - 1]), opt, info)
        tm['trans'] += time.time() - tq
        tq = time.time()
        if quasi:
            te = t - dt / 2 if pz else t
        else:
            te = t
            st = [(c + dt * Uo[3 * i:3 * i + 2], th + dt * Uo[3 * i + 2]) for i, (c, th) in enumerate(st)]
        go, tro, so = (g, tr, dict(body=s.body, own=s.own, box=s.box))
        s.own = own(te)
        B1, X1 = place(st, te)
        g, tr = build(B1, X1)
        both = tr if quasi else Sp.union(tr, tro)
        on = ops(g, tr, None if quasi else go, both)
        N = 2 * tr.n
        on.free_faces = g.P[g.own < 0]
        ins, lab, C = spec(on)
        lev.append(tr.K)
        cap = max(cap, s.stop['cells'])
        a0 = np.zeros(N + nU)
        a0[-nU:] = given(te, st)
        a0[N:][fr3] = 0
        fr = np.ones(N + nU, bool)
        fr[-nU:] = fr3
        q = np.zeros(N + nU)
        q[-nU:] += fo
        P = (case.get('P_left'), case.get('P_right'))
        for name, v in s.endload(tr, g).items():
            pv = case.get('P_' + name, 0.0)
            q -= (pv(te) if callable(pv) else pv) * v
        if not quasi:
            new = dict(body=s.body, own=s.own)
            s.body, s.own = (so['body'], so['own'])
            mt = go.mat(on.X)
            mt[mt == -2] = -9
            if Sp.PIECE == 2:
                mt = on.mat
            up = s.at(tro, go, on.X, ap, mat=mt)
            Ux = Uo
            led = dict(E0=K(o, a), P0=PM(o, a, a[-nU:]), E1=K(o, ap) if LIGHT else float(rho / 2 * (o.W @ (o.val(ap) ** 2).sum(1)) + 0.5 * Uo @ MX @ Uo), P1=PM(o, ap, ap[-nU:] if LIGHT else Uo))
            if LIGHT:
                Ux = ap[-nU:].copy()
                inn = on.mat >= 0
                up[inn] = np.einsum('qik,k->qi', on.T[inn], Ux)
                mo = go.mat(on.X)
                born = np.flatnonzero((on.mat < 0) & (mo >= 0)) if LIGHT == 1 else np.zeros(0, int)
                if LIGHT == 2:
                    import mapj
                    assert opt['h'] == 1.0 and s.nr == 1
                    b0, b1 = (so['body'][s.rigid[0]], new['body'][s.rigid[0]])
                    fl_ = np.flatnonzero(on.mat < 0)
                    ft_ = mapj.step(on.X[fl_], 0.5 * (np.asarray(b0['c']) + np.asarray(b1['c'])), Uo[:2], float(Uo[2]), -dt)
                    mf_ = go.mat(ft_)
                    led['feet_in_solid'] = int((mf_ >= 0).sum())
                    led['sweeps'] = int(mapj.step.last[0])
                    led['mapres'] = float(mapj.step.last[1])
                    mf_[mf_ >= 0] = -1
                    up[fl_] = s.at(tro, go, ft_, ap, mat=mf_)
                led['born'] = int(len(born))
                led['push'] = 0
                if len(born):
                    x = on.X[born].copy()
                    todo = np.ones(len(born), bool)
                    bb = mo[born]
                    for it in range(100000):
                        for b in np.unique(bb[todo]):
                            i_ = list(s.rigid).index(b) if b in list(s.rigid) else int(b)
                            b0, b1 = (so['body'][s.rigid[i_]], new['body'][s.rigid[i_]])
                            dth = b1['th'] - b0['th']
                            cs_, sn_ = (np.cos(dth), np.sin(dth))
                            k_ = todo & (bb == b)
                            d_ = x[k_] - b0['c']
                            x[k_] = b1['c'] + np.stack([cs_ * d_[:, 0] - sn_ * d_[:, 1], sn_ * d_[:, 0] + cs_ * d_[:, 1]], 1)
                        m_ = go.mat(x)
                        todo = m_ >= 0
                        bb = np.where(todo, m_, bb)
                        if not todo.any():
                            break
                    led['push'] = it + 1
                    up[born] = s.at(tro, go, x, ap, mat=np.full(len(x), -1))
            if LIGHT:
                wf_ = on.W * (np.asarray(on.mat) < 0)
                led['E2'] = float(rho / 2 * (wf_ @ (up ** 2).sum(1)) + 0.5 * Ux @ MTG @ Ux)
                led['P2'] = [float(rho * (wf_ @ up[:, j]) + MTG[j, j] * Ux[j]) for j in (0, 1)]
            else:
                led['E2'] = float(rho / 2 * (on.W @ (up ** 2).sum(1)) + 0.5 * Ux @ MX @ Ux)
                led['P2'] = [float(rho * (on.W @ up[:, 0]) + MX[0, 0] * Ux[0]), float(rho * (on.W @ up[:, 1]) + MX[1, 1] * Ux[1])]
            global UXG
            UXG = Ux
            LEDGER.append(led)
            if Sp.PIECE == 2 and (not SKIP):
                Z = [Sp.swept(b0['curves'], b0['c'], b1['c'], b1['th'] - b0['th'], tr.h / 2.0 ** max(tr.K, tro.K), int(opt['ng'])) for b0, b1 in ((so['body'][b], new['body'][b]) for b in s.rigid)]
                Xs, Ws = (np.concatenate(z) for z in zip(*Z))
                bs = np.repeat(s.rigid, [len(z[1]) for z in Z])
                if len(Ws):
                    k = Ws != 0
                    Xs, Ws, bs = (Xs[k], Ws[k], bs[k])
                    dv = s.at(tro, go, Xs, ap, mat=bs) - s.at(tro, go, Xs, ap, mat=np.full(len(Xs), -1))
                    s.body, s.own = (new['body'], new['own'])
                    ms = g.mat(Xs)
                    ms[ms == -2] = -1
                    w = s.ops(tr, g, Xs, Ws, mat=ms)
                    q += w.tval(rho / dt * dv[w.order])
                    Sp.CNT['sw'] = len(Ws)
            s.body, s.own = (new['body'], new['own'])
            old = (up, MX @ Ux / dt)
        if LEDGER:
            LEDGER[-1]['mIneg'] = None
        tm['quad'] += time.time() - tq
        tq = time.time()
        nr = o_rows(on, lab)
        an, p, z = implicit(on, np.full(len(on.W), 0.0 if quasi else rho / dt), C, ins, MX / dt if not quasi else 0 * MX, lab, None, q, np.zeros(3 * nr), a0, fr, opt, old=None if quasi else old)
        tm['solve'] += time.time() - tq
        out.diag.append([z['least'], int(z['iters']), STEP['piece'], *f.x(np.array(STEP['at'])).tolist(), STEP['lev'], tr.K, STEP.get('zeroed', 0), STEP.get('zmax', 0.0)])
        ok &= z['ok']
        its.append(z['iters'])
        least = min(least, z['least'])
        res = max(res, z['res'])
        nun.append(z['n'])
        Un = an[-nU:]
        R = z['react'][-nU:]
        for i in range(s.nr):
            mI = 0.0 if quasi or shape else rho * np.array([area[i][0]] * 2 + [area[i][1]]) * (Un - Uo)[k3(i)] / dt
            if i == 0:
                Fl = R[k3(i)] + mI if not free[i] else MX[k3(i), k3(i)].dot((Un - Uo)[k3(i)]) / dt + mI - fo[k3(i)]
                out.F.append(f.w(Fl[:2]).tolist())
                out.T.append(float(Fl[2]))
                out.t.append(t - dt / 2)
        if quasi:
            st = [(c + dt * Un[3 * i:3 * i + 2], th + dt * Un[3 * i + 2]) if free[i] else (c, th) for i, (c, th) in enumerate(st)]
        c, th = st[0] if s.nr else (np.zeros(2), 0.0)
        out.c.append(f.x(c).tolist())
        out.th.append(float(th))
        out.U.append(f.w(Un[:2]).tolist())
        out.Om.append(float(Un[2]))
        if LEDGER and 'E3' not in LEDGER[-1]:
            LEDGER[-1].update(work=float(dt * fo[:nU - 1] @ an[-nU:-1]), mIneg=STEP.get('mIneg'), diss=float(dt * mu * 0.5 * ((on.W * (np.asarray(on.mat) < 0)) @ ((on.grad(an) + on.grad(an).transpose(0, 2, 1)) ** 2).sum((1, 2)))), E3=K(on, an), P3=PM(on, an, an[-nU:]), U=an[-nU:-1].tolist(), Us=np.asarray(Ux)[:-1].tolist())
        a, o = (an, on)
        if quasi and free[0]:
            B1, _ = place(st, t)
            w = [q for q, v in s.box][0]
            q = np.concatenate(B1[0]['curves'])
            out.E.append(min((wall_gap(q, l) for l in w)))
        elif not quasi:
            out.E.append(K(o, a))
            out.W.append(float(-dt * R[:nU - 1] @ Un[:nU - 1]) if not any(free) else 0.0)
        if opt.get('log') and n % int(opt['log']) == 0:
            print(n, round(t, 4), 'F', np.round(out.F[-1], 5), 'T', round(out.T[-1], 5), 'E', out.E[-1:], 'lev', tr.K, 'pts', len(on.W), 'n', nun[-1], 'it', its[-1], z['ok'], '%.0e %.0e' % (least, res), info, {k: round(v, 1) for k, v in tm.items()}, round(time.time() - t0), flush=True)
        if opt['budget'] and time.time() - t0 > opt['budget']:
            steps = n + 1
            break
    if opt['save']:
        S_ = lambda st: np.array([[*c, th] for c, th in st]).reshape(-1, 3)
        v = dict(lev=lev, nun=nun, its=its, ok=ok, least=least, res=res, cap=cap)
        np.savez_compressed(opt['save'], a=np.zeros(0) if a is None else a, st=S_(st), stp=S_(stp), meta=json.dumps(dict(n=steps, dt=dt, pose=rec['pose'], te=te, tep=tep, info=info, out=vars(out), **v), default=float))
    import resource
    rec['diag'] = out.diag
    rec.update(levels=int(max(lev)), levels_least=int(min(lev)), unknowns=int(max(nun)), capped=int(cap), capped_at=[], spd=not opt['direct'], iters=max(its), iters_mean=float(np.mean(its)), stop_reached=bool(ok), least_pivot=float(least), residual=float(res), transport_residual=info.get('tres', 0), transport_energy=info.get('tE', 0), steps=steps, seconds=round(time.time() - t0, 1), peak_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1000000.0, 2), t=out.t)
    if quasi and free[0]:
        rec.update(t=[(n + 1) * dt for n in range(steps)], gap=out.E, U=out.U)
    elif quasi:
        rec.update(F=out.F, T=out.T)
    elif shape:
        tot = float(np.sum(out.W))
        rec.update(t=[(n + 1) * dt for n in range(steps)], E=out.E, W=out.W, W_total=tot, system='fluid+body', work_from='reaction')
    elif any(free) and 'drift' not in case:
        rec.update(t=[(n + 1) * dt for n in range(steps)], t_force=out.t, c=out.c, th=out.th, U=out.U, Om=out.Om, E=out.E, W=[0.0] * steps)
    else:
        rec.update(F=out.F, T=out.T, E=out.E, W=out.W, F_steps=out.F, T_steps=out.T, U=out.U)
    return [rec]

def o_rows(o, lab):
    g = np.repeat(np.arange(len(o.gl)), np.diff(o.gp))
    q = lab >= 0
    return len(np.unique(g[q] * (lab.max() + 2) + lab[q]))

def wall_gap(q, l):
    n = l[4:6] - l[2:4]
    n = np.array([n[1], -n[0]]) / np.hypot(*n)
    z = np.inf
    for p in q:
        if p[0] == 0:
            z = min(z, (p[2:4] - l[2:4]) @ n, (p[4:6] - l[2:4]) @ n)
            continue
        c = (p[2:4] - l[2:4]) @ n
        m = np.arctan2(-n[1], -n[0])
        m = p[5] + (m - p[5]) % (2 * np.pi)
        z = min(z, *(c + p[4] * (np.cos(a) * n[0] + np.sin(a) * n[1]) for a in (p[5], p[6])), c - p[4] if m <= p[6] else np.inf)
    return float(z)
