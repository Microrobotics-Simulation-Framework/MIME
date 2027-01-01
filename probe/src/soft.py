"""One soft round body (a second fluid K times stiffer) with or without the wall z = 0. Inside: A = S. Outside: A = w (S + grad phi) + g T + (1 - w) T_0.
S: one split-cubic table through inside and coat. Way D: exact (ball, egg) or a split-cubic table fed at the corners (and sides). Answer: speeds by unit loads on the matter."""
import numpy as np, sys, time, json
from at3 import J, I3, LC, h3, h5, octa, rot, Body, Scene, rows, rowsv, told
from wf import WF, EDGE
import chol

class Shape:
    """egg, then bent: (x, y, z) -> (x + c1 z^2, y + c2 x^2, z): volume kept. Body frame = scene frame turned by Q"""
    def __init__(s, ax, Q=I3, c=(0., 0.)): s.a = np.array(ax, float); s.Q = np.array(Q, float); s.k = c; s.round = len(set(ax)) == 1 and not any(c)
    def fwd(s, p): x, y, z = p.T; x1 = x + s.k[0] * z * z; return np.stack([x1, y + s.k[1] * x1 * x1, z], 1)
    def inv(s, q): x1, y1, z = q.T; return np.stack([x1 - s.k[0] * z * z, y1 - s.k[1] * x1 * x1, z], 1)
    def jac(s, p):
        n = len(p); A = np.tile(I3, (n, 1, 1)); A[:, 0, 2] = 2 * s.k[0] * p[:, 2]; x1 = p[:, 0] + s.k[0] * p[:, 2] ** 2; B = np.tile(I3, (n, 1, 1)); B[:, 1, 0] = 2 * s.k[1] * x1; return B @ A
    def surf(s, u):
        """places and normals (scene axes) for unit directions u"""
        y = u * s.a; m = u / s.a; F = s.jac(y); n = np.linalg.solve(F.transpose(0, 2, 1), m[..., None])[..., 0]; n /= np.linalg.norm(n, axis=1)[:, None]; return s.fwd(y) @ s.Q.T, n @ s.Q.T
    def level(s, x): return ((s.inv(x @ s.Q) / s.a) ** 2).sum(-1) - 1         # nought on the skin
    def low(s):
        from scipy.optimize import minimize
        r = min((minimize(lambda t: s.surf(np.array([[np.sin(t[0]) * np.cos(t[1]), np.sin(t[0]) * np.sin(t[1]), np.cos(t[0])]]))[0][0, 2], [a, b], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-14, maxiter=2000)) for a in (2., 2.7) for b in (0.3, 2.4, 4.5)), key=lambda r: r.fun)
        t = r.x; return s.surf(np.array([[np.sin(t[0]) * np.cos(t[1]), np.sin(t[0]) * np.sin(t[1]), np.cos(t[0])]]))[0][0]
    def foot(s, x):
        """foot on the skin of points x [n,3]: place, normal (Newton on (x - y) x n = 0 through directions)"""
        u = s.inv(x @ s.Q) / s.a; u /= np.linalg.norm(u, axis=1)[:, None]
        for _ in range(50):
            y, n = s.surf(u); r = x - y; e1 = np.cross(n, I3[np.argmin(abs(n), 1)]); e1 /= np.linalg.norm(e1, axis=1)[:, None]; e2 = np.cross(n, e1)
            t1 = np.cross(u, I3[np.argmin(abs(u), 1)]); t1 /= np.linalg.norm(t1, axis=1)[:, None]; t2 = np.cross(u, t1)
            f = np.stack([(r * e1).sum(1), (r * e2).sum(1)], 1); h = 1e-6; Jm = np.zeros((len(x), 2, 2)); sD = (r * n).sum(1)[:, None]
            for k, t in enumerate((t1, t2)):
                v = u + h * t; v /= np.linalg.norm(v, axis=1)[:, None]; y2, n2 = s.surf(v); g = x - y2; g = g - sD * (n2 - n) * 0 - 0; d = (y2 + sD * n2 - y - sD * n) / h; Jm[:, 0, k] = (d * e1).sum(1); Jm[:, 1, k] = (d * e2).sum(1)
            st = np.linalg.solve(Jm, f[..., None])[..., 0]; L = np.abs(st).max(1); st *= np.minimum(1, .3 / np.maximum(L, 1e-300))[:, None]; u = u + st[:, :1] * t1 + st[:, 1:] * t2; u /= np.linalg.norm(u, axis=1)[:, None]
            if L.max() < 1e-12: break
        y, n = s.surf(u); return y, n, ((x - y) * n).sum(1)

class SoftBody(Body):
    def __init__(s, c, sh, K, n=3, layers=(.25,), b=(.15, .6), turn=0, inner=(.5,), way='exact', sides='exact', mob=1.):
        s.c = np.array(c, float); s.sh = sh; s.K = K; s.b = b; s.a = sh.a; s.Q = sh.Q; s.way = way; s.ball = sh.round
        V, F = octa(n); V = V @ rot(np.random.default_rng(turn)).T; nv = len(V)
        if mob != 1:                                         # corners drawn together at the lowest place, facets stay even in shape
            z = -V[:, 2]; q = V[:, :2] / (1 + z)[:, None] / mob; r2 = (q * q).sum(1); V = np.concatenate([2 * q, -(1 - r2)[:, None]], 1) / (1 + r2)[:, None]
        y, nr = sh.surf(V); out = b[1]
        for _ in range(60):
            Z = y + out * nr; mid = np.concatenate([Z[F].mean(1)] + [.5 * (Z[F[:, i]] + Z[F[:, (i + 1) % 3]]) for i in range(3)])
            if sh.foot(mid)[2].min() > b[1] + .01: break
            out += .02
        lev = [0.] + list(layers) + [out]; s.lev = lev
        P = [y + d * nr for d in lev] + [y * q for q in inner] + [np.zeros((1, 3))]; P = np.concatenate(P); T = []; nl = len(lev); s.din = []
        for f in np.sort(F, 1):
            for l in range(nl - 1): a, bb, cc = f + l * nv; A, B, C = f + (l + 1) * nv; T += [[a, bb, cc, C], [a, bb, B, C], [a, A, B, C]]
        s.ncoat = len(T)
        for f in np.sort(F, 1):
            L = [f] + [f + (nl + k) * nv for k in range(len(inner))]
            for p, q in zip(L[:-1], L[1:]): a, bb, cc = p; A, B, C = q; T += [[a, bb, cc, C], [a, bb, B, C], [a, A, B, C]]
            T.append(list(L[-1]) + [len(P) - 1])
        s.skin = y; s.F = F; s.w = WF(s.c + P, np.array(T)); s.nT = s.w.ndof
        if way == 'table':
            q = np.zeros(s.nT); npt = nl * nv
            for l, d in enumerate(lev): i = np.arange(nv) + l * nv; q[4 * i] = d; q[4 * i[:, None] + 1 + np.arange(3)] = nr
            w = s.w; nP = len(P); un = {}                       # sides: the two free slopes at the middle
            E = np.array([[w.T[t][list(e)] for e in EDGE] for t in range(len(w.T))]).reshape(-1, 2); ue = np.unique(E, axis=0)
            ok = (ue < npt).all(1); m = .5 * (P[ue[:, 0]] + P[ue[:, 1]]); g = np.zeros((len(ue), 3))
            if sides == 'exact': g[ok] = sh.foot(m[ok])[1]
            else: g[ok] = nr[ue[ok, 0] % nv] + nr[ue[ok, 1] % nv]; g[ok] /= np.linalg.norm(g[ok], axis=1)[:, None]
            d = P[ue[:, 1]] - P[ue[:, 0]]; th = d / np.linalg.norm(d, axis=1)[:, None]; ref = np.eye(3)[np.argmin(np.abs(th), 1)]; n1 = np.cross(th, ref); n1 /= np.linalg.norm(n1, axis=1)[:, None]; n2 = np.cross(th, n1)
            q[4 * nP::2] = (g * n1).sum(1); q[4 * nP + 1::2] = (g * n2).sum(1); s.q = q
    def way_at(s, x, tt):
        t, u = tt // 12, tt % 12; N, G, H = s.w.eval(t, u, x); c = s.q[s.w.dof[t]]; return J(np.einsum('nm,nm->n', N, c), np.einsum('nma,nm->na', G, c), np.einsum('nmab,nm->nab', H, c))
    def dist2(s, x, tt):
        if s.way == 'table':
            D = J(np.full(len(x), 1e3), np.zeros((len(x), 3)), np.zeros((len(x), 3, 3))); m = np.nonzero(tt >= 0)[0]
            if len(m): d = s.way_at(x[m], tt[m]); D.v[m], D.g[m], D.h[m] = d.v, d.g, d.h
            return D
        if s.ball: return s.dist(x)
        assert not any(s.sh.k); return s.dist(x)

class SoftScene(Scene):
    def __init__(s, b, wall, **k):
        k.setdefault('phi', 'no'); super().__init__([b], wall, **k); s.b = b; s.or_ = 7 * b.nT; s.N = s.or_ + 3 * s.R.ndof; s.ns = 1
    def ray(s, b, others, d, gx, gw, w, far):
        L = s.L; end = 1e9
        for i in range(3):
            if d[i] > 1e-14: end = min(end, (L - b.c[i]) / d[i])
            if d[i] < -1e-14: end = min(end, ((0. if s.wall and i == 2 else -L) - b.c[i]) / d[i])
        Ai = b.w.Ai.reshape(-1, 4, 4); A = Ai[:, :, :3] @ b.c + Ai[:, :, 3]; Bq = Ai[:, :, :3] @ d; fl = np.abs(Bq) < 1e-11; bad = (fl & (A < -1e-11)).any(1); Bq = np.where(fl, 0., Bq)
        with np.errstate(divide='ignore', invalid='ignore'): r = np.where(fl, 0., -A / Bq)
        lo = np.where(Bq > 0, r, -np.inf).max(1); hi = np.where(bad, -np.inf, np.where(Bq < 0, r, np.inf).min(1)); lo = np.maximum(lo, 0); k = np.nonzero(np.minimum(hi, end) > lo + 1e-12)[0]; lo, hi = lo[k], hi[k]
        if b.way == 'table':
            co = k // 12 < b.ncoat; kc, lc, hc = k[co], lo[co], hi[co]; o = np.argsort(lc); kc, lc, hc = kc[o], lc[o], hc[o]
            f = lambda y: (lambda j: b.way_at(b.c + y[:, None] * d, kc[j]).v)(np.clip(np.searchsorted(lc, y, 'right') - 1, 0, len(kc) - 1)); a0, a1 = lc[0], hc.max()
        elif b.ball: f = lambda y: y - b.a[0]; a0, a1 = 0., 3.
        else: f = lambda y: b.dist(b.c + y[:, None] * d).v; a0, a1 = .3, 5.
        def root(lev):
            y = np.linspace(a0 + 1e-9, min(a1 - 1e-9, end), 25); D = f(y) - lev; q = np.nonzero((D[:-1] <= 0) & (D[1:] > 0))[0]
            if not len(q):
                return a0 if D[0] > 0 else None
            q = q[0]; p, z = y[q], y[q + 1]
            for _ in range(44):
                m = .5 * (p + z)
                if f(np.array([m]))[0] - lev > 0: z = m
                else: p = m
            return .5 * (p + z)
        s0 = root(0.); cut = [q for q in (root(b.b[0]), root(b.b[1])) if q is not None]
        br = [0, s0, end] + cut + list(lo) + list(hi); x = s0 + .3
        while x < end: br.append(x); x *= far
        if end - s0 < 1.: br += list(s0 + (end - s0) * np.array([1 / 3, 2 / 3]))
        br = np.unique(np.clip(br, 0, end)); br = br[np.concatenate([[True], np.diff(br) > 1e-11])]; p, q = br[:-1], br[1:]; mid = .5 * (p + q)
        y = (mid[:, None] + .5 * (q - p)[:, None] * gx).ravel(); ww = (.5 * (q - p)[:, None] * gw).ravel() * y * y * w; tt = -np.ones((len(mid), 2), int)
        M = np.maximum(lo - mid[:, None], mid[:, None] - hi); a = M.min(1) < 1e-7; tt[a, 0] = k[M.argmin(1)[a]]; tt[:, 1] = mid < s0; return b.c + y[:, None] * d, ww, np.repeat(tt, len(gx), 0)
    def weights2(s, x, tt):
        n = len(x); b = s.b; D = b.dist2(x, tt); one = J(np.ones(n), np.zeros((n, 3)), np.zeros((n, 3, 3))); t = (D + (-b.b[0])) * (1 / (b.b[1] - b.b[0])); m = (t.v > 0) & (t.v < 1); f = 1 - h5(J(np.clip(t.v, 0, 1), t.g * m[:, None], t.h * m[:, None, None])); s.D = D
        if s.wall: z = J(x[:, 2], np.tile(I3[2], (n, 1)), np.zeros((n, 3, 3))); H = D + z; t = D / H; w = f * (1 - h3(t)); g = f * D * D * (1 - t) * (1 - t) / H
        else: w = f; g = f * D * D
        return w, g, 1 - w
    def B_of(s, x, tt, a=0.):
        L = []; b = s.b; n = len(x); mul = lambda al, N, G, H: (al.v[:, None, None] * G + al.g[:, None, :] * N[:, :, None], al.v[:, None, None, None] * H + (al.g[:, None, :, None] * G[:, :, None, :]) + (al.g[:, None, None, :] * G[:, :, :, None]) + al.h[:, None] * N[:, :, None, None])
        if tt[0, 1]:                                         # matter
            t, u = tt[:, 0] // 12, tt[:, 0] % 12; N, G, H = b.w.eval(t, u, x); R = rows(H, G, a); return [(np.arange(n), (4 + k) * b.nT + b.w.dof[t], R[..., k]) for k in range(3)], None
        w, g, w0 = s.weights2(x, tt[:, 0]); m = np.nonzero(tt[:, 0] >= 0)[0]; m = m[w.v[m] != 0] if len(m) else m
        if len(m):
            t, u = tt[m, 0] // 12, tt[m, 0] % 12; N, G, H = b.w.eval(t, u, x[m]); sub = lambda q: J(q.v[m], q.g[m], q.h[m]); id = b.w.dof[t]; wi = sub(w)
            g1, h1 = mul(wi, N, G, H); R = rows(h1, g1, a); L += [(m, (4 + k) * b.nT + id, R[..., k]) for k in range(3)]
            if s.T == 'yes': g1, h1 = mul(sub(g), N, G, H); R = rows(h1, g1, a); L += [(m, k * b.nT + id, R[..., k]) for k in range(3)]
            if s.phi == 'yes': dU = np.einsum('ijk,njl,nmk->nmil', LC, wi.h, G, optimize=True) + np.einsum('ijk,nj,nmkl->nmil', LC, wi.g, H, optimize=True); U = np.einsum('ijk,nj,nmk->nmi', LC, wi.g, G, optimize=True); L.append((m, 3 * b.nT + id, rowsv(dU, U, a)))
        m = np.nonzero((np.abs(w0.v) + np.abs(w0.g).sum(1)) > 0)[0]
        if len(m):
            N, G, H, id = s.R.eval(x[m], s.R.cell(x[m])); g1, h1 = mul(J(w0.v[m], w0.g[m], w0.h[m]), N, G, H); R = rows(h1, g1, a); L += [(m, s.or_ + k * s.R.ndof + id, R[..., k]) for k in range(3)]
        return L, None
    def assemble(s, X, W, TT, chunk=2500):
        t0 = time.time(); ok = np.ones(s.N, bool); b = s.b
        for k in range(3): ok[s.or_ + k * s.R.ndof:s.or_ + (k + 1) * s.R.ndof] = s.R.free
        c = s.R.cell(X); blk = (c[:, 0] // 2) * 400 + (c[:, 1] // 2) * 20 + c[:, 2] // 2; assert (TT[TT[:, 1] == 1, 0] >= 0).all(); blk = np.where(TT[:, 1] == 1, -2 - TT[:, 0] // 12 // 24, blk); key = np.lexsort([np.maximum(TT[:, 0], 0), blk]); X, W, TT, blk = X[key], W[key], TT[key], blk[key]
        cuts = np.concatenate([[0], np.nonzero(np.diff(blk))[0] + 1, [len(X)]]); parts = []
        for p, q in zip(cuts[:-1], cuts[1:]): k = max(1, int(np.ceil((q - p) / chunk))); e = np.linspace(p, q, k + 1).astype(int); parts += list(zip(e[:-1], e[1:]))
        used = np.zeros(s.N, bool); ins = TT[:, 1] == 1; d = np.unique(b.w.dof[np.unique(TT[TT[:, 0] >= 0, 0] // 12)]); [used.__setitem__((4 + k) * b.nT + d, True) for k in range(3)]; d = np.unique(b.w.dof[np.unique(TT[~ins & (TT[:, 0] >= 0), 0] // 12)])
        for k in range(4):
            if (k < 3 and s.T == 'yes') or (k == 3 and s.phi == 'yes'): used[k * b.nT + d] = True
        cc = np.unique(s.R.cell(X[~ins]), axis=0)
        for a in range(4):
            for bb in range(4):
                for cq in range(4):
                    id = ((cc[:, 0] + a) * s.R.n[1] + cc[:, 1] + bb) * s.R.n[2] + cc[:, 2] + cq
                    for k in range(3): used[s.or_ + k * s.R.ndof + id] = True
        ok &= used; s.cols = np.nonzero(ok)[0]; new = -np.ones(s.N, int); new[s.cols] = np.arange(len(s.cols)); n = len(s.cols); K = np.zeros((n, n), order='F'); dw = np.zeros(n); F = np.zeros((n, 6)); s.V = 0.
        for p, q in parts:
            inn = bool(TT[p, 1]); L, _ = s.B_of(X[p:q], TT[p:q], 1. if inn else 0.); r = np.sqrt(W[p:q]); cols = np.unique(np.concatenate([np.unique(id) for _, id, _ in L])); cols = cols[ok[cols]]; loc = -np.ones(s.N, int); loc[cols] = np.arange(len(cols)); B = np.zeros((9 if inn else 6, q - p, len(cols) + 1))
            for m, id, R in L: B[:, m[:, None], loc[id]] = R * r[None, m, None]
            B = B[:, :, :-1]; j = new[cols]
            if inn:
                rr = X[p:q] - b.c; s.V += W[p:q].sum(); O = np.zeros((3, q - p, 6)); O[0, :, 0] = O[1, :, 1] = O[2, :, 2] = 1
                for m in range(3): O[:, :, 3 + m] = np.cross(I3[m], rr).T
                F[j] += np.einsum('inm,ing->mg', B[6:], O * r[None, :, None]); B = B[:6]
            B = B.reshape(-1, len(cols)); BB = B.T @ B; K[np.ix_(j, j)] += BB * (b.K if inn else 1.); dw[j] += np.diag(BB)
        s.K, s.f, s.dw, s.npt = K, F, dw, len(X); print('sums', len(X), 'points', n, 'unknowns %.0f s' % (time.time() - t0), flush=True)
    def answer(s, eps=1e-8, hold='water', cond=True):
        K = s.K; n = len(K); d = np.diag(K).copy() if not hasattr(s, 'd0') else s.d0; s.d0 = d
        if not hasattr(s, 'up'): s.up = True
        else:
            for p in range(0, n, 1000): q = min(n, p + 1000); K[p:, p:q] = np.concatenate([np.triu(K[p:q, p:q], 1) + np.triu(K[p:q, p:q], 1).T, K[p:q, q:].T])
        keep = d > 1e-22 * d.max(); dd = np.where(keep, d, 1.); h = np.where(keep, eps * (s.dw if hold == 'water' else d), 1.); i = np.arange(n); K[i, i] = np.where(keep, d, 0) + h      # upper half stays unscaled, its diagonal is put back from d
        r = 1 / np.sqrt(dd)                                 # scale lower half only
        for j in range(n): K[j:, j] *= r[j:] * r[j]
        dg = np.diag(K).copy()
        chol.factor(K)
        y = chol.solve(K, s.f * r[:, None]) * r[:, None]; C = s.f.T @ y; s.x = y; s.weak = np.einsum('ng,n,ng->g', y, h, y) / np.diag(C); s.cond = 0
        if cond:
            v = np.random.default_rng(0).normal(size=n)
            for _ in range(30): v = chol.solve(K, v); l = np.linalg.norm(v); v /= l
            s.cond = l * 10
        return C

def quat(q):
    q = np.array(q, float); q /= np.linalg.norm(q); a, b, c, d = q
    return np.array([[1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b)], [2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)]])
def place(p):
    sh = Shape(p.get('ax', (1, 1, 1)), quat(p.get('q', (1, 0, 0, 0))), tuple(p.get('bend', (0., 0.)))); lo = sh.low() if not sh.round else np.array([0, 0, -1.]); wall = p.get('wall', True); return sh, (np.array([0, 0, p['gap'] - lo[2]]) if wall else np.zeros(3)), lo, wall
def one(p):
    t0 = time.time(); sh, c, lo, wall = place(p); b = SoftBody(c, sh, p['K'], n=p.get('n', 3), layers=p.get('lay', [.25]), b=tuple(p.get('b', (.15, .6))), turn=p.get('turn', 0), inner=p.get('inner', [.5]), way=p.get('way', 'exact'), sides=p.get('sides', 'exact'), mob=p.get('mob', 1.))
    S = SoftScene(b, wall, H=p.get('H', .5), L=p.get('L', 20.), gr=p.get('gr', 1.6), phi=p.get('phi', 'no'), T=p.get('T', 'yes')); S.gap = p.get('gap', 1.)
    b.ray0 = b.ray; b.ray = lambda d: 1.; X, W, TT = S.points_f(p.get('hm', .5), p.get('k1', .6), p.get('k2', .5), p.get('nr', 3), axis=lo, deg=p.get('deg', 4), far=p.get('far', 1.45)); print('rays %.0f s' % (time.time() - t0), len(X), flush=True)
    S.assemble(X, W, TT); out = dict(p); out['scene'] = 'soft'; V = S.V; out['Voff'] = V / (4 / 3 * np.pi * sh.a.prod()) - 1
    for hold in p.get('holds', ['water']):
        for e in p.get('epss', [1e-8]): C = S.answer(e, hold); out['C_%s_%g' % (hold, e)] = C.tolist(); print(hold, e, 'speed by unit force x 6 pi', np.diag(C)[:3] / V ** 2 * 6 * np.pi, 'turn', np.diag(C)[3:], 'cond %.1e' % S.cond, 'weak %.1e' % S.weak.max(), flush=True); out['cond_%s_%g' % (hold, e)] = S.cond
    out.update(V=V, unk=len(S.cols), own=int((S.cols < S.or_).sum()), npt=S.npt, sec=time.time() - t0); return out, S
if __name__ == '__main__':
    p = json.loads(sys.argv[1]); np.set_printoptions(linewidth=170, precision=6); o, S = one(p); print('volume off %.2e' % o['Voff'], 'unknowns', o['unk'], 'own', o['own'], '%.0f s' % o['sec'])
    if len(sys.argv) > 2: json.dump(o, open(sys.argv[2], 'w'))
