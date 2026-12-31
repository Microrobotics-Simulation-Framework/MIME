"""A coat of split tetrahedra round a cube faded into cubic splines of a room with a floor. Own code.
Flow = curl of (w x coat + (1 - w) x room); friction = integral of (curl u)^2 (equal to 2 D:D for told walls and mirrors)."""
import numpy as np, scipy.sparse as sp, time
from scipy.interpolate import BSpline
from el import *

def conical(n):
    from scipy.special import roots_jacobi
    r = [roots_jacobi(n, a, 0) for a in (2, 1, 0)]; p = [((q[0] + 1) / 2, q[1] / 2 ** (a + 1)) for q, a in zip(r, (2, 1, 0))]
    L, W = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                a, b, c = p[0][0][i], p[1][0][j], p[2][0][k]
                l1 = a; l2 = (1 - a) * b; l3 = (1 - a) * (1 - b) * c; L.append((1 - l1 - l2 - l3, l1, l2, l3)); W.append(p[0][1][i] * p[1][1][j] * p[2][1][k])
    W = np.array(W); return np.array(L), W / W.sum()

class Axis:
    def __init__(s, lines):
        s.l = np.asarray(lines, float); s.nc = len(s.l) - 1; s.n = s.nc + 3
        k = np.concatenate([[s.l[0]] * 3, s.l, [s.l[-1]] * 3]); u = np.array([.1, .35, .65, .9]); s.P = np.zeros((s.nc, 4, 4))
        for c in range(s.nc):
            x = s.l[c] + u * (s.l[c + 1] - s.l[c]); Y = np.stack([BSpline.basis_element(k[c + j:c + j + 5], extrapolate=False)(x) if k[c + j + 4] > k[c + j] else 0 * x for j in range(4)], 1)
            s.P[c] = np.linalg.solve(u[:, None] ** np.arange(4), np.nan_to_num(Y))
        s.h = np.diff(s.l)
    def ev(s, c, x):
        """c (np,), x (np,nq): (np,nq,4) value, slope, second"""
        u = (x - s.l[c][:, None]) / s.h[c][:, None]; P = s.P[c]; h = s.h[c][:, None, None]; o = np.ones_like(u); z = 0 * u
        f = lambda a: np.stack(a, -1) @ P
        return f([o, u, u ** 2, u ** 3]), f([z, o, 2 * u, 3 * u ** 2]) / h, f([z, z, 2 * o, 6 * u]) / h ** 2
    def red(s, lo, hi):
        """lo, hi: 'free', 'zero' (value), 'clamp' (value and slope), 'even' (slope)"""
        T = np.eye(s.n)
        d = []
        if lo in ('zero', 'clamp'): d.append(0)
        if lo == 'clamp': d.append(1)
        if hi in ('zero', 'clamp'): d.append(s.n - 1)
        if hi == 'clamp': d.append(s.n - 2)
        if lo == 'even': T[1, 0] = 1; d.append(1)
        return sp.csr_matrix(np.delete(T, d, 1))

def cut(V, tag, k, c, eps=1e-10):
    """cut tetrahedra V (P,4,3) by the plane x_k = c"""
    z = V[:, :, k] - c; m = (z.min(1) < -eps) & (z.max(1) > eps)
    if not m.any(): return V, tag
    keepV, keept = [V[~m]], [tag[~m]]; W, tg = V[m], tag[m]; o = np.argsort(W[:, :, k], 1); W = np.take_along_axis(W, o[:, :, None], 1); z = W[:, :, k] - c
    n = (z < 0).sum(1)
    P = lambda M, zz, a, b: M[:, a] + ((zz[:, a] / (zz[:, a] - zz[:, b]))[:, None]) * (M[:, b] - M[:, a])
    def prism(a, b): return [np.stack(q, 1) for q in ((a[0], a[1], a[2], b[2]), (a[0], a[1], b[1], b[2]), (a[0], b[0], b[1], b[2]))]
    for q in (1, 2, 3):
        i = n == q
        if not i.any(): continue
        M, zz = W[i], z[i]
        if q == 1: e = [P(M, zz, 0, b) for b in (1, 2, 3)]; r = [np.stack([M[:, 0]] + e, 1)] + prism(e, [M[:, 1], M[:, 2], M[:, 3]])
        if q == 3: e = [P(M, zz, 3, b) for b in (0, 1, 2)]; r = [np.stack([M[:, 3]] + e, 1)] + prism(e, [M[:, 0], M[:, 1], M[:, 2]])
        if q == 2:
            a02, a03, a12, a13 = [P(M, zz, a, b) for a, b in ((0, 2), (0, 3), (1, 2), (1, 3))]
            r = prism([M[:, 0], a02, a03], [M[:, 1], a12, a13]) + prism([M[:, 2], a02, a12], [M[:, 3], a03, a13])
        keepV += r; keept += [tg[i]] * len(r)
    V, tag = np.concatenate(keepV), np.concatenate(keept); v = np.abs(np.linalg.det(V[:, 1:] - V[:, :1])); i = v > 1e-18
    return V[i], tag[i]
def halve(V, tag, bad, most=None):
    import os; most = most or int(os.environ.get("HALVE", 14)); done, dt = [], []
    for it in range(most):
        b = bad(V); done.append(V[~b]); dt.append(tag[~b]); V, tag = V[b], tag[b]
        if not len(V): break
        L = np.stack([((V[:, i] - V[:, j]) ** 2).sum(1) for i, j in EDG], 1).argmax(1); e = np.array(EDG)[L]; r = np.arange(len(V)); m = (V[r, e[:, 0]] + V[r, e[:, 1]]) / 2
        A, B = V.copy(), V.copy(); A[r, e[:, 0]] = m; B[r, e[:, 1]] = m; V, tag = np.concatenate([A, B]), np.concatenate([tag, tag])
    return np.concatenate(done + [V]), np.concatenate(dt + [tag])

def halve2(V, tag, wt, bad, most=60):
    """halving with lengths measured where the weight varies: along an edge of the body it doesn't"""
    done, dt = [], []
    for it in range(most):
        c = V.mean(1); W = wt(c); l = np.stack([(((V[:, i] - V[:, j]) * W) ** 2).sum(1) for i, j in EDG], 1); b = bad(V, np.sqrt(l.max(1))); done.append(V[~b]); dt.append(tag[~b]); V, tag, l = V[b], tag[b], l[b]
        if not len(V): break
        e = np.array(EDG)[l.argmax(1)]; r = np.arange(len(V)); m = (V[r, e[:, 0]] + V[r, e[:, 1]]) / 2; A, B = V.copy(), V.copy(); A[r, e[:, 0]] = m; B[r, e[:, 1]] = m; V, tag = np.concatenate([A, B]), np.concatenate([tag, tag])
    return np.concatenate(done + [V]), np.concatenate(dt + [tag])
def chop(st, cap):
    """groups longer than cap are cut (the sums add up anyway)"""
    return np.unique(np.concatenate([np.arange(a, b, cap) for a, b in zip(st[:-1], st[1:])] + [st[-1:]]))

S6 = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
class Scene:
    """cube of half side 1, middle at height g + 1; quarter x, y > 0; way 'z' (towards) or 'x' (along)"""
    def __init__(s, g, way, cx, cd, rx, rz, a=0., shake=.12, nq=3, theta=1., seed=0, wall=True, const=True, planted=None, cu=None, half=1., off=0., verbose=True, helper=False, film=False, nqf=6):
        """cx: lines 0..1 on a face; cd: depths 0..L of the coat; rx, rz: room lines"""
        t0 = time.time(); s.film, s.nqf = film, nqf; s.g, s.way, s.a, s.nq, s.theta, s.planted = g, way, a, nq, theta, planted
        cx, cd = np.asarray(cx, float), np.asarray(cd, float); L = cd[-1]; s.L = L; s.zm = g + 1
        X = np.concatenate([cx, 1 + cd[1:]]); zc = np.concatenate([-cx[::-1], cx[1:]]) if cu is None else np.asarray(cu)
        Z = s.zm + np.concatenate([-1 - cd[::-1], zc[1:-1], 1 + cd]); j = np.searchsorted(Z, 0, 'right') - 1; Z = Z[max(j, 0):]
        inside = lambda p: (p[:, 0] < 1) & (p[:, 1] < 1) & (np.abs(p[:, 2] - s.zm) < 1)
        s.m = m = boxmesh(X, X, Z, lambda p: ~inside(p), ((0, 1), (0, 1), (g, g + 2)), shake, seed, off)
        s.f = s.fade(L)
        s.ax = [Axis(rx), Axis(rx), Axis(rz)]; s.box = (1 + L, 1 + L, max(Z[0], 0), g + 2 + L)
        s.pieces()
        if helper: s.gauge, s.a = True, 1.; s.sums(); s.P = s.K; s.gauge, s.a = False, a                # the helper: friction + squared slope of div A
        s.sums(); s.tell(const)
        if helper: s.P = (s.T.T @ (s.P @ s.T)).tocsr()
        if verbose: print(f'  cells {m.nt} pieces {len(s.V)} pairs {s.npair} unknowns {s.T.shape[1]} (coat {s.nco}, room {s.nro}) entries {s.K.nnz} volume error {s.vol - (np.prod([rx[-1], rx[-1], rz[-1]]) - 2):.1e} time {time.time() - t0:.0f}', flush=True)
    def dist(s, x):
        d = np.abs(x - np.array([0, 0, s.zm])) - 1; sg = np.sign(x - np.array([0, 0, s.zm])); a = d > 0; q = np.where(a, d, 0); D = np.sqrt((q ** 2).sum(-1)); D = np.maximum(D, 1e-14)
        n = q * sg / D[..., None]; H = np.stack([(np.where(i == j, a[..., i], 0) - n[..., i] * n[..., j]) / D for i, j in zip(*S6)], -1); return D, n, H
    def fade(s, L):
        m = s.m; h = lambda q: q * q * (3 - 2 * q); hp = lambda q: 6 * q * (1 - q)
        def val(x): return 1 - h(np.clip(s.dist(x)[0] / L, 0, 1))
        def gr(x): D, n, _ = s.dist(x); return -(hp(np.clip(D / L, 0, 1)) / L)[:, None] * n
        f = np.zeros(m.nd); f[:4 * m.nv:4] = val(m.X); G = gr(m.X)
        for k in range(3): f[k + 1:4 * m.nv:4] = G[:, k]
        Ge = (G[m.E[:, 0]] + G[m.E[:, 1]]) / 2; f[4 * m.nv::2] = (Ge * m.n1).sum(1); f[4 * m.nv + 1::2] = (Ge * m.n2).sum(1); return f
    def weight(s, t, sub, x):
        d = s.f[s.m.ld[t]]; v, g, H = s.m.table(t, sub, x); f = np.einsum('pqf,pf->pq', v, d); fg = np.einsum('pqfk,pf->pqk', g, d); fH = np.einsum('pqfk,pf->pqk', H, d)
        if s.planted == 'nofloor': return f, fg, fH, (v, g, H)
        D, n, DH = s.dist(x); z = x[..., 2]; S = D + z; ez = np.array([0, 0, 1.]); Sg = n + ez
        q = D / S; qg = n / S[..., None] - (D / S ** 2)[..., None] * Sg; i, j = S6
        qH = DH / S[..., None] - (n[..., i] * Sg[..., j] + n[..., j] * Sg[..., i]) / S[..., None] ** 2 - (D / S ** 2)[..., None] * DH + 2 * (D / S ** 3)[..., None] * Sg[..., i] * Sg[..., j]
        h, h1, h2 = 1 - q * q * (3 - 2 * q), -6 * q * (1 - q), -(6 - 12 * q)
        hg = h1[..., None] * qg; hH = h1[..., None] * qH + h2[..., None] * qg[..., i] * qg[..., j]
        return f * h, f[..., None] * hg + h[..., None] * fg, f[..., None] * hH + h[..., None] * fH + fg[..., i] * hg[..., j] + fg[..., j] * hg[..., i], (v, g, H)
    def pieces(s):
        m = s.m; V = m.SV.reshape(-1, 4, 3).copy(); tag = np.arange(len(V))
        for k in range(3):
            for c in s.ax[k].l: V, tag = cut(V, tag, k, c)
        i = V[:, :, 2].mean(1) > 0; V, tag = V[i], tag[i]
        def bad(V):
            c = V.mean(1); flat = (c[:, 0] < 1) & (c[:, 1] < 1) & (c[:, 2] < s.g)
            S = np.stack([s.dist(V[:, j])[0] + V[:, j, 2] for j in range(4)], 1).min(1)
            d = np.sqrt(np.stack([((V[:, i] - V[:, j]) ** 2).sum(1) for i, j in EDG], 1).max(1)); return ~flat & (d > s.theta * S)
        import os
        if os.environ.get('ANISO'):
            def bad2(V, d): c = V.mean(1); flat = (c[:, 0] < 1) & (c[:, 1] < 1) & (c[:, 2] < s.g); return ~flat & (d > s.theta * np.stack([s.dist(V[:, j])[0] + V[:, j, 2] for j in range(4)], 1).min(1))
            wt = lambda c: np.stack([np.where(c[:, 0] > 1, 1, .1), np.where(c[:, 1] > 1, 1, .1), 1 + 0 * c[:, 0]], 1); V, tag = halve2(V, tag, wt, bad2)
        else: V, tag = halve(V, tag, bad)
        c = V.mean(1); s.ce = np.stack([np.clip(np.searchsorted(s.ax[k].l, c[:, k]) - 1, 0, s.ax[k].nc - 1) for k in range(3)], 1)
        s.V, s.tag = V, tag; s.pv = np.abs(np.linalg.det(V[:, 1:] - V[:, :1])) / 6
    def room(s, ce, x):
        e = [s.ax[k].ev(ce[:, k], x[..., k]) for k in range(3)]
        T = lambda a, b, c: (e[0][a][..., :, None, None] * e[1][b][..., None, :, None] * e[2][c][..., None, None, :]).reshape(x.shape[:-1] + (64,))
        return T(0, 0, 0), np.stack([T(1, 0, 0), T(0, 1, 0), T(0, 0, 1)], -1), np.stack([T(2, 0, 0), T(0, 2, 0), T(0, 0, 2), T(1, 1, 0), T(1, 0, 1), T(0, 1, 1)], -1)
    def rid(s, ce):
        n = [q.n for q in s.ax]; o = np.arange(4)
        i = (((ce[:, 0, None] + o)[:, :, None, None] * n[1] + (ce[:, 1, None] + o)[:, None, :, None]) * n[2] + (ce[:, 2, None] + o)[:, None, None, :]).reshape(len(ce), -1)
        return (3 * i[:, :, None] + np.arange(3)).reshape(len(ce), -1)
    def rows(s, g, H):
        """friction rows and speed rows of scalar tables times each axis: (n, 3, nf, 3)"""
        z = 0 * H[..., 0]; xx, yy, zz, xy, xz, yz = [H[..., k] for k in range(6)]
        O = np.stack([np.stack([-yy - zz, xy, xz], -1), np.stack([xy, -xx - zz, yz], -1), np.stack([xz, yz, -xx - yy], -1)], 1)
        U = None
        if getattr(s, 'gauge', False): return O, np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1), np.stack([xz, yz, zz], -1)], 1)
        if s.a: gx, gy, gz = [g[..., k] for k in range(3)]; U = np.stack([np.stack([z, -gz, gy], -1), np.stack([gz, z, -gx], -1), np.stack([-gy, gx, z], -1)], 1)
        return O, U
    def frows(s, wg, wH, g, H):
        """the skin's scalar: potential w x (slope of phi), flow (slope of w) x (slope of phi)"""
        ix = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]]); Hm, Wm = H[..., ix], wH[..., ix]; tr = H[..., :3].sum(-1); tw = wH[..., :3].sum(-1)
        O = wg[:, :, None] * tr[..., None] - g * tw[:, :, None, None] + np.einsum('pqfj,pqij->pqfi', g, Wm) - np.einsum('pqj,pqfij->pqfi', wg, Hm); U = np.cross(wg[:, :, None], g)
        if getattr(s, 'gauge', False): U = 0 * U
        return O.transpose(0, 1, 3, 2), U.transpose(0, 1, 3, 2)
    def sums(s):
        m = s.m; nt = m.nt; t, sub = s.tag // 12, s.tag % 12; nr = [q.nc for q in s.ax]
        cid = (s.ce[:, 0] * nr[1] + s.ce[:, 1]) * nr[2] + s.ce[:, 2]; cm = s.V.mean(1); flat = (cm[:, 0] < 1) & (cm[:, 1] < 1) & (cm[:, 2] < s.g)     # the film under the body gets its own, finer rule
        key = (t + nt * ~flat) * np.prod(nr) + cid; o = np.argsort(key, kind='stable')
        s.V, s.tag, s.ce, s.pv = s.V[o], s.tag[o], s.ce[o], s.pv[o]; t, sub, cid, key, flat = t[o], sub[o], cid[o], key[o], flat[o]; s.flat = flat
        uc, ci = np.unique(cid, return_inverse=True); KC = np.zeros((nt, 112, 112)); KR = {}
        u, st = np.unique(key, return_index=True); st = chop(np.append(st, len(key)), 40000 // max(s.nq, s.nqf) ** 3 + 1); u = st[:-1]; s.npair = len(u); vol = 0.
        nC, nR = 4 * m.nd, 3 * int(np.prod([q.n for q in s.ax])); s.nC, s.nR = nC, nR
        ldc = (4 * m.ld[:, :, None] + np.arange(4)).reshape(nt, -1); X = sp.csr_matrix((nC, nR)); buf = []; E2 = 0
        def flush(X, buf):
            if not buf: return X
            I = np.concatenate([np.repeat(b[0], 192) for b in buf]); J = np.concatenate([np.tile(b[1], 112) for b in buf]); return X + sp.csr_matrix((np.concatenate([b[2].ravel() for b in buf]), (I, J)), shape=(nC, nR))
        for nq, only in ((s.nq, ~flat), (s.nqf, flat)):
          lam, wq = conical(nq); cap = max(40000 // nq ** 3, 1); p = 0
          while p < len(u):
              q = max(np.searchsorted(st, st[p] + cap) - 1, p + 1); q = min(q, len(u)); a, b = st[p], st[q]
              if not only[a:b].any(): p = q; continue
              z0 = only[a:b].astype(float)[:, None]
              x = np.einsum('qa,pak->pqk', lam, s.V[a:b]); W = s.pv[a:b, None] * wq * z0; vol += W.sum()
              w, wg, wH, (v, g, H) = s.weight(t[a:b], sub[a:b], x); N, Ng, NH = s.room(s.ce[a:b], x); i, j = S6
              def prod(w, wg, wH, v, g, H): return (w[..., None, None] * g + v[..., None] * wg[:, :, None], w[..., None, None] * H + v[..., None] * wH[:, :, None] + g[..., i] * wg[:, :, None][..., j] + g[..., j] * wg[:, :, None][..., i])
              c1, r1 = prod(w, wg, wH, v, g, H), prod(1 - w, -wg, -wH, N, Ng, NH)
              G, HH = np.concatenate([c1[0], r1[0]], 2), np.concatenate([c1[1], r1[1]], 2)
              Of, Uf = s.frows(wg, wH, g, H)
              for k in range(p, q):
                  if not only[st[k]]: continue
                  c, d = st[k] - a, st[k + 1] - a; ww = np.sqrt(np.repeat(W[c:d].ravel(), 3))[:, None]; O, U = s.rows(G[c:d].reshape(-1, 92, 3), HH[c:d].reshape(-1, 92, 6))
                  def put(O, Of): return np.concatenate([np.concatenate([O[:, :, :28], Of[c:d].reshape(-1, 3, 28, 1)], 3).reshape(-1, 112), O[:, :, 28:].reshape(-1, 192)], 1) * ww
                  B = put(O, Of); K = B.T @ B
                  if s.a: B = put(U, Uf); K += s.a * (B.T @ B)
                  KC[t[c + a]] += K[:112, :112]; y = cid[c + a]; KR[y] = KR.get(y, 0) + K[112:, 112:]; buf.append((ldc[t[c + a]], s.rid(s.ce[c + a:c + a + 1])[0], K[:112, 112:].copy()))
              if len(buf) > 2000: X = flush(X, buf); buf = []
              p = q
        X = flush(X, buf)
        # room outside the coat's box
        L = [np.unique(np.concatenate([s.ax[k].l, c])) for k, c in enumerate(([s.box[0]], [s.box[1]], [s.box[2], s.box[3]]))]
        I = np.stack(np.meshgrid(*[np.arange(len(l) - 1) for l in L], indexing='ij'), -1).reshape(-1, 3); lo = np.stack([L[k][I[:, k]] for k in range(3)], 1); hi = np.stack([L[k][I[:, k] + 1] for k in range(3)], 1); c = (lo + hi) / 2
        i = (c[:, 0] < s.box[0]) & (c[:, 1] < s.box[1]) & (c[:, 2] > s.box[2]) & (c[:, 2] < s.box[3]); i |= ((hi - lo) < 1e-12).any(1); lo, hi, c = lo[~i], hi[~i], c[~i]
        ce = np.stack([np.searchsorted(s.ax[k].l, c[:, k]) - 1 for k in range(3)], 1); gx, gw = np.polynomial.legendre.leggauss(4); gx = (gx + 1) / 2; gw = gw / 2
        q = np.stack(np.meshgrid(gx, gx, gx, indexing='ij'), -1).reshape(-1, 3); qw = np.einsum('i,j,k', gw, gw, gw).ravel()
        for e in range(len(c)):
            x = lo[e] + q * (hi[e] - lo[e]); W = np.prod(hi[e] - lo[e]) * qw; vol += W.sum(); N, Ng, NH = s.room(ce[e:e + 1], x[None]); O, U = s.rows(Ng[0], NH[0]); ww = np.sqrt(np.repeat(W, 3))[:, None]
            B = O.reshape(-1, 192) * ww; K = B.T @ B
            if s.a: B = U.reshape(-1, 192) * ww; K += s.a * (B.T @ B)
            y = (ce[e, 0] * nr[1] + ce[e, 1]) * nr[2] + ce[e, 2]; KR[y] = KR.get(y, 0) + K
        s.vol = vol
        def asm(ids, K, n):
            r = sp.csr_matrix((n, n))
            for z in range(0, len(ids), 1500): i = ids[z:z + 1500]; k = i.shape[1]; r = r + sp.csr_matrix((np.asarray(K[z:z + 1500]).ravel(), (np.repeat(i, k, 1).ravel(), np.tile(i, (1, k)).ravel())), shape=(n, n))
            return r
        y = np.array(sorted(KR)); cy = np.stack([y // (nr[1] * nr[2]), y // nr[2] % nr[1], y % nr[2]], 1)
        s.K = sp.bmat([[asm(ldc, KC, nC), X], [X.T, asm(s.rid(cy), [KR[q] for q in y], nR)]], 'csr')
    def told(s):
        """coat numbers held: skin and mirrors"""
        m = s.m; hold = np.zeros((m.nd, 3), bool); skin = np.zeros((m.nd, 3), bool)
        pl = [(0, 0.), (1, 0.), (0, 1.), (1, 1.), (2, s.g), (2, s.g + 2)]; tol = 1e-9; al = lambda p: (p[:, 0] < 1 + tol) & (p[:, 1] < 1 + tol) & (np.abs(p[:, 2] - s.zm) < 1 + tol)
        s.ph, s.phh = np.zeros(m.nd, bool), np.zeros(m.nd, bool)
        for q, (k, c) in enumerate(pl):
            on = np.abs(m.X[:, k] - c) < tol; oe = on[m.E].all(1)
            if q > 1: on &= al(m.X); oe = oe & on[m.E].all(1)
            iv, ie = np.where(on)[0], np.where(oe)[0]; ink = [j for j in range(3) if j != k]
            # on an edge inside the plane: which of its two frame slopes is across the plane
            ac = np.where(np.abs(m.n1[ie, k]) > .5, 0, 1)
            if q > 1:
                s.ph[4 * iv] = True; s.ph[4 * m.nv + 2 * ie + 1 - ac] = True
                for j in ink: s.ph[4 * iv + 1 + j] = True
                for c_ in range(3):
                    hold[4 * iv, c_] = skin[4 * iv, c_] = True
                    for j in ink: hold[4 * iv + 1 + j, c_] = skin[4 * iv + 1 + j, c_] = True
                    hold[4 * m.nv + 2 * ie + 1 - ac, c_] = skin[4 * m.nv + 2 * ie + 1 - ac, c_] = True
                    if c_ != k: hold[4 * iv + 1 + k, c_] = skin[4 * iv + 1 + k, c_] = True; hold[4 * m.nv + 2 * ie + ac, c_] = skin[4 * m.nv + 2 * ie + ac, c_] = True
            else:
                mirror = s.way == 'z' or k == 1                                       # else: speed along x is even across x = 0
                if mirror:
                    s.phh[4 * iv] = True; s.phh[4 * m.nv + 2 * ie + 1 - ac] = True
                    for j in ink: s.phh[4 * iv + 1 + j] = True
                else: s.phh[4 * iv + 1 + k] = True; s.phh[4 * m.nv + 2 * ie + ac] = True
                for c_ in range(3):
                    if (c_ != k) == mirror:
                        hold[4 * iv, c_] = True
                        for j in ink: hold[4 * iv + 1 + j, c_] = True
                        hold[4 * m.nv + 2 * ie + 1 - ac, c_] = True
                    else: hold[4 * iv + 1 + k, c_] = True; hold[4 * m.nv + 2 * ie + ac, c_] = True   # even: no slope across
        return hold, skin
    def tell(s, const):
        m = s.m; hold, skin = s.told(); s.hold = hold; W = np.zeros((3, 3))
        E = (lambda x: np.stack([-x[:, 1] / 2, x[:, 0] / 2, 0 * x[:, 0]], 1)) if s.way == 'z' else (lambda x: np.stack([0 * x[:, 0], -(x[:, 2] - s.zm), 0 * x[:, 0]], 1))
        J = np.array([[0, .5, 0], [-.5, 0, 0], [0, 0, 0.]]) if s.way == 'z' else np.array([[0, 0, 0], [0, 0, 0], [0, -1., 0]])   # J[k,c] = slope k of part c
        g = np.zeros((m.nd, 3)); c1 = np.zeros((m.nd, 3)); g[:4 * m.nv:4] = E(m.X); c1[:4 * m.nv:4, 1] = 1
        for k in range(3): g[k + 1:4 * m.nv:4] = J[k]
        g[4 * m.nv::2] = m.n1 @ J; g[4 * m.nv + 1::2] = m.n2 @ J
        g *= skin; c1 *= skin; z1 = np.zeros((m.nd, 1)); g, c1 = np.hstack([g, z1]), np.hstack([c1, z1]); hold = np.hstack([hold, ~((s.ph | (s.film == 'all')) & ~s.phh)[:, None] if s.film else z1 < 1]); s.hold = hold; s.gv = np.concatenate([g.ravel(), np.zeros(s.nR)])
        fr = np.where(~hold.ravel())[0]; TC = sp.csr_matrix((np.ones(len(fr)), (fr, np.arange(len(fr)))), shape=(s.nC, len(fr)))
        if const and s.way == 'x': TC = sp.hstack([TC, sp.csr_matrix(c1.reshape(-1, 1))], 'csr')
        P = []
        for c in range(3):
            ty = []
            for k in range(3):
                far = 'zero' if k == c else 'clamp'
                if k == 2: ty.append((far, far))
                elif k == 0 and s.way == 'x': ty.append(('zero' if c == 0 else 'even', far))
                else: ty.append(('even' if k == c else 'zero', far))
            P.append(sp.kron(sp.kron(s.ax[0].red(*ty[0]), s.ax[1].red(*ty[1])), s.ax[2].red(*ty[2]), 'csr'))
        n = P[0].shape[0]; Q = sp.vstack([sp.csr_matrix((np.ones(n), (np.arange(n), np.arange(n) * 3 + c)), shape=(n, 3 * n)) for c in range(3)], 'csr')
        TR = Q.T @ sp.block_diag(P, 'csr'); T = sp.block_diag([TC, TR], 'csr'); d = (T.multiply(s.K @ T)).sum(0); d = np.asarray(d).ravel(); ok = d > 1e-22 * d.max()
        s.nco = int(ok[:TC.shape[1]].sum()); s.nro = int(ok[TC.shape[1]:].sum()); s.Tdead = T[:, np.where(~ok)[0]]; s.T = T[:, np.where(ok)[0]]; s.dropped = int((~ok).sum())
        KT = s.K @ s.T; s.A = (s.T.T @ KT).tocsr(); s.b = -KT.T @ s.gv; s.e0 = s.gv @ (s.K @ s.gv)
def solve(A, b, extra=False, seed=None):
    """diagonal scaling, direct; condition by powers up and down"""
    import pypardiso
    n = A.shape[0]; d = 1 / np.sqrt(A.diagonal()); S = sp.diags(d) @ A @ sp.diags(d); S = ((S + S.T) / 2).tocsr(); p = np.arange(n)
    if seed is not None: p = np.random.default_rng(seed).permutation(n); S = S[p][:, p]
    U = sp.triu(S, format='csr'); U.sort_indices(); r = None
    for mt in (2, -2):
        try:
            ps = pypardiso.PyPardisoSolver(mtype=mt); ps.set_iparm(8, 4) if hasattr(ps, 'set_iparm') else None; ps.factorize(U); sv = lambda y: ps.solve(U, y); r = sv((d * b)[p]); break
        except Exception as e: print('  solver kind', mt, 'failed:', str(e)[:80])
    y = r + sv((d * b)[p] - S @ r); x = np.zeros(n); x[p] = y; x = x * d; res = np.linalg.norm(A @ x - b) / np.linalg.norm(b); info = dict(res=res, kind=mt)
    if extra:
        rng = np.random.default_rng(0); v = rng.normal(size=n); w = v.copy()
        for _ in range(40): v = S @ v; top = np.linalg.norm(v); v /= top
        for _ in range(25): w = sv(w); lo = np.linalg.norm(w); w /= lo
        info['cond'] = top * lo
    ps.free_memory(everything=True); return x, info
def force(s, **k):
    x, info = solve(s.A, s.b, **k); s.x = x; full = s.gv + s.T @ x; s.full = full; return 4 * full @ (s.K @ full), info
def check(s):
    """the solved flow read another way: 2 D:D and (slope of u)^2 on the coat's pieces, against (curl u)^2; slip on skin and floor"""
    m = s.m; lam, wq = conical(s.nq); fc = s.full[:s.nC].reshape(-1, 4); fp = fc[:, 3]; fc = fc[:, :3]; fr = s.full[s.nC:].reshape(-1, 3); t, sub = s.tag // 12, s.tag % 12; r = np.zeros(4); i, j = S6
    ix = np.zeros((3, 3), int); ix[i, j] = ix[j, i] = np.arange(6); eps = np.zeros((3, 3, 3)); eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1; eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    def field(t, sub, ce, x):
        w, wg, wH, (v, g, H) = s.weight(t, sub, x); N, Ng, NH = s.room(ce, x); a, b = fc[m.ld[t]], fr[s.rid(ce)[:, ::3] // 3]
        c = [np.einsum('pqf...,pfc->pqc...', y, d) for d, z in ((a, (v, g, H)), (b, (N, Ng, NH))) for y in z]; va, ga, Ha, vb, gb, Hb = c; dv, dg = va - vb, ga - gb                   # A = b + w (a - b)
        G = gb + w[..., None, None] * dg + dv[..., None] * wg[:, :, None]; HH = Hb + w[..., None, None] * (Ha - Hb) + dv[..., None] * wH[:, :, None] + dg[..., i] * wg[:, :, None][..., j] + dg[..., j] * wg[:, :, None][..., i]
        gp, Hp = np.einsum('pqfk,pf->pqk', g, fp[m.ld[t]]), np.einsum('pqfk,pf->pqk', H, fp[m.ld[t]])[..., ix]; Wm = wH[..., ix]
        return np.einsum('ikl,pqlk->pqi', eps, G) + np.cross(wg, gp), np.einsum('ikl,pqljk->pqij', eps, HH[..., ix]) + np.einsum('ikl,pqkj,pql->pqij', eps, Wm, gp) + np.einsum('ikl,pqk,pqlj->pqij', eps, wg, Hp)
    for z in range(0, len(t), 3000):
        k = slice(z, z + 3000); x = np.einsum('qa,pak->pqk', lam, s.V[k]); W = s.pv[k, None] * wq; u, D = field(t[k], sub[k], s.ce[k], x); S = D + D.transpose(0, 1, 3, 2); o = np.einsum('ijk,pqkj->pqi', eps, D)
        r += [(W * (o ** 2).sum(-1)).sum(), (W * (S ** 2).sum((-1, -2)) / 2).sum(), (W * (D ** 2).sum((-1, -2))).sum(), (W * np.trace(D, axis1=-2, axis2=-1) ** 2).sum()]
    c = s.V.mean(1); nr = lambda q: np.argsort(q)[:2000]; U = np.zeros(3); U['xyz'.index(s.way)] = 1; out = []
    for nm, dist, on, to in (('skin', lambda V: s.dist(V)[0], None, U), ('floor', lambda V: V[..., 2], None, 0 * U)):
        d = dist(s.V); f = (np.sort(d, 1)[:, 2] < 1e-9); p = np.where(f)[0]; o = np.argsort(d[p], 1)[:, :3]; x = np.take_along_axis(s.V[p], o[:, :, None], 1).mean(1)[:, None]; inn = c[p][:, None]; x = x + 1e-7 * (inn - x)
        u, _ = field(t[p], sub[p], s.ce[p], x); out.append(np.abs(u - to).max())
    print(f'CHECK on the coat: curl^2 {4 * r[0]:.5f}, 2D:D {4 * r[1]:.5f}, slope^2 {4 * r[2]:.5f}, div^2 {4 * r[3]:.1e}; greatest slip on skin {out[0]:.1e}, floor {out[1]:.1e}', flush=True)
