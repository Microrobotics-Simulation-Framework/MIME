"""Soft bodies in 3-D, one implicit step, each body in its own spline grid that reaches a cell into the water. Speed = curl A,
A = (1 - sum c_k) room + sum_k [ c_k S_k + q_k T_k + c_k lay(d_k) V_k + c_k sum_a g_a U_ka ] + c_wall lay(e) W (lay, g: thin layers of a dense step, outside and inside a face) ; every part a spline potential, pushed by the body's own map.
c = (1-s)^2 (1+2s), q = d s (1-s)^2, s^4 = 1 - (1-(d/w)^4) prod over all other surfaces (1-(d/(d+e))^4); d, e true distances in the present pose."""
import sys, os, json, time, resource, numpy as np, scipy.sparse as sp, scipy.linalg.blas as bl
import scene3 as sc
from kern import HI, boxes, columns, rows, pattern, scatter, fold, scale
def gauss(n): a, w = np.polynomial.legendre.leggauss(n); return (a + 1) / 2, w / 2
def smooth(t): s = np.clip(t, 0, 1); return s**3 * (10 - 15 * s + 6 * s * s)
def mul(a, b):
    o = np.empty_like(a); o[0] = a[0] * b[0]; o[1:4] = a[1:4] * b[0] + a[0] * b[1:4]
    for i in range(3):
        for j in range(i, 3): n = HI[i, j]; o[n] = a[n] * b[0] + a[1 + i] * b[1 + j] + a[1 + j] * b[1 + i] + a[0] * b[n]
    return o
def comp(a, f, g, h):
    o = np.empty_like(a); o[0] = f; o[1:4] = g * a[1:4]
    for i in range(3):
        for j in range(i, 3): n = HI[i, j]; o[n] = h * a[1 + i] * a[1 + j] + g * a[n]
    return o
def uniq(v, tol=1e-9): v = np.sort(np.asarray(v, float)); return v[np.r_[True, np.diff(v) > tol]]


def boxjet(u, h, G):
    """distance outside a box (half sizes h, any number of directions), u[k] = jets (10, n) of the coordinates"""
    p = np.stack([np.abs(v[0]) for v in u]) - np.array(h)[:, None]; pos = np.maximum(p, 0); d = np.sqrt((pos**2).sum(0)); ins = d <= 0; r = np.where(ins, 1, d); o = np.zeros_like(u[0]); o[0] = np.where(ins, p.max(0), d); g = [pos[k] * np.sign(u[k][0]) / r for k in range(len(u))]
    for k in range(len(u)):
        o[1:] += g[k] * u[k][1:]
        for l in range(len(u)):
            H = ((k == l) * (pos[k] > 0) - g[k] * g[l]) / r * ~ins
            for i in range(3):
                for j in range(i, 3): o[HI[i, j]] += H * u[k][1 + i] * u[l][1 + j]
    return o


class Body:
    """its own rest grid: lines at the box's faces, hb inside, near lines on both sides of each face, coat of depth w"""
    def __init__(s, b, hb, near, w, cuts, fine=False):
        s.b, s.w, s.fine = b, w, fine; s.h = np.array(b['half']); s.c = np.array(b['c']); s.bent = b['kind'] == 'bent'; s.Q = np.eye(3) if s.bent else np.array(b['Q']); s.R = b.get('Rad', 0); s.kS, s.kT, s.ln = [], [], []
        for d in range(3):
            a = s.h[d]; m = max(1, int(np.ceil(2 * a / hb - 1e-6))); m += (m % 2) if any(abs(c) < 1e-9 for c in cuts[d]) else 0; e = np.linspace(-a, a, m + 1); e = uniq(np.r_[e, [c for c in cuts[d] if abs(c) < a]]); g = min(e[1] - e[0], e[-1] - e[-2]); tp = [t for t in near if t < .9 * g]; i = uniq(np.r_[e, [-a + t for t in tp], [a - t for t in tp], [c + v * t for c in cuts[d] if abs(c) < a and s.fine for t in tp for v in (-1, 1)]]); o = np.r_[[t for t in near], .45 * w, w] if near else np.r_[.45 * w, w]; o = uniq(o)
            f = lambda i, o: np.r_[[-a - w] * 4, -a - o[-2::-1], [-a] * 2, i[1:-1], [a] * 2, a + o[:-1], [a + w] * 4]
            s.kS.append(f(i, o)); s.kT.append(f(e, np.r_[w])); s.ln.append((i, o))
    def inv(s, x):
        X = (x - s.c) @ s.Q
        if s.bent: r = np.hypot(X[..., 0], s.R - X[..., 2]); X = np.stack([s.R * np.arctan2(X[..., 0], s.R - X[..., 2]), X[..., 1], s.R - r], -1)
        return X
    def fwd(s, X):                                 # place, P = J/det, Q = J^-1, dP, det, J, M
        n = len(X); J = np.broadcast_to(np.eye(3), (n, 3, 3)).copy(); M = np.zeros((n, 3, 3, 3)); Y = X.copy()
        if s.bent: k = 1 / s.R; r = s.R - X[:, 2]; C, S = np.cos(k * X[:, 0]), np.sin(k * X[:, 0]); Y[:, 0] = r * S; Y[:, 2] = s.R - r * C; J[:, 0, 0] = r * k * C; J[:, 0, 2] = -S; J[:, 2, 0] = r * k * S; J[:, 2, 2] = C; M[:, 0, 0, 0] = -r * k * k * S; M[:, 0, 0, 2] = M[:, 0, 2, 0] = -k * C; M[:, 2, 0, 0] = r * k * k * C; M[:, 2, 0, 2] = M[:, 2, 2, 0] = -k * S
        else: J = np.broadcast_to(s.Q, (n, 3, 3)).copy()
        det = np.linalg.det(J); Ji = np.linalg.inv(J); dl = np.einsum('nab,nbac->nc', Ji, M); dP = (M - J[:, :, :, None] * dl[:, None, None]) / det[:, None, None, None]; return Y @ s.Q.T + s.c, J / det[:, None, None], Ji, dP, det, J, M
    def dist(s, x):                                # jets in the room of the true distance to the present shape
        n = len(x); y = (x - s.c) @ s.Q; u = []
        for k in range(3): j = np.zeros((10, n)); j[0] = y[:, k]; j[1:4] = s.Q[:, k][:, None]; u.append(j)
        if not s.bent: return boxjet(u, s.h, 0)
        X0 = y[:, 0]; Z = s.R - y[:, 2]; r = np.hypot(X0, Z); th = np.arctan2(X0, Z); t = np.zeros((10, n)); t[0] = s.R - r; a, b = X0 / r, -Z / r; t[1], t[3] = -a, -b; t[4] = -(1 - a * a) / r; t[6] = -(1 - b * b) / r; t[8] = a * b / r; D = boxjet([u[1], t], s.h[1:], 0); lim = s.h[0] / s.R
        for e in (-1, 1):
            m = e * th > lim
            if m.any(): S, C = np.sin(e * lim), np.cos(lim); A, B = np.zeros((2, 10, m.sum())); A[0] = e * (X0[m] * C - Z[m] * S) ; A[1], A[3] = e * C, e * S; B[0] = s.R - (X0[m] * S + Z[m] * C); B[1], B[3] = -S, C; D[:, m] = boxjet([A, u[1][:, m], B], np.r_[0, s.h[1:]], 0)
        return D


class Model:
    def __init__(s, scene, h=1., hb=.5, near=(.15,), w=1., stiff=1e6, lay=(), pl=0., rule='B1', wall=True, fine=True, mirror=True, inner=True):
        s.sc, s.h, s.w, s.al = scene, h, w, scene['al']; s.room = np.array(scene['room']); s.rule = rule; s.lay = [v / np.sqrt(s.al) for v in lay] if s.al else []; s.near = near
        cuts = {b['name']: [[], [], []] for b in scene['bodies']}
        for l in scene['loads'].values():
            for p in l:
                q = sc.body(scene, p['on']); 
                for d in range(3): cuts[p['on']][d] += [v for v in (p['box'][0][d], p['box'][1][d]) if abs(abs(v) - q['half'][d]) > 1e-9]
        if near == 'auto':                         # thirds of .15 cell down to half the thinnest side of the body
            nr_ = {}
            for b in scene['bodies']:
                t = [.15 * h]
                while t[-1] > min(b['half']) + 1e-12: t.append(t[-1] / 3)
                nr_[b['name']] = tuple(t[::-1])
        else: nr_ = {b['name']: near for b in scene['bodies']}
        s.near = near = min(nr_.values(), key=lambda t: t[0]); s.bd = [Body(b, hb if not (b['ratio'] == 'rigid' and pl) else pl, nr_[b['name']], w, cuts[b['name']], fine) for b in scene['bodies']]; s.mu = np.array([1.] + [stiff if b['ratio'] == 'rigid' else float(b['ratio']) for b in scene['bodies']])
        kr = [np.r_[[0.] * 4, np.arange(h, L - 1e-9, h), [L] * 4] for L in s.room]; s.kr = kr; F = [(0, 'room', kr)]
        for k, b in enumerate(s.bd):
            F.append((k + 1, 'c', b.kS))
            if rule[0] == 'B': F.append((k + 1, 'q', b.kT))
            for i in range(len(s.lay)): F.append((k + 1, 'l%d' % i, b.kT))
            for i in range(3 * (len(s.lay) > 0 and inner)): F.append((k + 1, 'i%d' % i, b.kT))
        s.floor = len(scene['bodies']) == 1 and min(sc.place(q, np.array([[0, 0, -q['half'][2]]]))[0, 2] for q in scene['bodies']) < .9 * w; s.wl = bool(s.lay and s.floor and wall)
        if s.wl:
            for i in range(len(s.lay)): F.append((0, 'w%d' % i, [kr[0], kr[1], kr[2]]))
        s.inner = bool(s.lay) and inner; s.F = F; nf = len(F); s.fb = np.array([f[0] for f in F]); K = max(len(k) for f in F for k in f[2]); s.kn = np.zeros((nf, 3, K)); s.nk = np.zeros((nf, 3), np.int64); s.off = np.zeros((nf, 3), np.int64); s.shp = np.zeros((nf, 3, 3), np.int64); n = 0; dead = []
        for f, (b, t, ks) in enumerate(F):
            for d in range(3): s.kn[f, d, :len(ks[d])] = ks[d]; s.kn[f, d, len(ks[d]):] = ks[d][-1]; s.nk[f, d] = len(ks[d])
            for m in range(3):
                s.off[f, m] = n; s.shp[f, m] = [len(ks[d]) - 4 - (d == m) for d in range(3)]; z = np.ones(s.shp[f, m], bool)
                if t == 'room': z[tuple(slice(2 - (d == m), s.shp[f, m, d] - 2 + (d == m)) for d in range(3))] = False
                elif t[0] == 'w': z[:, :, :4] = False
                else: z[:] = False
                dead.append(z.ravel()); n += z.size
        s.N0 = n; s.dead = np.concatenate(dead); s.mir = mirror and scene['bodies'][0]['c'][1] * 2 == s.room[1] and all(b['c'][1] * 2 == s.room[1] and (b['kind'] == 'bent' or abs(np.array(b['Q'])[1, 1] - 1) < 1e-14) for b in scene['bodies'])
        s.tw = np.arange(n); s.sg = np.ones(n)     # the function mirrored in y, and its sign in a flow that is even in y
        if s.mir:
            for f in range(nf):
                for m in range(3): q = s.shp[f, m]; i = np.arange(q.prod()).reshape(q); s.tw[s.off[f, m] + i] = s.off[f, m] + i[:, ::-1]; s.sg[s.off[f, m]:s.off[f, m] + i.size] = 1 if m == 1 else -1
        s.fam = np.array([[s.off[f, 0], (s.off[f + 1, 0] if f + 1 < nf else n)] for f in range(nf)])
    def factors(s, x):
        """factor jets in each family's own coordinates; coordinates; maps"""
        n = len(x); D = [b.dist(x) for b in s.bd]; W = []
        for k in range(3):
            for sg, L in ((1., 0.), (-1., s.room[k])): j = np.zeros((10, n)); j[0] = sg * (x[:, k] - L); j[1 + k] = sg; W.append(j)
        al = D + W; ins = [d[0] <= 0 for d in D]; anyi = np.any(ins, 0); tot = np.zeros((10, n)); X = np.zeros((len(s.bd) + 1, n, 3)); P = np.zeros((len(s.bd) + 1, n, 3, 3)); Q = P.copy(); dP = np.zeros((len(s.bd) + 1, n, 3, 3, 3)); X[0] = x; P[0] = Q[0] = np.eye(3); phi = np.zeros((len(s.F), n, 10)); f = 1; s.cj = []
        def share(k, d):
            c = np.zeros((10, n)); q = np.zeros((10, n)); I = np.flatnonzero(~anyi & (d[0] < s.w)); dd = d[:, I].copy(); dd[0] = np.maximum(dd[0], 1e-12); Z = np.zeros((10, len(I))); Z[0] = s.w**-4.; d4 = comp(dd, dd[0]**4, 4 * dd[0]**3, 12 * dd[0]**2)
            for l, e in enumerate(al):
                if l == k: continue
                t = dd + e[:, I]; z = comp(t, t[0]**-4, -4 * t[0]**-5, 20 * t[0]**-6); Z = Z + z - mul(d4, mul(Z, z)) if s.rule == 'B1' else Z + z
            r = mul(dd, comp(Z, Z[0]**.25, .25 * Z[0]**-.75, -.1875 * Z[0]**-1.75)); t = r[0]; v = t < 1; c[:, I] = comp(r, v * (1 - t)**2 * (1 + 2 * t), -6 * v * t * (1 - t), v * (12 * t - 6)); q[:, I] = mul(dd, comp(r, v * t * (1 - t)**2, v * (1 - t) * (1 - 3 * t), v * (6 * t - 4))); return c, q, I, dd
        def lay(c, d, I, L): o = np.zeros((10, n)); o[:, I] = mul(c[:, I], comp(d, d[0] + L * np.expm1(-d[0] / L), -np.expm1(-d[0] / L), np.exp(-d[0] / L) / L)); return o
        for k, b in enumerate(s.bd):
            c, q, I, dd = share(k, D[k]); c[0, ins[k]] = 1; tot += c; s.cj.append(c.T.copy()); fs = [c] + ([q] if s.rule[0] == 'B' else []) + [lay(c, dd, I, L) for L in s.lay]; X[k + 1] = Xk = b.inv(x); _, P[k + 1], Q[k + 1], dP[k + 1], _, J, M = b.fwd(Xk)
            for g in fs:                           # room jets -> rest jets
                G = np.einsum('an,nab->bn', g[1:4], J); H = np.stack([[g[HI[i, j]] for j in range(3)] for i in range(3)]); H = np.einsum('ijn,nia,njb->abn', H, J, J, optimize=True) + np.einsum('an,nabc->bcn', g[1:4], M); phi[f, :, 0] = g[0]; phi[f, :, 1:4] = G.T
                for i in range(3):
                    for j in range(i, 3): phi[f, :, HI[i, j]] = H[i, j]
                f += 1
            if s.inner:                            # inside: cosh(u/L) less the even square that takes away its value and slope at both faces; L = sqrt(ratio/al), the body's own
                L = np.sqrt(s.mu[k + 1] / s.al); pc = phi[f - len(fs)].T
                for a in range(3):
                    H_ = b.h[a]; u = Xk[:, a]; m = np.abs(u) < H_; v = u[m]; q0 = 1 + np.exp(-2 * H_ / L); e1, e2 = np.exp((v - H_) / L) / q0, np.exp((-v - H_) / L) / q0; B = np.tanh(H_ / L) / (2 * H_ * L); g = np.zeros((10, n)); g[0, m] = e1 + e2 - (1 - B * H_**2) - B * v * v; g[1 + a, m] = (e1 - e2) / L - 2 * B * v; g[4 + a, m] = (e1 + e2) / L**2 - 2 * B; phi[f] = mul(g, pc).T; f += 1
        phi[0] = -tot.T; phi[0, :, 0] += 1; phi[0][np.abs(phi[0]) < 1e-14] = 0
        if s.wl:
            c, q, I, dd = share(len(D) + 4, W[4])
            for L in s.lay: phi[f] = lay(c, dd, I, L).T; f += 1
        return X, P, Q, dP, phi
    # ---------------------------------------------------------------- points: pieces that end on every face and spline line
    def lines(s, d, b):                            # breaks along one own direction, layers included
        i, o = b.ln[d]; a = b.h[d]; e = np.r_[i, [0.] * int(d == 1 and s.mir), -a - o, a + o, -a - 1.35 * s.w, a + 1.35 * s.w]
        if s.al: L = s.al**-.5; v = [t * L for t in (1.5, 5) if t * L < .8 * s.near[0]] if s.near else [1.5 * L, 5 * L]; Li = L * np.sqrt(s.mu[1 + s.bd.index(b)]) if s.inner else L; vi = [t * Li for t in (1.5, 5) if t * Li < .8 * min(s.near[0], a)]; e = np.r_[e, [x for t in v for x in (-a - t, a + t)], [x for t in vi for x in (a - t, t - a)]]
        return uniq(e)
    def pieces(s, n, nr):
        """yield (x, w, label) with shape (pieces, points)"""
        def split(lo, hi):                         # n points a side for long pieces, one or two fewer for thin ones; batches of one kind
            c = n - (hi - lo < .3 * s.w).astype(int) - (hi - lo < .06 * s.w); k = c @ np.array([10000, 100, 1])
            for v in np.unique(k):
                q = np.flatnonzero(k == v); g = [gauss(m) for m in c[q[0]]]; g3 = np.stack(np.meshgrid(*[a[0] for a in g], indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', *[a[1] for a in g]).ravel()
                for r in np.array_split(q, max(1, len(q) * len(w3) // 20000)): yield r, g3, w3
        wo = 1.35 * s.w; win = lambda u: 1 - smooth((u / s.w - 1) / .35)
        if len(s.bd) == 1:
            b = s.bd[0]; e = [s.lines(d, b) for d in range(3)]
            if s.floor: a = b.h[2]; e[2] = uniq(np.r_[e[2][e[2] > -a - 1e-9], -a - s.lines(2, b)[s.lines(2, b) > a - 1e-9] + a])
            E = np.stack(np.meshgrid(*[np.arange(len(v) - 1) for v in e], indexing='ij'), -1).reshape(-1, 3); lo = np.stack([e[d][E[:, d]] for d in range(3)], 1); hi = np.stack([e[d][E[:, d] + 1] for d in range(3)], 1); mid = (lo + hi) / 2; lab = np.where((np.abs(mid) < b.h).all(1), 1, 0)
            half = mid[:, 1] > 0; lo, hi, mid, lab = (v[half] for v in (lo, hi, mid, lab)) if s.mir else (lo, hi, mid, lab)
            for q, g3, w3 in split(lo, hi):
                l, h = lo[q][:, None], hi[q][:, None]; X = l + (h - l) * g3; w = np.prod(hi[q] - lo[q], 1)[:, None] * w3; w = np.broadcast_to(w, X.shape[:2]).copy(); a = b.h
                if s.floor:                        # columns below the lower face end on the floor
                    m = mid[q, 2] < -a[2]; foot = b.fwd(np.stack([X[..., 0].ravel(), X[..., 1].ravel(), np.full(X[..., 0].size, -a[2])], 1))[0][:, 2].reshape(X.shape[:2]); co = np.cos(X[..., 0] / b.R) if b.bent else np.ones(X.shape[:2]); gap = foot / np.maximum(co, .05)
                    L, H = np.minimum(-a[2] - l[..., 2], gap), np.minimum(-a[2] - h[..., 2], gap); X[..., 2] = np.where(m[:, None], -a[2] - (L + (H - L) * g3[:, 2]), X[..., 2]); w = np.where(m[:, None], w * (L - H) / (h - l)[..., 2], w)
                w = w * np.prod(win(np.abs(X) - a), -1); x, *_, det, J, M = b.fwd(X.reshape(-1, 3)); yield x.reshape(X.shape), w * det.reshape(w.shape), lab[q]
            out = lambda x: np.prod(win(np.abs(b.inv(x)) - b.h), -1)
        else:                                      # level boxes: one grid that holds everybody's lines and the room's
            e = []
            for d in range(3):
                v = np.concatenate([s.lines(d, b) + b.c[d] for b in s.bd]); far = [v.min(), v.max()]; f = np.concatenate([[b.c[d] - b.h[d], b.c[d] + b.h[d]] for b in s.bd]); keep = np.ones(len(v), bool); v = uniq(np.r_[v, s.kr[d][(s.kr[d] > far[0]) & (s.kr[d] < far[1])]], 1e-7); e.append(v)
            lo = np.stack([np.min([b.c - b.h for b in s.bd], 0), np.max([b.c + b.h for b in s.bd], 0)]); E = np.stack(np.meshgrid(*[np.arange(len(v) - 1) for v in e], indexing='ij'), -1).reshape(-1, 3); l0 = np.stack([e[d][E[:, d]] for d in range(3)], 1); h0 = np.stack([e[d][E[:, d] + 1] for d in range(3)], 1); mid = (l0 + h0) / 2; lab = np.zeros(len(E), int)
            for k, b in enumerate(s.bd): lab[(np.abs(mid - b.c) < b.h).all(1)] = k + 1
            C, H = lo.mean(0), (lo[1] - lo[0]) / 2; out = lambda x: np.prod(win(np.abs(x - C) - H), -1)
            half = mid[:, 1] > s.room[1] / 2; l0, h0, lab = (v[half] for v in (l0, h0, lab)) if s.mir else (l0, h0, lab)
            for q, g3, w3 in split(l0, h0): x = l0[q][:, None] + (h0[q] - l0[q])[:, None] * g3; yield x, np.prod(h0[q] - l0[q], 1)[:, None] * w3 * out(x), lab[q]
        x1, w1 = gauss(nr); g3 = np.stack(np.meshgrid(x1, x1, x1, indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', w1, w1, w1).ravel(); E = np.stack(np.meshgrid(*[np.arange(round(L / s.h)) for L in s.room], indexing='ij'), -1).reshape(-1, 3); E = E[(E[:, 1] + .5) * s.h > s.room[1] / 2] if s.mir else E
        for q in np.array_split(np.arange(len(E)), max(1, len(E) * nr**3 // 20000)):
            x = (E[q][:, None] + g3) * s.h; w = w3 * s.h**3 * (1 - out(x)); w[w < 1e-13] = 0; yield x, w, np.zeros(len(q), int)
    def sweep(s, n, nr, do):
        nr3 = 9 if s.al else 6
        for x, w, lab in s.pieces(n, nr):
            w = 2 * w if s.mir else w; keep = w.max(1) > 1e-15; x, w, lab = x[keep], w[keep], lab[keep]
            if not len(x): continue
            ne, nq = w.shape; X, P, Q, dP, phi = s.factors(x.reshape(-1, 3))
            for e in range(ne): i = slice(e * nq, (e + 1) * nq); do(X[:, i], P[:, i], Q[:, i], dP[:, i], phi[:, i], x[e], w[e], lab[e], nr3)
    def symbolic(s, n, nr):
        ei, ep = [], [0]; s.boxes = []; s.npt = 0; s.nfun = 0.
        def do(X, P, Q, dP, phi, x, w, lab, r):
            b = np.zeros((len(s.F), 3, 3, 2), np.int64); m = boxes(X, phi, s.kn, s.nk, s.fb, b); I = np.empty(m, np.int64); columns(b, s.off, s.shp, I); s.boxes.append(b); ei.append(I); ep.append(ep[-1] + m); s.npt += len(w); s.nfun += m * len(w)
        s.sweep(n, nr, do); s.ei, s.ep = ei, np.array(ep)
    def loads(s, x, lab, w):                       # forces (loads, 3, points) x weight
        o = np.zeros((len(s.sc['loads']), 3, len(x)))
        if lab == 0: return o
        b = s.sc['bodies'][lab - 1]; X = s.bd[lab - 1].inv(x)
        for j, l in enumerate(s.sc['loads'].values()):
            for p in l:
                if p['on'] == b['name']: m = ((X > np.array(p['box'][0]) - 1e-9) & (X < np.array(p['box'][1]) + 1e-9)).all(1); o[j] += sc.force(p, x).T * m * w
        return o
    def build(s, n, nr):
        t0 = time.time(); s.symbolic(n, nr); t1 = time.time(); live = np.zeros(s.N0, bool); live[np.concatenate(s.ei)] = True; live |= live[s.tw]; live &= ~s.dead; s.live = np.flatnonzero(live); s.new = []; s.sp = [0]; own = s.tw == np.arange(s.N0)
        for p in ((1, -1) if s.mir else (0,)):     # flows even in y, then odd; or all together
            ok = live & (np.arange(s.N0) <= s.tw) & (~own | (s.sg == p) | (p == 0)); k = np.full(s.N0, -1); k[ok] = s.sp[-1] + np.arange(ok.sum()); s.sp.append(s.sp[-1] + int(ok.sum())); s.new.append((np.where(k >= 0, k, k[s.tw]), np.where(k >= 0, 1., p * s.sg)))
        N = s.N = s.sp[-1]; L, ep = [], [0]
        for I in s.ei:
            for k, _ in s.new: j = np.unique(k[I]); j = j[j >= 0]; L.append(j); ep.append(ep[-1] + len(j))
        s.L = L; s.ip, s.idx = pattern(N, np.array(ep), np.concatenate(L)); s.val = np.zeros(len(s.idx)); F = np.zeros((N, len(s.sc['loads']))); t2 = time.time(); c = [0]; T = dict(rows=0., blas=0., put=0.); s.vol = np.zeros(len(s.mu)); one = np.ones(1)
        def do(X, P, Q, dP, phi, x, w, lab, r):
            e = c[0]; c[0] += 1; t = time.perf_counter(); m = len(s.ei[e]); B = np.empty((r * len(w), m)); rows(X, phi, s.kn, s.nk, s.fb, s.boxes[e], P, Q, dP, np.sqrt(w * s.mu[lab]), np.sqrt(w * s.al), r, B); T['rows'] += time.perf_counter() - t; s.vol[lab] += w.sum(); I = s.ei[e]; ns = len(s.new)
            if lab:
                V = np.empty((9 * len(w), m)); rows(X, phi, s.kn, s.nk, s.fb, s.boxes[e], P, Q, dP, 0 * w, np.ones(len(w)), 9, V); f = s.loads(x, lab, w / ns); y = x * [1, -1, 1] + [0, s.room[1], 0]; g = s.loads(y, lab, w / ns) * np.array([1, -1, 1])[None, :, None] if s.mir else 0 * f
            for a, (k, sg) in enumerate(s.new):
                l = L[ns * e + a]; q = k[I]; o = np.where(q >= 0, np.searchsorted(l, q), -1); g_ = sg[I]; Bp = fold(B, o, g_, len(l)); t = time.perf_counter(); K = bl.dsyrk(1., Bp.T, lower=1, trans=0); u = time.perf_counter(); T['blas'] += u - t; scatter(s.ip, s.idx, s.val, l, K.T); T['put'] += time.perf_counter() - u      # lower of columns = upper of rows after .T
                if lab: F[l] += np.einsum('jdq,qdi->ij', f + (1 - 2 * a) * g, fold(V, o, g_, len(l)).reshape(len(w), 9, -1)[:, 6:], optimize=True)
        s.sweep(n, nr, do); s.b = F; s.tm = dict(first_pass=round(t1 - t0, 1), pattern=round(t2 - t1, 1), points_pass=round(time.time() - t2, 1), **{k: round(v, 1) for k, v in T.items()})
    def solve(s, shift=1e-10, tol=1e-6, itmax=80):
        """each space of flows alone: sparse Cholesky of the slightly shifted equations, then conjugate gradients on the true ones"""
        import pypardiso; nl = s.b.shape[1]; s.cs = []; s.C = np.zeros((nl, nl)); s.ts = dict(factor=0., solve=0., nnz=int(len(s.val)), factor_mem=0.); s.it = 0; s.res = 0.
        for a, (kk, sg) in enumerate(s.new):
            t0 = time.time(); i0, i1 = s.sp[a], s.sp[a + 1]; N = i1 - i0; p0, p1 = s.ip[i0], s.ip[i1]; ip = s.ip[i0:i1 + 1] - p0; ix = s.idx[p0:p1] - i0; va = s.val[p0:p1]; dg = va[ip[:-1]].copy(); tiny = dg < 1e-22 * dg.max(); d = np.where(tiny, 0, 1 / np.sqrt(np.where(tiny, 1, dg))); scale(ip, ix, va, d); va[ip[:-1]] = 1.; s.val[p0:p1] = va
            A = sp.csr_matrix((va, ix.astype(np.int32), ip.astype(np.int32)), (N, N)); M = A; M.data[ip[:-1]] += shift; full = lambda v: M @ v + M.T @ v - (1 + shift) * v - shift * v; A_ = full; ps = pypardiso.PyPardisoSolver(mtype=2); ps.set_iparm(1, 1); ps.set_iparm(2, 3 if int(os.environ.get('MKL_NUM_THREADS', '1')) > 1 else 2); ps.set_iparm(24, 0); ps.factorize(M); s.ts['factor_mem'] = max(s.ts['factor_mem'], round(max(ps.get_iparm(15), ps.get_iparm(16) + ps.get_iparm(17)) / 1e6, 2)); t1 = time.time()
            b = d[:, None] * s.b[i0:i1]; st = getattr(s, 'c0', None); x = np.zeros_like(b)
            if st is not None: x[kk[np.flatnonzero(kk >= 0)][::-1] - i0] = (st * sg[:, None])[np.flatnonzero(kk >= 0)][::-1]; x = np.where(d[:, None] > 0, x / np.where(d > 0, d, 1)[:, None], 0)   # start from the last flow's numbers
            r = b - (A_(x) if st is not None else 0); z = ps.solve(M, r).reshape(b.shape); p = z.copy(); rz = (r * z).sum(0); nb = np.maximum(rz, (b * x).sum(0)); it = 0; E = [((b + r) * x).sum(0)]; on = rz > 1e-20 * nb.max(); nb = np.where(nb > 0, nb, 1)
            while it < itmax and on.any():         # a load rests once six steps add under tol to its work
                it += 1; q = full(p); al = np.where(on, rz / np.where(on, (p * q).sum(0), 1), 0); x += al * p; r -= al * q; z = ps.solve(M, r).reshape(b.shape); n = (r * z).sum(0); p = z + np.where(on, n / np.where(on, rz, 1), 0) * p; rz = np.where(on, n, rz); E.append(((b + r) * x).sum(0)); on &= rz > 1e-22 * nb
                if it >= 6: on &= np.abs(E[-1] - E[-7]) > tol * (getattr(s, 'power', 0) or np.abs(E[-1]))
            s.E = E; s.it = max(s.it, it); s.res = max(s.res, float(np.sqrt(np.abs(rz / nb)).max())); s.C += b.T @ x; c = np.zeros((s.N0, nl)); l = np.flatnonzero((kk >= 0) & (sg != 0)); c[l] = sg[l, None] * (d[:, None] * x)[kk[l] - i0]; s.cs.append(c); s.ts['factor'] += round(t1 - t0, 1); s.ts['solve'] += round(time.time() - t1, 1); ps.free_memory(everything=True); del A, M, ps
        s.c = sum(s.cs); s.C = (s.C + s.C.T) / 2; return s
    def witness(s, n, nr):                         # the same flow read at other points: kinetic part, losses, and the energy the solve did not see
        nl = s.c.shape[1]; K = np.zeros((nl, nl)); D = np.zeros((len(s.mu), nl, nl))
        def do(X, P, Q, dP, phi, x, w, lab, r):
            b = np.zeros((len(s.F), 3, 3, 2), np.int64); m = boxes(X, phi, s.kn, s.nk, s.fb, b); I = np.empty(m, np.int64); columns(b, s.off, s.shp, I); B = np.empty((9 * len(w), m)); rows(X, phi, s.kn, s.nk, s.fb, b, P, Q, dP, np.sqrt(w * s.mu[lab]), np.sqrt(w), 9, B); 
            for c in s.cs: g = (B @ c[I]).reshape(len(w), 9, nl); D[lab] += np.einsum('qri,qrj->ij', g[:, :6], g[:, :6]); K[:] += np.einsum('qri,qrj->ij', g[:, 6:], g[:, 6:]) / 2
        s.sweep(n, nr, do); s.K, s.D = K, D; return s
    def speed(s, x):                               # flow at any points: (points, 3, loads)
        X, P, Q, dP, phi = s.factors(x); o = []
        for i in range(len(x)): j = slice(i, i + 1); b = np.zeros((len(s.F), 3, 3, 2), np.int64); m = boxes(X[:, j], phi[:, j], s.kn, s.nk, s.fb, b); I = np.empty(m, np.int64); columns(b, s.off, s.shp, I); B = np.empty((9, m)); rows(X[:, j], phi[:, j], s.kn, s.nk, s.fb, b, P[:, j], Q[:, j], dP[:, j], np.zeros(1), np.ones(1), 9, B); o.append(B[6:] @ s.c[I])
        return np.array(o)
    def flux(s, n=24):
        a, w = gauss(n); f = []; cut = lambda m: np.concatenate([(k + a) / m for k in range(m)])
        for o in s.sc['opens']: u = cut(3); W = np.tile(w / 3, 3); e1, e2 = np.array(o['e1']), np.array(o['e2']); x = np.array(o['corner']) + (u[:, None, None] * e1 + u[None, :, None] * e2).reshape(-1, 3); f.append(np.einsum('q,qdj,d->j', np.outer(W, W).ravel(), s.speed(x), np.cross(e1, e2)))
        return np.array(f)


def main():
    a = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(a[k]) if k in a else d; t0 = time.time(); S = sc.get(sys.argv[1]); h = ev('h', 1.); near = ev('near', 'auto'); m = Model(S, h, ev('hb', .5 * h), near, ev('w', h), ev('stiff', 1e6), ev('lay', (1,)), ev('pl', 0.), a.get('rule', 'B1'), ev('wall', True), ev('fine', True), ev('mirror', True), ev('inner', True)); n, nr = ev('n', 5), ev('nr', 5)
    base = '%s_h%g' % (S['name'], h); tag = a.get('tag', base); wit = ev('wit', 1.); top = ev('top', 7)
    while True:
        t1 = time.time(); m.build(n, nr); m.boxes = None; m.ei = None; m.L = m.sel = None
        row = dict(tag=tag, scene=S['name'], h=h, w=m.w, near=m.near, hb=ev('hb', .5 * h), pl=ev('pl', 0.), stiff=ev('stiff', 1e6), rule=m.rule, lay=len(m.lay), n=n, N=m.N, spaces=np.diff(m.sp).tolist(), fam=[[f[1], int(((m.live >= p[0]) & (m.live < p[1])).sum())] for f, p in zip(m.F, m.fam)], points=m.npt, functions=round(m.nfun / m.npt), **m.tm, volume=m.vol.tolist()); print(json.dumps(row), flush=True)
        m.solve(ev('shift', 1e-10)); row.update(m.ts, it=m.it, res=m.res); t = time.time(); m.witness(n + 1, nr + 1); E = 2 * m.al * m.K + m.D.sum(0); g = 100 * (np.diag(E) / np.diag(m.C) - 1); fl = m.flux() if S['opens'] else np.zeros((0, m.C.shape[0]))
        row.update(witness=np.round(g, 3).tolist(), check=round(time.time() - t, 1), total=round(time.time() - t1, 1), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), C=np.diag(m.C).tolist()); ok = np.abs(g).max() <= wit
        os.makedirs('out', exist_ok=True); np.savez_compressed('out/%s.npz' % tag, C=m.C, flux=fl, K=m.K, D_water=m.D[0], D_bodies=m.D[1:], row=json.dumps(row)); open('out/rows.jsonl', 'a').write(json.dumps(row) + '\n'); print(json.dumps(row), flush=True)
        if ok or n >= top: print('points %s' % ('enough' if ok else 'NOT ENOUGH: reading at n+1 off by %.2f %%' % np.abs(g).max())); break
        n += 1
if __name__ == '__main__': main()
