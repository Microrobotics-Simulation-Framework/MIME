"""each cut piece in its own box: one set of end points for mouths and walls, face fluxes, own functions in the box, rows by parts, row metric"""
import numpy as np, scipy.sparse as sp, mpmath as mp
from geo import jit, ends, wind
import space as S
mp.mp.dps = 160

@jit
def cross(p, k, v, out):
    """where a piece meets the line X[k] = v: out[i] = (parameter, other coordinate)"""
    if p[0] == 0:
        d = p[4 + k] - p[2 + k]
        if d == 0: return 0
        s = (v - p[2 + k]) / d
        if s < 0 or s > 1: return 0
        out[0, 0] = s; out[0, 1] = p[3 - k] + s * (p[5 - k] - p[3 - k]); return 1
    r = p[4]; z = (v - p[2 + k]) / r; n = 0
    if abs(z) >= 1: return 0
    e = np.sqrt(max(r * r - (v - p[2 + k]) ** 2, 0.)); t = np.arccos(z) if k == 0 else np.arcsin(z)
    for i in range(2):
        q = (t if i == 0 else -t) if k == 0 else (t if i == 0 else np.pi - t); q = p[5] + (q - p[5]) % (2 * np.pi)
        if q <= p[6]: out[n, 0] = q; out[n, 1] = p[3 - k] + (e if i == 0 else -e); n += 1
    return n
@jit
def mat1(P, st, kind, x, y):
    o = -1
    for c in range(len(st) - 1):
        w = abs(wind(P, st[c], st[c + 1], x, y)) > .5
        if kind[c] == -2:
            if not w: return -2
        elif w: return kind[c]
    return o
@jit
def _faces(P, st, kind, bb, rig, h, lev, ij, leaf, cd, off, sdn, hasr):
    """mouths: M[i] = leaf A, leaf B, material, axis, side; Z[i] = line, c0, c1.  walls: Q[i] = leaf, piece; T[i] = t0, t1, x0, y0, x1, y1"""
    cap = 1024; M = np.empty((cap, 5), np.int64); Z = np.empty((cap, 3)); n = 0; cp = 1024; Q = np.empty((cp, 2), np.int64); T = np.empty((cp, 6)); m = 0; J = np.empty(len(P), np.int64); br = np.empty(400); o = np.empty((2, 2)); pr = np.empty((40, 3)); xx = np.empty((1, 2))
    for c in range(len(lev)):
        if not leaf[c]: continue
        H = h / 2. ** lev[c]; lo = (ij[c, 0] * H, ij[c, 1] * H); hi = ((ij[c, 0] + 1) * H, (ij[c, 1] + 1) * H); nj = 0
        for j in range(len(P)):
            if bb[j, 0] <= hi[0] and bb[j, 1] >= lo[0] and bb[j, 2] <= hi[1] and bb[j, 3] >= lo[1]: J[nj] = j; nj += 1
        for side in range(4):
            k = side // 2; s = side % 2; v = hi[k] if s else lo[k]; a0, a1 = lo[1 - k], hi[1 - k]; nb_ = 2; br[0] = a0; br[1] = a1
            for jj in range(nj):
                p = P[J[jj]]
                if p[0] == 0 and p[2 + k] == v and p[4 + k] == v:
                    for z in (p[3 - k], p[5 - k]):
                        if a0 < z < a1: br[nb_] = z; nb_ += 1
                for i in range(cross(p, k, v, o)):
                    if a0 < o[i, 1] < a1: br[nb_] = o[i, 1]; nb_ += 1
            if hasr[c]:
                q = np.empty(3)
                for i in range(3): q[i] = sdn[c, 6 * s + i] if k == 0 else sdn[c, 3 * i + 2 * s]
                A = 2 * q[0] - 4 * q[1] + 2 * q[2]; B = -3 * q[0] + 4 * q[1] - q[2]; D = B * B - 4 * A * q[0]
                if D > 0:
                    u = -.5 * (B + (1. if B >= 0 else -1.) * np.sqrt(D))
                    for z in ((u / A if A != 0 else -1.), (q[0] / u if u != 0 else -1.)):
                        if 0 < z < 1: br[nb_] = a0 + z * H; nb_ += 1
            b = np.sort(br[:nb_])
            for i in range(nb_ - 1):
                if not b[i + 1] > b[i]: continue
                y = .5 * (b[i] + b[i + 1]); x = (v, y) if k == 0 else (y, v); w = mat1(P, st, kind, x[0], x[1])
                on = False
                for jj in range(nj):
                    p = P[J[jj]]
                    if p[0] == 0 and p[2 + k] == v and p[4 + k] == v and min(p[3 - k], p[5 - k]) <= y <= max(p[3 - k], p[5 - k]): on = True
                if on: continue
                if w == -2 or (w >= 0 and rig[w]): continue
                d = H / 64 * (1 if s else -1); xx[0, 0] = x[0] + (d if k == 0 else 0.); xx[0, 1] = x[1] + (d if k == 1 else 0.); e = S._locate(cd, off, h, xx)[0]
                if e >= 0 and (lev[e] > lev[c] or (lev[e] == lev[c] and s == 0)): continue
                if n == len(M): M = np.concatenate((M, np.empty_like(M))); Z = np.concatenate((Z, np.empty_like(Z)))
                M[n, 0] = c; M[n, 1] = e; M[n, 2] = w; M[n, 3] = k; M[n, 4] = s; Z[n, 0] = v; Z[n, 1] = b[i]; Z[n, 2] = b[i + 1]; n += 1
        for jj in range(nj):
            p = P[J[jj]]; x0, y0, x1, y1 = ends(p); np_ = 2
            if p[0] == 0: pr[0] = 0., x0, y0; pr[1] = 1., x1, y1
            elif p[7] > 0: pr[0] = p[5], x0, y0; pr[1] = p[6], x1, y1
            else: pr[0] = p[5], x1, y1; pr[1] = p[6], x0, y0
            for side in range(4):
                k = side // 2; v = hi[k] if side % 2 else lo[k]
                for i in range(cross(p, k, v, o)):
                    if lo[1 - k] <= o[i, 1] <= hi[1 - k]: pr[np_, 0] = o[i, 0]; pr[np_, 1 + k] = v; pr[np_, 2 - k] = o[i, 1]; np_ += 1
            r = np.argsort(pr[:np_, 0], kind='mergesort')
            for i in range(np_ - 1):
                a, b_ = pr[r[i]], pr[r[i + 1]]
                if not b_[0] > a[0]: continue
                t = .5 * (a[0] + b_[0])
                if p[0] == 0: x = p[2] + t * (p[4] - p[2]); y = p[3] + t * (p[5] - p[3])
                else: x = p[2] + p[4] * np.cos(t); y = p[3] + p[4] * np.sin(t)
                if not (lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]): continue
                if p[0] == 0:
                    on = False
                    for k in range(2):
                        if p[2 + k] == p[4 + k] and (p[2 + k] == lo[k] or p[2 + k] == hi[k]):
                            d = (p[5] - p[3]) if k == 0 else (p[2] - p[4])
                            if (d > 0) != (p[2 + k] == lo[k]): on = True
                    if on: continue
                if m == len(Q): Q = np.concatenate((Q, np.empty_like(Q))); T = np.concatenate((T, np.empty_like(T)))
                Q[m, 0] = c; Q[m, 1] = J[jj]; T[m, 0] = a[0]; T[m, 1] = b_[0]
                T[m, 2] = a[1]; T[m, 3] = a[2]; T[m, 4] = b_[1]; T[m, 5] = b_[2]; m += 1
    return M[:n], Z[:n], Q[:m], T[:m]
@jit
def _moments(bp, m, gi, off, V, nx, ny, t, flag, wall, D, n, row, sgn, I, J, Z):
    """for face f (points gi[f]..gi[f+1], one block): entries of rows 1, tx, ty of piece row[f] with sign sgn[f]"""
    q = 0
    for f in range(len(gi) - 1):
        if row[f] < 0: continue
        g = wall[f]; M = m[g]; L = np.zeros((3, 2 * M))
        for z in range(gi[f], gi[f + 1]):
            b = bp[g] + (z - off[g]) * M
            for j in range(M):
                a = V[b + j] * nx[z]; c = V[b + j] * ny[z]
                L[0, j] += a; L[1, j] += a * t[z, 0]; L[2, j] += a * t[z, 1]; L[0, j + M] += c; L[1, j + M] += c * t[z, 0]; L[2, j + M] += c * t[z, 1]
        for j in range(M):
            if flag[f] and D[g][j] < 0: continue
            d = abs(D[g][j]) - 1
            for k in range(3): I[q] = 3 * row[f] + k; J[q] = d; Z[q] = sgn[f] * L[k, j]; q += 1; I[q] = 3 * row[f] + k; J[q] = d + n; Z[q] = sgn[f] * L[k, j + M]; q += 1
    return q
def restrict(a, l, o, H):
    """exact 3 x 3 map from Bernstein values on the cell [o, o + H] to those on [a, a + l] (high precision)"""
    u = (mp.mpf(a) - mp.mpf(o)) / mp.mpf(H); v = (mp.mpf(a) + mp.mpf(l) - mp.mpf(o)) / mp.mpf(H); f = lambda s, t: ((1 - s) * (1 - t), s * (1 - t) + t * (1 - s), s * t); return f(u, u), f(u, v), f(v, v)
def own_basis(E, a, l, o, H):
    """orthonormal Bernstein values in the boxes (stacked) for the span of the columns of E (Bernstein values on the cell)"""
    M = [(restrict(a[k][0], l[k][0], o[0], H), restrict(a[k][1], l[k][1], o[1], H)) for k in range(len(a))]; n = E.shape[1]; C = []
    for j in range(n):
        c = [mp.mpf(0)] * (9 * len(M))
        for i in np.flatnonzero(E[:, j]):
            e = mp.mpf(float(E[i, j]))
            for k, (A, B) in enumerate(M):
                for r in range(9): c[9 * k + r] += A[r // 3][i // 3] * B[r % 3][i % 3] * e
        C.append(c)
    left = [(c, mp.sqrt(sum(x * x for x in c))) for c in C]; Q = []
    left = [[x / s for x in c] for c, s in left]
    while left:
        s = [sum(x * x for x in c) for c in left]; i = max(range(len(s)), key=lambda k: s[k]); c = left.pop(i); s = mp.sqrt(s[i]); c = [x / s for x in c]; Q.append(c); new = []
        for d in left: z = sum(x * y for x, y in zip(c, d)); new.append([y - z * x for x, y in zip(c, d)])
        left = new
    return np.array([[float(x) for x in c] for c in Q]).T
def patch(o, only=None):
    """overwrite the own functions of boxed leaves in a block layout by their box writing"""
    t = o.t
    if not t.box: return
    wl = t.h / (1 if S.ARM[1] == '0' else 2. ** t.K)
    for i, c in enumerate(o.gl):
        b = t.box.get(int(c))
        if b is None: continue
        ids, bits = b; D = o.D[o.dp[i]:o.dp[i + 1]]; k = np.array([np.flatnonzero(D == d)[0] for d in ids]); s = slice(o.gp[i], o.gp[i + 1]); P = o.F[0][s]; inf = np.isinf(P); w = np.where(inf, 0., 1 / (1 + wl * np.where(inf, 0., P))); dw = -wl * (w * w)[:, None] * np.where(inf[:, None], 0., o.F[1][s]); X = o.X[s]; r = slice(o.bp[i], o.bp[i + 1]); m = len(D); at = np.zeros(len(X), int) if len(bits) == 1 else which([z[3] for z in bits], X)
        g = lambda x, L: (np.stack([(1 - x) ** 2, 2 * x * (1 - x), x * x], 1), np.stack([-2 * (1 - x), 2 - 4 * x, 2 * x], 1) / L); f, fx, fy = (np.empty((len(X), len(ids))) for _ in range(3))
        for q, (a, l, Q, _) in enumerate(bits):
            v = at == q; z = (X[v] - a) / l; (A, dA), (B, dB) = g(z[:, 0], l[0]), g(z[:, 1], l[1]); pr = lambda u, y: (u[:, :, None] * y[:, None]).reshape(-1, 9) @ Q; f[v] = pr(A, B); fx[v] = pr(dA, B); fy[v] = pr(A, dB)
        for z_, q in ((o.V, w[:, None] * f), (o.Gx, w[:, None] * fx + dw[:, :1] * f), (o.Gy, w[:, None] * fy + dw[:, 1:] * f)): z_[r].reshape(-1, m)[:, k] = q
@jit
def _wind(P, X):
    o = np.empty(len(X))
    for i in range(len(X)): o[i] = abs(wind(P, 0, len(P), X[i, 0], X[i, 1]))
    return o
def which(loops, X): return np.argmax(np.stack([_wind(P, np.ascontiguousarray(X)) for P in loops]), 0)
class Pieces:
    """boundary of every piece of the current space.  mode 1: every box is its cell; 2: the piece's own extent"""
    def __init__(s, tree, g, o, lab, mode, tol=1e-12, basis=1):
        s.t, s.g, s.tol = tree, g, tol; t = tree; rig = np.zeros(max(int(g.kind.max()), 0) + 1, bool); rig[[int(b) for b in g.bodyof if b >= 0]] = True; hasr = (t.ridge >= 0).any(1); s.M, s.Z, s.Q, s.T = _faces(g.P, g.st, g.kind, g.bb, rig, t.h, t.lev, t.ij, t.leaf, t.code, t.off, t.sdn, hasr)
        gb = np.repeat(np.arange(len(o.gl)), np.diff(o.gp)); nl = int(lab.max()) + 1; s.nl = nl; key, s.inv = np.unique(gb * nl + lab, return_inverse=True); s.nr = len(key); s.idx = np.full((len(t.lev) + 1, nl), -1); s.pl = o.gl[key // nl]; s.pm = key % nl; s.idx[s.pl, s.pm] = np.arange(s.nr); s.A = np.bincount(s.inv, o.W, s.nr)
        cv = np.searchsorted(g.st, s.Q[:, 1], side='right') - 1; s.own = g.own[s.Q[:, 1]]; s.soft = (s.own < 0) & (g.kind[cv] >= 0); s.body = g.kind[cv]
        lm = np.where(s.M[:, 2] < 0, 0, s.M[:, 2] + 1); s.ra, s.rb = s.idx[s.M[:, 0], lm], s.idx[s.M[:, 1], lm]; s.rf = s.idx[s.Q[:, 0], 0]; s.rs = np.where(s.soft, s.idx[s.Q[:, 0], np.minimum(s.body + 1, nl - 1)], -1); s.loops = {}
        if mode == 3: s.bits(o)
        s.nbit = sum(len(v) for v in s.loops.values())
        H = t.h / 2. ** t.lev[s.pl]; s.o0 = t.ij[s.pl] * H[:, None]; s.H = H; lo, hi = np.full((s.nr + 1, 2), np.inf), np.full((s.nr + 1, 2), -np.inf)
        def add(i, X): np.minimum.at(lo, i, X); np.maximum.at(hi, i, X)
        k = s.M[:, 3]
        for j in (1, 2):
            X = np.where((k == 0)[:, None], np.stack([s.Z[:, 0], s.Z[:, j]], 1), np.stack([s.Z[:, j], s.Z[:, 0]], 1)); add(s.ra, X); add(s.rb, X)
        for r in (s.rf, s.rs):
            add(r, s.T[:, 2:4]); add(r, s.T[:, 4:6]); a = np.flatnonzero(g.P[s.Q[:, 1], 0] == 1)
            for i in a:
                p = g.P[s.Q[i, 1]]
                for q in np.arange(np.ceil(s.T[i, 0] / (np.pi / 2)), np.floor(s.T[i, 1] / (np.pi / 2)) + 1): add(r[i:i + 1], (p[2:4] + p[4] * np.array([np.cos(q * np.pi / 2), np.sin(q * np.pi / 2)]))[None])
        c0, c1 = s.o0, s.o0 + H[:, None]; lo, hi = np.maximum(lo[:-1], c0), np.minimum(hi[:-1], c1); bad = ~(hi > lo).all(1); s.nbad = int(bad.sum()); lo[bad], hi[bad] = c0[bad], c1[bad]
        cut = np.zeros(len(t.lev), bool); cut[s.Q[:, 0]] = True; cut = cut[s.pl]; full = ~cut | (mode == 1); lo[full], hi[full] = c0[full], c1[full]; s.a, s.l = lo, np.where(full[:, None], H[:, None], hi - lo)
        cnt = np.bincount(o.D, minlength=o.n); one = (s.idx[:-1] >= 0).sum(1) == 1; _, E = S.leafmaps(t, o.gl); box = {}; s.nodd = 0; s.oddA = []
        for i, c in enumerate(o.gl if basis else []):
            if not one[c] or hasr[c] or not cut[s.idx[c, 0] if s.idx[c, 0] >= 0 else s.idx[c].max()]: continue
            D = o.D[o.dp[i]:o.dp[i + 1]][:E[i].shape[1]]; w = cnt[D] == 1; r = s.idx[c].max(); R = [q for q, _ in s.loops[r]] if r in s.loops else [r]
            if not w.any(): continue
            e = E[i][:, w]; od = ((e != 0).sum(0) > 1).any() or ((e != 0).sum(1) > 1).any(); s.nodd += int(od); s.oddA += [float(s.A[q] / s.H[r] ** 2) for q in R] if od else []; Qb = own_basis(e, [s.a[q] for q in R], [s.l[q] for q in R], s.o0[r], s.H[r]); box[int(c)] = (D[w], [(s.a[q].copy(), s.l[q].copy(), Qb[9 * k:9 * k + 9], s.loops[r][k][1] if r in s.loops else None) for k, q in enumerate(R)])
        s.box = box; s.isown = np.zeros(o.n, bool); [s.isown.__setitem__(v[0], True) for v in box.values()]
    def bits(s, o):
        """one piece for every connected bit of one material in a leaf: chains of mouths and walls through shared end points"""
        L = {}; M, Z = s.M, s.Z; cut = np.zeros(s.nr + 1, bool); cut[s.rf] = True; cut[s.rs] = True; cut[-1] = False
        def put(r, kind, i, geo):
            if r >= 0 and cut[r]: L.setdefault(int(r), []).append((kind, i, geo))
        for i in np.flatnonzero(cut[s.ra] | cut[s.rb]):
            v, a, b = Z[i]; up = (M[i, 4] == 1) == (M[i, 3] == 1)
            if not up: a, b = b, a
            g = np.array([0, 0, v, a, v, b, 0, 0]) if M[i, 3] == 0 else np.array([0, 0, a, v, b, v, 0, 0]); f = g.copy(); f[2:4], f[4:6] = g[4:6], g[2:4]; put(s.ra[i], 0, i, g); put(s.rb[i], 1, i, f)
        for i in range(len(s.Q)):
            p = s.g.P[s.Q[i, 1]].copy(); T = s.T[i]
            if p[0] == 0: p[2:6] = T[2:6]
            else: p[5:7] = T[:2]
            put(s.rf[i], 2, i, p)
            if s.rs[i] >= 0: put(s.rs[i], 3, i, p)
        n = s.nr; gb = np.argsort(s.inv, kind='stable'); st = np.r_[0, np.cumsum(np.bincount(s.inv, minlength=s.nr))]
        for r, G in L.items():
            m = len(G); e = []
            for kind, i, p in G: e += [p[2:4], p[4:6]] if kind < 2 else [s.T[i, 2:4], s.T[i, 4:6]]
            e = np.array(e); D = abs(e[:, None] - e[None]).max(2); j = np.arange(2 * m); D[j, j] = np.inf; D[j, j ^ 1] = np.inf; near = D.argmin(1); lab = np.arange(m)
            for _ in range(m):
                old = lab.copy()
                for a in range(2 * m): u, v = a // 2, near[a] // 2; lab[u] = lab[v] = min(lab[u], lab[v])
                if (old == lab).all(): break
            u, lab = np.unique(lab, return_inverse=True)
            if len(u) == 1: continue
            q = gb[st[r]:st[r + 1]]; loops = [np.array([G[z][2] for z in np.flatnonzero(lab == k)]) for k in range(len(u))]; w = which(loops, o.X[q]); cn = np.bincount(w, minlength=len(u)); new = np.full(len(u), -1); live = np.flatnonzero(cn)
            for a, k in enumerate(live): new[k] = r if a == 0 else n + a - 1
            n += len(live) - 1; s.inv[q] = new[w]
            if len(live) > 1: s.loops[r] = [(int(new[k]), loops[k]) for k in live]
            for z, (kind, i, _) in enumerate(G): (s.ra, s.rb, s.rf, s.rs)[kind][i] = new[lab[z]]
            s.pl = np.r_[s.pl, np.full(len(live) - 1, s.pl[r])]; s.pm = np.r_[s.pm, np.full(len(live) - 1, s.pm[r])]
        s.nr = n; s.A = np.bincount(s.inv, o.W, n)
    def panels(s, X, ok, cut=1):
        """panels halved until the integrals of w and of the shares hold.  X(i, z): points of face i at parameters z"""
        x, w = np.polynomial.legendre.leggauss(10); x, w = .5 * (x + 1), .5 * w; n = len(ok); i = np.repeat(np.flatnonzero(ok), cut); a = np.tile(np.arange(cut) / cut, len(i) // cut); b = a + 1 / cut; out = []; g = s.g; h = s.t.h
        def ev(i, a, b):
            z = a[:, None] + (b - a)[:, None] * x; P = X(np.repeat(i, 10), z.ravel()); F = g.fields(P, np.full(len(P), -1)); q = np.concatenate([1 / (1 + h * F[0])[:, None], F[2]], 1).reshape(len(i), 10, -1); return (q * w[:, None]).sum(1) * (b - a)[:, None], np.hypot(*(X(i, b) - X(i, a)).T), abs(P).max() if len(P) else 1.
        if not len(i): return np.zeros(0, int), np.zeros(0), np.zeros(0)
        I, L, big = ev(i, a, b); tot = I.copy(); tot[:, 1:] = 1.; sl = np.arange(len(i))
        for d in range(48):
            m = .5 * (a + b); I2, L2, _ = ev(np.r_[i, i], np.r_[a, m], np.r_[m, b]); k = len(i); e = abs(I2[:k] + I2[k:] - I); good = (e <= (s.tol + 64 * 2.2e-16 * big / np.maximum(L, 1e-300))[:, None] * tot[sl]).all(1); out.append((i[good], a[good], b[good])); r = ~good
            if not r.any(): break
            rr = np.r_[r, r]; a, b, i, I, L, sl = np.r_[a, m][rr], np.r_[m, b][rr], np.r_[i, i][rr], I2[rr], L2[rr], np.r_[sl, sl][rr]
        else: out.append((i, a, b))
        i, a, b = (np.concatenate(z) for z in zip(*out)); o = np.lexsort((a, i)); return i[o], a[o], b[o]
    def face_points(s):
        x, w = np.polynomial.legendre.leggauss(10); x, w = .5 * (x + 1), .5 * w; g = s.g; K = s.M[:, 3]; nM = len(s.M)
        def XM(i, z): y = s.Z[i, 1] + z * (s.Z[i, 2] - s.Z[i, 1]); v = s.Z[i, 0]; return np.where((K[i] == 0)[:, None], np.stack([v, y], 1), np.stack([y, v], 1))
        P = g.P[s.Q[:, 1]] if len(s.Q) else np.zeros((0, 8))
        def XQ(i, z):
            t = s.T[i]; q = P[i]; L = t[:, 2:4] + z[:, None] * (t[:, 4:6] - t[:, 2:4]); th = t[:, 0] + z * (t[:, 1] - t[:, 0]); A = q[:, 2:4] + q[:, 4:5] * np.stack([np.cos(th), np.sin(th)], 1); return np.where((q[:, 0] == 0)[:, None], L, A)
        i, a, b = s.panels(XM, (s.ra >= 0) | (s.rb >= 0)); z = (a[:, None] + (b - a)[:, None] * x).ravel(); j = np.repeat(i, 10); XX = XM(j, z); W = ((b - a)[:, None] * w).ravel() * (s.Z[j, 2] - s.Z[j, 1]); sg = np.where(s.M[j, 4] == 1, 1., -1.); N = np.where((K[j] == 0)[:, None], np.stack([sg * W, 0 * W], 1), np.stack([0 * W, sg * W], 1)); fa = [(XX, N, s.M[j, 0], j)]
        act = (s.own < 0) & (s.rf >= 0); i, a, b = s.panels(XQ, act, 16 if s.soft.any() else 1); z = (a[:, None] + (b - a)[:, None] * x).ravel(); j = np.repeat(i, 10); XX = XQ(j, z); u = ((b - a)[:, None] * w).ravel(); d = s.T[j, 4:6] - s.T[j, 2:4]; th = s.T[j, 0] + z * (s.T[j, 1] - s.T[j, 0]); q = P[j]; dl = np.where((q[:, 0] == 0)[:, None], np.stack([-d[:, 1], d[:, 0]], 1) * u[:, None], -(q[:, 7] * q[:, 4] * (s.T[j, 1] - s.T[j, 0]) * u)[:, None] * np.stack([np.cos(th), np.sin(th)], 1)); fa.append((XX, dl, s.Q[j, 0], j + nM))
        return fa, P
    def rows(s, scene, o, xy=1, body=None, vw=None, vol=0):
        """rows 1, tx, ty by parts (xy = 0: tx, ty over the volume) -> B, and sets o.r"""
        g, t = s.g, s.t; fa, P = s.face_points(); nM = len(s.M); X = np.concatenate([f[0] for f in fa]); N = np.concatenate([f[1] for f in fa]); lf = np.concatenate([f[2] for f in fa]); fi = np.concatenate([f[3] for f in fa]); od = np.lexsort((fi, lf)); X, N, lf, fi = X[od], N[od], lf[od], fi[od]
        p = scene.ops(t, g, X, None, lf, np.full(len(X), -1), None, body, vw); s.nface = len(X); st = np.r_[0, np.flatnonzero(np.diff(fi) != 0) + 1, len(fi)]; f = fi[st[:-1]]; blk = np.searchsorted(p.gp, st[:-1], side='right') - 1; m = np.diff(p.dp); n = o.n
        DD = np.where(s.isown[p.D], -1 - p.D, 1 + p.D); Dm = np.zeros((len(m), m.max()), np.int64)
        for i in range(len(m)): Dm[i, :m[i]] = DD[p.dp[i]:p.dp[i + 1]]
        mouth = f < nM; q = f - nM; rA = np.where(mouth, s.ra[np.minimum(f, nM - 1)], s.rf[np.maximum(q, 0)] if len(s.rf) else -1); rB = np.where(mouth, s.rb[np.minimum(f, nM - 1)], s.rs[np.maximum(q, 0)] if len(s.rs) else -1); I, J, Z = [], [], []; tot = int(6 * m[blk].sum()); BU = np.zeros((s.nr, 3, o.nU)); U = np.arange(o.nU); fl = np.einsum('qik,qi->qk', p.T, N); fn = np.repeat(np.arange(len(f)), np.diff(st))
        for r, sg in ((rA, 1.), (rB, -1.)):
            rr = r[fn]; T = (X - s.a[rr]) / s.l[rr]; i, j, z = np.empty(tot, np.int64), np.empty(tot, np.int64), np.empty(tot); k = _moments(p.bp, m, st, p.gp, p.V, N[:, 0], N[:, 1], T, mouth, blk, Dm, n, r, np.full(len(r), sg), i, j, z); I.append(i[:k]); J.append(j[:k]); Z.append(z[:k]); v = rr >= 0
            for c, h_ in enumerate((np.ones(len(X)), T[:, 0], T[:, 1])): np.add.at(BU[:, c], rr[v], sg * (h_[:, None] * fl)[v])
        # walls: a rigid motion's flux depends on the end points alone
        body = body or scene.body; vw = scene.vw if vw is None else vw; x10, w10 = np.polynomial.legendre.leggauss(10); x10, w10 = .5 * (x10 + 1), .5 * w10
        for i in np.flatnonzero((s.own >= 0) & (s.rf >= 0)):
            r = s.rf[i]; q = P[i]; sg = -1. if q[0] == 1 and q[7] < 0 else 1.; A, C = s.T[i, 2:4], s.T[i, 4:6]; d = sg * (C - A); nn = np.array([-d[1], d[0]]); b = s.own[i]; th = s.T[i, 0] + x10 * (s.T[i, 1] - s.T[i, 0])
            if q[0] == 0: Y = A + x10[:, None] * (C - A); ds = nn * w10[:, None]
            else: e = np.stack([np.cos(th), np.sin(th)], 1); Y = q[2:4] + q[4] * e; ds = -(q[7] * q[4] * (s.T[i, 1] - s.T[i, 0]) * w10)[:, None] * e
            tt = (Y - s.a[r]) / s.l[r]
            if b < scene.nr:
                c = body[scene.rigid[b]]['c']; j = 3 * b; BU[r, 0, j:j + 2] += nn; BU[r, 0, j + 2] += .5 * ((C - A) @ (C - c + A - c)) * sg; R = Y - c; e3 = -R[:, 1] * ds[:, 0] + R[:, 0] * ds[:, 1]
                for k in (0, 1): BU[r, 1 + k, j:j + 2] += tt[:, k] @ ds; BU[r, 1 + k, j + 2] += tt[:, k] @ e3
            else:
                BU[r, 0, -1] += nn @ vw
                for k in (0, 1): BU[r, 1 + k, -1] += tt[:, k] @ (ds @ vw)
        qi = np.arange(len(o.X)); r = s.inv; tq = (o.X - s.a[r]) / s.l[r]; mean = np.stack([np.bincount(r, o.W * tq[:, k], s.nr) / s.A for k in (0, 1)], 1); z = tq - mean[r]; o.r = (qi, r, np.stack([np.ones(len(r)), z[:, 0], z[:, 1]]), s.nr); o.rmat = s.pm
        srt = np.argsort(r, kind='stable'); gb = np.repeat(np.arange(len(o.gl)), np.diff(o.gp)); ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=s.nr))]
        if xy:
            z0 = np.zeros(len(r)); rw = np.stack([z0, -o.W / s.l[r, 0], z0]); a = S._rows2(o.gp, o.dp, o.bp, o.D, o.V, np.zeros_like(o.V), ptr, srt, gb[srt], rw[:, srt], n); rw = np.stack([z0, z0, -o.W / s.l[r, 1]]); b = S._rows2(o.gp, o.dp, o.bp, o.D, np.zeros_like(o.V), o.V, ptr, srt, gb[srt], rw[:, srt], n)
            for v in (a, b): I.append(v[0]); J.append(v[1]); Z.append(v[2])
            for k in (0, 1): np.add.at(BU[:, 1 + k], r, -(o.W / s.l[r, k])[:, None] * o.T[:, k])
        B = sp.csr_matrix((np.concatenate(Z), (np.concatenate(I), np.concatenate(J))), (3 * s.nr, 2 * n))
        if xy: Mn = sp.csr_matrix((-mean.ravel(), (np.stack([3 * np.arange(s.nr) + 1, 3 * np.arange(s.nr) + 2], 1).ravel(), np.repeat(3 * np.arange(s.nr), 2))), (3 * s.nr,) * 2) + sp.eye(3 * s.nr); B = Mn @ B; BU[:, 1:] -= mean[:, :, None] * BU[:, :1]
        else:
            keep = sp.diags(np.tile([1., 0, 0], s.nr)); rw = np.stack([np.zeros(len(r)), o.W * z[:, 0], o.W * z[:, 1]]); v = S._rows2(o.gp, o.dp, o.bp, o.D, o.Gx, o.Gy, ptr, srt, gb[srt], rw[:, srt], n); B = keep @ B + sp.csr_matrix((v[2], (v[0], v[1])), B.shape); dv = o.dT[:, 0, 0] + o.dT[:, 1, 1]; BU[:, 1:] = 0
            for k in (0, 1): np.add.at(BU[:, 1 + k], r, rw[1 + k][:, None] * dv)
        two = (s.idx[s.pl] >= 0).sum(1) > 1
        if vol and two.any():
            v = S._rows2(o.gp, o.dp, o.bp, o.D, o.Gx, o.Gy, ptr, srt, gb[srt], (o.r[2] * o.W)[:, srt], n); on = np.repeat(two, 3).astype(float); B = sp.diags(1 - on) @ B + sp.diags(on) @ sp.csr_matrix((v[2], (v[0], v[1])), B.shape); dv = o.dT[:, 0, 0] + o.dT[:, 1, 1]; BV = np.zeros_like(BU)
            for k in range(3): np.add.at(BV[:, k], r, (o.W * o.r[2][k] * dv.T).T)
            BU[two] = BV[two]
        o.zeroed = [0, 0., 0]; o.tiny = float((s.A / s.H ** 2).min()); m = np.stack([np.bincount(r, o.W * o.r[2][k] ** 2, s.nr) for k in range(3)], 1).ravel(); B.eliminate_zeros(); return sp.hstack([B, sp.csr_matrix(BU.reshape(-1, o.nU))], format='csr'), m
def metric(B, d, free, nr, c=3):
    """block-diagonal T that makes each piece's three rows orthonormal over its free functions at unit energy -> T, least singular value of the unit rows"""
    G = B.tocsr(); s = np.where((d > 0) & free, 1 / np.sqrt(np.where(d > 0, d, 1)), 0); T = np.zeros((nr, c, c)); least = 1.
    for i in range(nr):
        a, b = G.indptr[c * i], G.indptr[c * i + c]; u, k = np.unique(G.indices[a:b], return_inverse=True); D = np.zeros((c, len(u))); D[np.repeat(np.arange(c), np.diff(G.indptr[c * i:c * i + c + 1])), k] = G.data[a:b] * s[G.indices[a:b]]; q = np.sqrt((D * D).sum(1)); q = np.where(q > 0, q, 1); D /= q[:, None]; U, sv, _ = np.linalg.svd(D, full_matrices=False); sv = np.r_[sv, np.zeros(c - len(sv))]; least = min(least, sv.min()); T[i] = (U[:, :c] / np.where(sv > 0, sv, 1)).T @ np.diag(1 / q) if U.shape[1] == c else np.diag(1 / q)
    j = c * np.arange(nr)[:, None, None]; I = np.broadcast_to(j + np.arange(c)[None, :, None], T.shape); J = np.broadcast_to(j + np.arange(c)[None, None], T.shape); return sp.csr_matrix((T.ravel(), (I.ravel(), J.ravel())), (c * nr,) * 2), float(least)
