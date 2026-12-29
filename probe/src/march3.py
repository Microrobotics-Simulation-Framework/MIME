"""March of soft bodies in 3-D that wear their own spline grids (r7c3d's form, no thin-layer functions: closer lines instead), store stretch and speed on their own points, in water that carries itself.
Time rule (r7car, r7ate): each step in two shares, 3/4 mirrored and 1/4 plain, each solved at its own middle place; all matter moves from x - T/2 u to x + T/2 u.
Every body is rubber: energy G/2 |F|^2 less its rest pull. No body is called rigid, soft, near or far.   python march3.py SCENE key=value ..."""
import sys, os, json, time, copy, mmap, resource, pickle, tempfile, numpy as np, scipy.linalg as la
import scene3 as sc, soft3 as s3
from soft3 import gauss, smooth, boxjet
from kern import HI, boxes, columns, pattern, scatter, fold
from kern2 import mapev, mapinv, basis, raw
NP = int(os.environ.get('NP', '1')); NOBOX = np.zeros((1, 3, 3, 2), np.int64); NOC = np.zeros(0)
def shm(*n): return np.frombuffer(mmap.mmap(-1, max(8, int(np.prod(n)) * 8)), float)[:int(np.prod(n))].reshape(n)
def split(f):
    """f(i) for i < NP side by side; what they return comes back in a list"""
    if NP == 1: return [f(0)]
    ps = []
    for i in range(NP):
        q = tempfile.mktemp(dir='/dev/shm'); pid = os.fork()
        if pid == 0:
            rc = 1
            try: pickle.dump(f(i), open(q, 'wb'), 4); rc = 0
            except BaseException: import traceback; traceback.print_exc()
            finally: os._exit(rc)
        ps.append((pid, q))
    ok = [os.waitpid(p, 0)[1] == 0 for p, _ in ps]
    if not all(ok): raise RuntimeError('a helper died')
    o = [pickle.load(open(q, 'rb')) for _, q in ps]; [os.remove(q) for _, q in ps]; return o


class Cloth:
    """a body and its grid's own map: even cubic splines past the coat; the body's motion fitted, continued with the least third slopes"""
    def __init__(s, body, reach, mh, X, w, mir, lam):
        s.b = body; s.h, s.w, s.ln, s.mir = body.h, body.w, body.ln, mir; L = s.h + reach; m = np.maximum(4, np.round(2 * L / mh)).astype(int); s.mh = float(np.max(2 * L / m)); s.lo = -s.mh * m / 2; s.n = m + 3; a, g = gauss(4); G = []
        for d in range(3):
            D = [np.zeros((s.n[d], s.n[d])) for _ in range(4)]; I = np.arange(m[d])
            for u, v in zip(a, g):
                t = 1 - u; N = [np.array([t**3, 3 * u**3 - 6 * u * u + 4, 3 * t**3 - 6 * t * t + 4, u**3]) / 6, np.array([-t * t, 3 * u * u - 4 * u, 4 * t - 3 * t * t, u * u]) / 2, np.array([t, 3 * u - 2, 3 * t - 2, u]), np.array([-1, 3, -3, 1.])]
                for k in range(4):
                    for i in range(4):
                        for j in range(4): np.add.at(D[k], (I + i, I + j), v * N[k][i] * N[k][j] * s.mh**(1 - 2 * k))
            G.append(D)
        from math import factorial as f; K = lambda a, b, c: np.kron(np.kron(G[0][a], G[1][b]), G[2][c]); R = sum(f(o) / f(a) / f(b) / f(o - a - b) * z * K(a, b, o - a - b) for o, z in ((3, 1.), (2, 1e-6)) for a in range(o + 1) for b in range(o + 1 - a)); s.N = int(np.prod(s.n)); s.I = np.empty((len(X), 64), np.int64); s.B = np.empty((len(X), 64)); basis(X, s.lo, s.mh, s.n, s.I, s.B); s.wt = w; import scipy.sparse as sp; s.M = sp.csr_matrix((s.B.ravel(), s.I.ravel(), np.arange(0, 64 * len(X) + 1, 64)), (len(X), s.N)); del s.I, s.B; A = (s.M.T @ sp.diags(w) @ s.M).toarray()
        if mir: A = A + s.flip(s.flip(A).T).T
        s.A0, s.R3 = A, R; s.A = A + lam * R + 1e-15 * np.eye(s.N); s.L = la.cho_factor(s.A, lower=True, check_finite=False); g = [s.lo[d] + s.mh * (np.arange(s.n[d]) - 1) for d in range(3)]; s.X0 = np.stack(np.meshgrid(*g, indexing='ij'), -1); s.c = None; s.last = None; s.cut = False      # numbers of the map X -> X
    def price(s, lam): s.A = s.A0 + lam * s.R3 + 1e-15 * np.eye(s.N); s.L = la.cho_factor(s.A, lower=True, check_finite=False)      # R7RNA: another price on third slopes, from now on
    def flip(s, A): return A.reshape(*s.n, -1)[:, ::-1].reshape(A.shape)
    def fit(s, v):                                 # v at the body's points
        b = s.M.T @ (s.wt[:, None] * v)
        if s.mir: b = b + s.flip(b) * [1, -1, 1]
        z = la.cho_solve(s.L, b); z += la.cho_solve(s.L, b - s.A @ z); return z.reshape(*s.n, 3)
    def place(s, c0, Q): s.c = s.X0 @ np.array(Q).T + c0; return s
    def moved(s, d): o = copy.copy(s); o.c = s.c + d; o.last = None; return o
    def at(s, X): x, J, M = np.empty((len(X), 3)), np.empty((len(X), 3, 3)), np.empty((len(X), 3, 3, 3)); mapev(s.c, s.lo, s.mh, np.ascontiguousarray(X), x, J, M); return x, J, M
    def fwd(s, X):
        far = X[:, 0] > 90; x, J, M = s.at(np.where(far[:, None], 0., X)); J[far] = np.eye(3); M[far] = 0; det = np.linalg.det(J); Ji = np.linalg.inv(J); dl = np.einsum('nab,nbac->nc', Ji, M); dP = (M - J[:, :, :, None] * dl[:, None, None]) / det[:, None, None, None]; return x, J / det[:, None, None], Ji, dP, det, J, M
    def inv(s, x):
        if s.last is not None and s.last[0] is x: return s.last[1]
        x0, J, _ = s.at(np.zeros((1, 3))); X = np.ascontiguousarray((x - x0) @ np.linalg.inv(J[0]).T); far = (np.abs(X) - s.h).max(1) > 2.2 * s.w; Y = np.full(x.shape, 99.); k = np.flatnonzero(~far); Z = np.ascontiguousarray(X[k]); mapinv(s.c, s.lo, s.mh, np.ascontiguousarray(x[k]), Z); Y[k] = Z; s.last = (x, Y); return Y
    def dist(s, x):                                # jets in the room of the rest shape's way out
        X = s.inv(x); n = len(X); u = []; far = X[:, 0] > 90
        for k in range(3): j = np.zeros((10, n)); j[0] = np.where(far, 0, X[:, k]); j[1 + k] = 1; u.append(j)
        r = boxjet(u, s.h, 0); _, _, Ji, _, _, _, M = s.fwd(X); g = np.einsum('an,nai->ni', r[1:4], Ji); H = np.stack([[r[HI[i, j]] for j in range(3)] for i in range(3)]); H = np.einsum('abn,nai,nbj->nij', H, Ji, Ji, optimize=True) - np.einsum('nk,nkab,nai,nbj->nij', g, M, Ji, Ji, optimize=True); o = np.zeros((10, n)); o[0] = np.where(far, 99., r[0]); o[1:4] = g.T * ~far
        for i in range(3):
            for j in range(i, 3): o[HI[i, j]] = H[:, i, j] * ~far
        if s.cut:                                  # other bodies feel this one's distance to 1.2 coats; from there to 2.1 it goes smoothly to infinity
            k = np.flatnonzero((o[0] > 1.2 * s.w) & (o[0] < 90)); d = o[0, k]; a = .9 * s.w; t = (d / s.w - 1.2) / .9; g = t < .97; v = np.where(g, t, .5); S, S1, S2 = 1 - smooth(v), -30 * v**2 * (1 - v)**2 / a, -60 * v * (1 - v) * (1 - 2 * v) / a**2; f, f1 = d / S, 1 / S - d * S1 / S**2; f2 = -2 * S1 / S**2 - d * S2 / S**2 + 2 * d * S1**2 / S**3; q = s3.comp(o[:, k], f, f1, f2); q[0] = np.where(g, q[0], 99.); q[1:] *= g; o[:, k] = q
        return o


class Place(s3.Model):
    """the form at one place: s.bd = maps; s.al = density / time; s.tm the elastic time"""
    def lines(s, d, b): i, o = b.ln[d]; a = b.h[d]; return s3.uniq(np.r_[i, [0.] * int(d == 1 and s.mir), -a - o, a + o, -a - 1.35 * s.w, a + 1.35 * s.w])
    def rest(s, n):                                # each body's pieces in its rest shape, fixed for good: (X, w, label), inside first
        R = []; s.side = {}
        for k, b in enumerate(s.bd):
            e = [s.lines(d, b) for d in range(3)]; E = np.stack(np.meshgrid(*[np.arange(len(v) - 1) for v in e], indexing='ij'), -1).reshape(-1, 3); lo = np.stack([e[d][E[:, d]] for d in range(3)], 1); hi = np.stack([e[d][E[:, d] + 1] for d in range(3)], 1); mid = (lo + hi) / 2; ins = (np.abs(mid) < b.h).all(1); half = mid[:, 1] > 0 if s.mir else np.ones(len(mid), bool); c = n - (hi - lo < .3 * s.w).astype(int) - (hi - lo < .06 * s.w); key = c @ np.array([10000, 100, 1])
            for lab in (1, 0):
                for v in np.unique(key):
                    q = np.flatnonzero((key == v) & (ins == lab) & half)
                    if not len(q): continue
                    g = [gauss(m) for m in c[q[0]]]; g3 = np.stack(np.meshgrid(*[a[0] for a in g], indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', *[a[1] for a in g]).ravel()
                    for r in np.array_split(q, max(1, len(q) * len(w3) // 6000)): s.side[len(R)] = (lo[r], hi[r], c[q[0]]); R.append((k, (k + 1) * lab, lo[r][:, None] + (hi[r] - lo[r])[:, None] * g3, (2 if s.mir else 1) * np.prod(hi[r] - lo[r], 1)[:, None] * w3))
        return R
    def shares(s, x, own=None):                    # smooth parting of the sums: each coat's part, nought on all other bodies
        p, d = [], []
        for b in s.bd: X = b.inv(x); a = np.abs(X) - b.h; p.append(np.prod(1 - smooth((a / s.w - 1) / .35), -1)); q = np.maximum(a, 0); d.append(np.sqrt((q**2).sum(1)))
        o = []
        for k in range(len(p)):
            v = p[k].copy()
            for j in range(len(p)):
                if j != k: v *= 1 - p[j] * (1 - smooth(d[j] / np.maximum(d[k] + d[j], 1e-12)))
            o.append(v)
        return o, np.any([v == 0 for v in d], 0)
    def cloud(s, R, nr):                           # all points of this place: list of (x, w, label)
        out = []; s.dmin = 9.; extra = []
        for n_, (k, lab, X, w) in enumerate(R):
            x, _, _, _, det, _, _ = s.bd[k].fwd(X.reshape(-1, 3)); s.dmin = min(s.dmin, float(det.min()))
            if not lab: w = w * (det * s.shares(x)[0][k]).reshape(w.shape); w = np.where(((x > 0) & (x < s.room)).all(1).reshape(w.shape), w, 0)
            if not lab and s.blind: w = np.where(s.blind(np.abs(X) - s.bd[k].h, X, x.reshape(X.shape)), 0, w)
            if not lab and s.deep and n_ in s.side:
                m = s.crossed(k, *s.side[n_][:2])
                if m.any(): w = np.where(m[:, None], 0, w); extra += s.halved(k, *(v[m] for v in s.side[n_][:2]), s.side[n_][2], s.deep)
            out.append((x.reshape(X.shape), w, lab))
        a, g = gauss(nr); g3 = np.stack(np.meshgrid(a, a, a, indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', g, g, g).ravel(); E = np.stack(np.meshgrid(*[np.arange(round(L / s.h)) for L in s.room], indexing='ij'), -1).reshape(-1, 3); E = E[(E[:, 1] + .5) * s.h > s.room[1] / 2] if s.mir else E
        for q in np.array_split(np.arange(len(E)), max(1, len(E) * nr**3 // 6000)):
            x = (E[q][:, None] + g3) * s.h; o, ins = s.shares(x.reshape(-1, 3)); w = ((1 - sum(o)) * ~ins).reshape(x.shape[:2]) * w3 * s.h**3 * (2 if s.mir else 1); w[w < 1e-13] = 0; j = w.max(1) > 0
            if j.any(): out.append((x[j], w[j], 0))
        return out + extra
    blind = None; deep = 0; order = 1                            # R7RNA: deep = how often a coat cell cut by the room's wall is halved towards it; order = -1: sums taken in the other order
    def crossed(s, k, lo, hi):
        t = np.linspace(0, 1, 3); g = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3); x = s.bd[k].fwd((lo[:, None] + (hi - lo)[:, None] * g).reshape(-1, 3))[0].reshape(len(lo), -1, 3); e = np.minimum(x, s.room - x).min(-1); return (e.min(1) < 0) & (e.max(1) > 0)
    def halved(s, k, lo, hi, c, deep):
        L, H = [], []; t = np.linspace(0, 1, 3); g = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3)
        for it in range(deep):                     # halve along the rest direction in which the distance to the wall changes most
            X = lo[:, None] + (hi - lo)[:, None] * g; x = s.bd[k].fwd(X.reshape(-1, 3))[0].reshape(X.shape); e = np.minimum(x, s.room - x).min(-1).reshape(-1, 3, 3, 3); a = np.stack([np.abs(e[:, 2] - e[:, 0]).max((1, 2)), np.abs(e[:, :, 2] - e[:, :, 0]).max((1, 2)), np.abs(e[:, :, :, 2] - e[:, :, :, 0]).max((1, 2))], 1).argmax(1); i = np.arange(len(lo)); m = (lo + hi)[i, a] / 2; h1, l2 = hi.copy(), lo.copy(); h1[i, a] = m; l2[i, a] = m; lo, hi = np.concatenate([lo, l2]), np.concatenate([h1, hi]); m = s.crossed(k, lo, hi)
            if it < deep - 1: L.append(lo[~m]); H.append(hi[~m]); lo, hi = lo[m], hi[m]
        lo, hi = np.concatenate(L + [lo]), np.concatenate(H + [hi]); a = [gauss(m) for m in c]; g3 = np.stack(np.meshgrid(*[v[0] for v in a], indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', *[v[1] for v in a]).ravel(); out = []
        for r in np.array_split(np.arange(len(lo)), max(1, len(lo) * len(w3) // 6000)):
            X = lo[r][:, None] + (hi[r] - lo[r])[:, None] * g3; x, _, _, _, det, _, _ = s.bd[k].fwd(X.reshape(-1, 3)); w = ((2 if s.mir else 1) * np.prod(hi[r] - lo[r], 1)[:, None] * w3) * (det * s.shares(x)[0][k]).reshape(len(r), -1); w = np.where(((x > 0) & (x < s.room)).all(1).reshape(w.shape), w, 0); x = x.reshape(X.shape); j = w.max(1) > 0
            if j.any(): out.append((x[j], w[j], 0))
        return out
    def flow(s, x, slopes=False):                  # speed (and slopes) at points
        n = len(x); G = shm(n, 12); x = np.clip(x, 0, s.room); ch = np.array_split(np.arange(n), max(1, n // 8000))
        def f(i):
            for q in ch[i::NP]:
                if len(q): X, P, Q, dP, phi = s.factors(x[q]); g = np.empty((len(q), 12)); raw(X, phi, s.kn, s.nk, s.fb, NOBOX, s.off, s.shp, P, Q, dP, s.c[:, 0], NOC[None], g); G[q] = g
        split(f); return (G[:, 9:], G[:, :9].reshape(-1, 3, 3)) if slopes else G[:, 9:]
    def build(s, pts, data):
        """data(i, w) -> (matrix root (points, r, 12), pull (points, 12)) of batch i"""
        t0 = time.time()
        def each(i):
            for b in list(range(i, len(pts), NP))[::s.order]:
                x, w, lab = pts[b]; ne, nq = w.shape; X, P, Q, dP, phi = s.factors(x.reshape(-1, 3))
                for e in range(ne):
                    if w[e].max() > 1e-15: j = slice(e * nq, (e + 1) * nq); a = (X[:, j].copy(), phi[:, j].copy()); bx = np.zeros((len(s.F), 3, 3, 2), np.int64); m = boxes(a[0], a[1], s.kn, s.nk, s.fb, bx); I = np.empty(m, np.int64); columns(bx, s.off, s.shp, I); yield b, e, a[0], a[1], P[:, j].copy(), Q[:, j].copy(), dP[:, j].copy(), bx, I
        S = sum(split(lambda i: [np.asarray(z[-1], np.int32) for z in each(i)]), []); live = np.zeros(s.N0, bool)
        for I in S: live[I] = True
        live |= live[s.tw]; live &= ~s.dead; own = s.tw == np.arange(s.N0); p = 1 if s.mir else 0; ok = live & (np.arange(s.N0) <= s.tw) & (~own | (s.sg == p) | (p == 0)); k = np.full(s.N0, -1); k[ok] = np.arange(ok.sum()); s.N = int(ok.sum()); s.sp = [0, s.N]; s.new = [(np.where(k >= 0, k, k[s.tw]), np.where(k >= 0, 1., p * s.sg))]; k, sg = s.new[0]; k = np.where(sg != 0, k, -1)
        seen = {}; L = []; ep = [0]
        for I in S:
            h = (len(I), int(I[0]), int(I[-1]), hash(I.tobytes()))
            if h not in seen: j = np.unique(k[I]); j = j[j >= 0]; seen[h] = 1; L.append(j); ep.append(ep[-1] + len(j))
        s.ip, s.idx = pattern(s.N, np.array(ep), np.concatenate(L)); t1 = time.time(); del S, L; nz = len(s.idx); V = [shm(nz) for _ in range(NP)]; Fs = shm(NP, s.N)
        def work(i):
            for b, e, X, phi, P, Q, dP, bx, I in each(i):
                x, w, lab = pts[b]; nq = w.shape[1]; B = np.empty((12 * nq, len(I))); raw(X, phi, s.kn, s.nk, s.fb, bx, s.off, s.shp, P, Q, dP, NOC, B, NOC[None]); q = k[I]; l = np.unique(q); l = l[l >= 0]; B = fold(B, np.where(q >= 0, np.searchsorted(l, q), -1), sg[I], len(l)); T, g = data(b, e); Fs[i][l] += g.ravel() @ B; B = (T @ B.reshape(nq, 12, -1)).reshape(-1, len(l)); scatter(s.ip, s.idx, V[i], l, B.T @ B)
        split(work); s.val = V[0] if NP == 1 else sum(V[1:], V[0]); s.val = np.array(s.val); s.b = Fs.sum(0)[:, None]; s.tb = (round(t1 - t0, 1), round(time.time() - t1, 1))


ST = np.zeros((6, 12)); ST[0, 0] = ST[1, 4] = ST[2, 8] = 2**.5; ST[3, 1] = ST[3, 3] = ST[4, 2] = ST[4, 6] = ST[5, 5] = ST[5, 7] = 1; SP = np.zeros((3, 12)); SP[0, 9] = SP[1, 10] = SP[2, 11] = 1; I3 = np.eye(3)
def middle(f, x, T, tol=1e-6, mx=25):              # Y + T/2 f(Y) = x
    Y = x - T / 2 * f(x); j = np.arange(len(x))
    for _ in range(mx):
        Z = x[j] - T / 2 * f(Y[j]); d = np.abs(Z - Y[j]).max(1); Y[j] = Z; j = j[d > tol]
        if not len(j): break
    return Y


class March:
    def __init__(s, scene, G, rho, rb=None, h=1., near=(.05, .15), n=5, nr=5, mh=.5, lam=1e-9, reach=1.5, its=6, tol=1e-3, share=.25, ct=3e-6):
        nb = len(scene['bodies']); s.sc = scene; s.G, s.rho, s.rb, s.its, s.tol, s.e, s.n, s.nr, s.ct = np.array(G, float), rho, np.array(rb or [1.] * nb), its, tol, share, n, nr, ct
        m = s.m = Place(dict(scene, al=0., loads={}), h, .5 * h, near, h, wall=False); base = m.bd; s.R = m.rest(n); s.X = [np.concatenate([X.reshape(-1, 3) for k, l, X, w in s.R if l == b + 1]) for b in range(nb)]; s.V = [np.concatenate([w.ravel() for k, l, X, w in s.R if l == b + 1]) for b in range(nb)]
        if m.mir: s.V = [v / 2 for v in s.V]
        m.bd = [Cloth(b, reach * h, mh * h, X, V, m.mir, lam).place(b.c, b.Q) for b, X, V in zip(base, s.X, s.V)]; s.V = [v * (2 if m.mir else 1) for v in s.V]
        for b in m.bd: b.cut = nb > 1
        s.at = np.cumsum([0] + [len(v) for v in s.V]); s.Va, s.Xa = np.concatenate(s.V), np.concatenate(s.X); s.of = np.repeat(np.arange(nb), np.diff(s.at)); s.x = np.concatenate([b.fwd(X)[0] for b, X in zip(m.bd, s.X)]); z = len(s.x); s.v = np.zeros((z, 3)); s.F = np.tile(I3, (z, 1, 1)); s.u, s.g = np.zeros((z, 3)), np.zeros((z, 3, 3)); s.old = None; s.t = 0.; s.K0 = s.W0 = 0.; s.sum = dict(lost=0., work=0., num=0.)
        s.told = None; s.kap = 1e5; i = [0]; s.where = {}; seen = [0] * nb                 # batch number -> stored points
        for b, (k, l, X, w) in enumerate(s.R):
            if l: c = w.size; s.where[b] = s.at[k] + seen[k]; seen[k] += c
    def share(s, T, mir, load):
        m0 = s.m; nb = len(m0.bd); tm = T / 2 if mir else T; f = load(s.Xa, s.of, s.t + T / 2); x0, v0, F0 = s.x, s.v, s.F; G = s.G[s.of]; tim = np.zeros(4); hist = []
        for it in range(s.its):
            m = copy.copy(m0); m.al = s.rho / tm; m.bd = [b.moved(b.fit(T / 2 * s.u[s.at[k]:s.at[k + 1]])) for k, b in enumerate(m0.bd)]; t0 = time.time(); pts = m.cloud(s.R, s.nr); fl = [i for i in range(len(pts)) if not pts[i][2]]; n_ = np.cumsum([0] + [pts[i][1].size for i in fl]); xf = np.concatenate([pts[i][0].reshape(-1, 3) for i in fl]); wf = np.concatenate([pts[i][1].ravel() for i in fl]); wo = np.zeros((len(xf), 3)); j = np.flatnonzero(wf > 0); t1 = time.time()
            if s.rho and s.old: y = xf[j] - (T / 2 * s.flow(xf[j]) if s.flow else 0); wo[j] = s.old(y)
            t2 = time.time(); Fm = np.linalg.solve(I3 - T / 2 * s.g, F0); B = Fm @ Fm.transpose(0, 2, 1); ev_ = np.linalg.eigvalsh(B); q = G * np.sqrt(ev_[:, 0] * ev_[:, 1]); sig = G[:, None, None] * (B - I3) + (G - q)[:, None, None] * I3 + (0 if mir else T / 2 * G[:, None, None] * (B @ s.g @ B + B @ s.g.transpose(0, 2, 1) @ B)); at = {b: n_[i] for i, b in enumerate(fl)}
            if s.told is not None: Ut = s.told(x0 + T / 2 * s.u, s.t + T / 2)
            def data(b, e):
                x, w, lab = pts[b]; nq = w.shape[1]; w = w[e]
                if not lab: a = at[b] + e * nq; r = np.zeros((nq, 12)); r[:, 9:] = (w * m.al)[:, None] * wo[a:a + nq]; R = ST if not m.al else np.r_[ST, m.al**.5 * SP]; return w[:, None, None]**.5 * R, r
                i = slice(s.where[b] + e * nq, s.where[b] + (e + 1) * nq); S = np.einsum('qjl,ik->qijkl', G[i][:, None, None] * B[i], I3) + np.einsum('q,il,jk->qijkl', q[i], I3, I3); S = T / 2 * S
                if not mir: b_ = B[i]; S = S + T / 2 * G[i][:, None, None, None, None] * (np.einsum('qik,qjl->qijkl', b_, b_) + np.einsum('qil,qjk->qijkl', b_, b_))
                S = S.reshape(nq, 9, 9); d, U = np.linalg.eigh(S); al = m.al * s.rb[s.of[i]] if s.told is None else np.full(nq, s.kap); R = np.zeros((nq, 12, 12)); R[:, :9, :9] = np.sqrt(np.maximum(d, 0))[:, :, None] * U.transpose(0, 2, 1); R[:, 9:, 9:] = np.sqrt(al)[:, None, None] * I3
                r = np.empty((nq, 12)); r[:, :9] = (S @ s.g[i].reshape(nq, 9, 1))[:, :, 0] - sig[i].reshape(nq, 9); r[:, 9:] = f[i] + al[:, None] * (v0[i] if s.told is None else Ut[i]); return w[:, None, None]**.5 * R, w[:, None] * r
            m.build(pts, data); t3 = time.time(); m.c0 = getattr(s, 'c', None); m.power = float(s.Va @ (s.rho / tm * s.rb[s.of] * (s.u**2).sum(1) + np.abs(f * s.u).sum(1))); s.keep = (m, pts, data) if getattr(s, 'hold', 0) else None; m.solve(shift=getattr(s, 'lift', 1e-10), tol=s.ct, itmax=200); s.c = m.c; m.c0 = m.cs = None; m.idx = m.val = m.ip = None; t4 = time.time(); xb = np.concatenate([p[0].reshape(-1, 3) for p in pts if p[2]]); u, g = m.flow(xb, True); ch = float(np.sqrt((s.Va @ ((u - s.u)**2).sum(1)) / max(1e-300, s.Va @ (u**2).sum(1)))); cg = float(np.abs(T * (g - s.g)).max()); s.u, s.g, s.flow = np.array(u), np.array(g), m.flow; tim += [t1 - t0, t2 - t1, t3 - t2, t4 - t3]; hist.append(ch)
            if ch < s.tol: break
        Fm = np.linalg.solve(I3 - T / 2 * s.g, F0); s.F = Fm + T / 2 * s.g @ Fm; s.x = x0 + T * s.u; s.v = 2 * s.u - v0 if mir else s.u.copy(); s.m2 = m
        uf, gf = np.zeros((len(xf), 3)), np.zeros((len(xf), 3, 3)); uf[j], gf[j] = m.flow(xf[j], True); un = 2 * uf - wo if mir else uf; rb = s.rho * s.rb[s.of]; sq = lambda a: (a**2).sum(tuple(range(1, a.ndim)))
        W = lambda F: .5 * float((G * s.Va) @ (sq(F) - 3)); kin = .5 * s.rho * float(wf @ sq(un)); ks = .5 * float((rb * s.Va) @ sq(s.v)); s.rubw = 0.; rub = T * .5 * float(wf @ sq(gf + gf.transpose(0, 2, 1))); num = 0. if mir else .5 * s.rho * float(wf @ sq(uf - wo)) + .5 * float((rb * s.Va) @ sq(s.u - v0)) + T * T / 4 * float((s.Va * G) @ sq(Fm.transpose(0, 2, 1) @ (s.g + s.g.transpose(0, 2, 1)) @ Fm)); work = T * float(s.Va @ (s.u * f).sum(1)); carr = .5 * s.rho * float(wf @ sq(wo)); s.t += T
        push = None
        if s.told is not None: q_ = s.kap * s.Va[:, None] * (Ut - s.u); xm = x0 + T / 2 * s.u; push = [(T * q_.sum(0)).tolist(), (T * np.cross(xm - s.Va @ xm / s.Va.sum(), q_).sum(0)).tolist()]
        return m, dict(push=push, kin=kin, ks=ks, rub=rub, num=num, work=work, W=W(s.F), it=len(hist), ch=hist[-1], cg=cg, hist=[round(v, 5) for v in hist], dmin=m.dmin, vol=float(wf.sum() + s.Va.sum()) / m.room.prod() - 1, N=m.N, npt=len(xf) + len(s.x), cgit=m.it, tim=np.round(tim, 1).tolist(), tb=m.tb, carr=carr, wf=(xf, wf))
    def go(s, T, mir, load):
        m0 = s.m.bd; f0 = getattr(s, 'gflow', None); old = s.old; s.flow = f0; m, r = s.share(T, mir, load); s.m = copy.copy(m); s.m.bd = [b.moved(b.c - a.c) for a, b in zip(m0, m.bd)]; s.gflow = m.flow
        s.old = (lambda y: (lambda Y: 2 * m.flow(Y) - (old(2 * Y - y) if old else 0))(middle(m.flow, y, T))) if mir else (lambda y: m.flow(middle(m.flow, y, T))); return r
    def step(s, dt, load):
        t0 = time.time(); a = s.go((1 - s.e) * dt, True, load); b = s.go(s.e * dt, False, load); q = (a, b); K = b['kin'] + b['ks']; dS = s.sum; loss = sum(z['rub'] + z['num'] for z in q); wk = sum(z['work'] for z in q); dS['lost'] += sum(z['rub'] for z in q); dS['work'] += wk; dS['num'] += sum(z['num'] for z in q); bal = K + b['W'] - s.K0 - s.W0 + loss - wk; s.K0, s.W0 = K, b['W']; o = dict(t=s.t)
        for k in range(len(s.G)):
            i = slice(s.at[k], s.at[k + 1]); V = s.Va[i]; mv = lambda z: np.tensordot(V, z[i], 1) / V.sum(); c, v, F = mv(s.x), mv(s.v), mv(s.F); r = s.x[i] - c; A = np.einsum('n,nij->ij', V, np.einsum('n,ij->nij', (r**2).sum(1), I3) - np.einsum('ni,nj->nij', r, r)); w = np.linalg.solve(A, V @ np.cross(r, s.v[i])) if not s.m.mir else np.array([0, (V @ (r[:, 2] * s.v[i][:, 0] - r[:, 0] * s.v[i][:, 2])) / (V @ (r[:, 0]**2 + r[:, 2]**2)), 0])
            if s.m.mir: c[1] = s.m.room[1] / 2; v[1] = 0; F[[0, 1, 1, 2], [1, 0, 2, 1]] = 0
            o['b%d' % k] = dict(c=c.tolist(), v=v.tolist(), w=w.tolist(), F=F.ravel().round(6).tolist())
        E = .5 * (s.F.transpose(0, 2, 1) @ s.F - I3); mg = max(float(np.abs(b_.at(X)[0] - s.x[s.at[k]:s.at[k + 1]]).max()) for k, (b_, X) in enumerate(zip(s.m.bd, s.X)))
        o['push'] = [a['push'], b['push']]; o.update(K_water=b['kin'], K_body=b['ks'], E=b['W'], **dS, bal=bal, rub_last=b['rub'], carry=[a['carr'], b['carr']], strain=float(np.abs(E).max()), strain_rms=float(np.sqrt(s.Va @ (E**2).sum((1, 2)) / s.Va.sum())), det=float(np.abs(np.linalg.det(s.F) - 1).max()), mapgap=mg, dmin=min(z['dmin'] for z in q), vol=max(abs(z['vol']) for z in q), it=[z['it'] for z in q], ch=[z['ch'] for z in q], hist=[z['hist'] for z in q], N=b['N'], npt=b['npt'], cgit=b['cgit'], tim=[z['tim'] for z in q], sec=round(time.time() - t0, 1), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); return o
    def second(s, T, n):                           # the plain share's sums read again at n + 1 points a side: water's motion energy, rubbing
        m = s.m2; pts = m.cloud([r for r in m.rest(n + 1) if not r[1]], s.nr + 1); x = np.concatenate([p[0].reshape(-1, 3) for p in pts]); w = np.concatenate([p[1].ravel() for p in pts]); j = w > 0; x, w = x[j], w[j]; u, g = m.flow(x, True); return .5 * s.rho * float(w @ (u**2).sum(1)), T * .5 * float(w @ ((g + g.transpose(0, 2, 1))**2).sum((1, 2)))
    def third(s, T, lg=17):                        # the same sums on points that know nothing of bodies, cuts or shares: a scattered even net over the room (Sobol)
        from scipy.stats import qmc
        m = s.m2; q = qmc.Sobol(3, seed=7).random_base2(lg); lo = np.array([0, m.room[1] / 2 if m.mir else 0, 0]); x = lo + q * (m.room - lo); w = np.full(len(x), m.room.prod() / len(x)); _, ins = m.shares(x); vb = float(w[ins].sum() / s.Va.sum()) - 1; x, w = x[~ins], w[~ins]; u, g = m.flow(x, True); return .5 * s.rho * float(w @ (u**2).sum(1)), T * .5 * float(w @ ((g + g.transpose(0, 2, 1))**2).sum((1, 2))), vb
