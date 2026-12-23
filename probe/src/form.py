"""BUILD-F: the merged form in 2-D (static laws). One lattice velocity under w_hat, lift by shares, rows n (1, x, y), volume change as a law.
Everything runs in the LATTICE frame (lines at h i, h j); world vectors are turned on entry and exit.
u = sum_b share_b E_b + w_hat s,  w = 1/Phi_1, G = (Phi_1^2 - Phi_2)/(2 Phi_1), n = 1 + 6 l^2 G^2, w_hat = n w/(l + w), share_b = Phi_1b / Phi_1.
"""
import numpy as np
import scipy.sparse as sp
import phi as ph
import bench_cases as bc
MU = 1.0

# ------------------------------------------------------------------ geometry
class Geo:
    """faces and all edges of the fluid, as segments and arcs in the lattice frame. Faces: every prescribed-velocity edge. Bodies 0..nb-1, then the box's walls."""
    def __init__(g, case, h, pose, ext=0):
        g.case, g.h = case, h; ox, oy, a = pose; g.a, g.o = a, np.array([ox, oy]) * h; g.k, g.m = np.cos(a), np.sin(a); g.bodies = case['bodies']; g.nb = len(g.bodies)
        F, E = [], []
        for b, B in enumerate(g.bodies):
            for part in (B.parts if isinstance(B, bc.Union) else [B]): p = g.pieces(part, b); F += p; E += p
        x0, x1, y0, y1 = case['box'].b; s = case['box'].sides; C = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]           # clockwise: the outside is on the left
        g.ends = {}; g.faceE = list(range(len(E)))
        for q, (n, i) in enumerate((('left', 0), ('top', 1), ('right', 2), ('bottom', 3))):
            e = [0, g.nb, *g.L(C[i]), *g.L(C[(i + 1) % 4]), 0, 0]; E.append(e)
            if s[n] == 'v':
                P, Q = np.array(C[i], float), np.array(C[(i + 1) % 4], float); D = (Q - P) / np.hypot(*(Q - P)); nm = ('left', 'top', 'right', 'bottom')          # clockwise neighbours
                if ext and s[nm[q - 1]] == 't': P = P - 1e7 * D
                if ext and s[nm[(q + 1) % 4]] == 't': Q = Q + 1e7 * D
                F.append([0, g.nb, *g.L(P), *g.L(Q), 0, 0]); g.faceE.append(len(E) - 1)
            else: g.ends[n] = (np.array(C[i], float), np.array(C[(i + 1) % 4], float))
        g.F, g.E = np.array(F, float), np.array(E, float); g.cen = np.array([g.L(B.c) for B in g.bodies])
        g.lo = np.min([g.L(c) for c in C], 0); g.hi = np.max([g.L(c) for c in C], 0)
    def rot(g, v): v = np.asarray(v, float); return np.stack([g.k * v[..., 0] + g.m * v[..., 1], -g.m * v[..., 0] + g.k * v[..., 1]], -1)
    def unrot(g, v): v = np.asarray(v, float); return np.stack([g.k * v[..., 0] - g.m * v[..., 1], g.m * v[..., 0] + g.k * v[..., 1]], -1)
    def L(g, x): return g.rot(x) - g.o
    def W(g, X): return g.unrot(np.asarray(X) + g.o)
    def pieces(g, B, b):
        if isinstance(B, bc.Disc): c = g.L(B.c); return [[1, b, c[0], c[1], B.r, np.pi * i / 4, np.pi * (i + 1) / 4, 1.] for i in range(8)]
        out = []
        for q in B.p:
            if q[0] == 'l':
                if np.hypot(q[1][0] - q[2][0], q[1][1] - q[2][1]) < 1e-12: continue
                out.append([0, b, *g.L(B.world(q[1])), *g.L(B.world(q[2])), 0, 0])
            else:
                _, c, r, a0, a1, o = q; t = B.th - g.a; c = g.L(B.world(c)); a0, a1 = min(a0, a1) + t, max(a0, a1) + t; m = max(1, int(np.ceil((a1 - a0) / 0.8)))
                out += [[1, b, c[0], c[1], r, a0 + (a1 - a0) * i / m, a0 + (a1 - a0) * (i + 1) / m, float(o)] for i in range(m)]
        return out
    def sd(g, X): return bc.fluid_sd(g.case, g.W(X))
    def phi(g, X): return ph.phi(g.F, g.nb + 1, np.ascontiguousarray(X))

class Fields:
    """w_hat, n, shares and gradients at points of the fluid"""
    def __init__(f, g, X, l, factor=True):
        A, B = g.phi(X); P, dP = A[:, :, 0].sum(1), A[:, :, 1:].sum(1); G = .5 * (P - B[:, 0] / P); dG = .5 * (dP - B[:, 1:] / P[:, None] + (B[:, 0] / P ** 2)[:, None] * dP)
        c = 6 * l * l if factor else 0.0; f.n = 1 + c * G * G; dn = 2 * c * G[:, None] * dG; a = 1 / (1 + l * P); f.w = f.n * a; f.dw = a[:, None] * dn - (f.n * a * a * l)[:, None] * dP
        f.sh = A[:, :, 0] / P[:, None]; f.dsh = (A[:, :, 1:] - f.sh[:, :, None] * dP[:, None, :]) / P[:, None, None]
    KEYS = ('n', 'w', 'dw', 'sh', 'dsh')
    @staticmethod
    def cat(L):
        o = Fields.__new__(Fields)
        for k in Fields.KEYS: setattr(o, k, np.concatenate([getattr(q, k) for q in L]))
        return o
    def take(f, i):
        o = Fields.__new__(Fields)
        for k in Fields.KEYS: setattr(o, k, getattr(f, k)[i])
        return o

# ------------------------------------------------------------------ volume quadrature: boxes, columns between edges, halved until two levels agree
def spans(p, B):
    """portions of piece p inside the box B: list of parameter intervals"""
    x0, x1, y0, y1 = B
    if p[0] == 0:
        a, d = p[2:4], p[4:6] - p[2:4]; lo, hi = 0.0, 1.0
        for k, (u, v) in enumerate(((x0, x1), (y0, y1))):
            if abs(d[k]) < 1e-15:
                if a[k] < u - 1e-13 or a[k] > v + 1e-13: return []
            else: s, t = sorted(((u - a[k]) / d[k], (v - a[k]) / d[k])); lo, hi = max(lo, s), min(hi, t)
        return [(lo, hi)] if hi - lo > 1e-14 else []
    cx, cy, r, a0, a1 = p[2:7]; c = [a0, a1]
    for u in (x0, x1):
        z = (u - cx) / r
        if abs(z) < 1: t = np.arccos(z); c += [t, -t]
    for u in (y0, y1):
        z = (u - cy) / r
        if abs(z) < 1: t = np.arcsin(z); c += [t, np.pi - t]
    c = np.array(c); c[2:] = a0 + (c[2:] - a0) % (2 * np.pi); c = np.sort(c[c <= a1 + 1e-15]); out = []
    for s, t in zip(c[:-1], c[1:]):
        if t - s < 1e-14: continue
        m = .5 * (s + t); x, y = cx + r * np.cos(m), cy + r * np.sin(m)
        if x0 <= x <= x1 and y0 <= y <= y1: out.append((s, t))
    return out
def cut(B, P, t1, w1):
    """strips of the box between edges -> list of (X[n n,2], W, mid point) or None if no direction is a graph"""
    S = [(p, s, t) for p in P for s, t in spans(p, B)]
    if not S: return 'none'
    q = [1.0, 1.0]
    for p, s, t in S:
        if p[0] == 1:
            for k in (0, 1):
                f = np.sin if k == 0 else np.cos; e = [f(s), f(t)]; q[k] = min(q[k], 0.0 if e[0] * e[1] <= 0 else min(abs(e[0]), abs(e[1])))
    if max(q) < 0.45: return None
    if min(q) >= 0.45:                                                     # both work: columns along the direction the edges face most
        L = np.zeros(2)
        for p, s, t in S:
            if p[0] == 0: d = (p[4:6] - p[2:4]) * (t - s)
            else: d = p[4] * np.array([np.cos(t) - np.cos(s), np.sin(t) - np.sin(s)])
            L += abs(d)
        k = 0 if L[0] >= L[1] else 1
    else: k = int(np.argmax(q))
    xa, xb, ya, yb = (B[0], B[1], B[2], B[3]) if k == 0 else (B[2], B[3], B[0], B[1])
    def pt(p, t): return (p[2 + k] + (p[4 + k] - p[2 + k]) * t) if p[0] == 0 else p[2 + k] + p[4] * (np.cos(t) if k == 0 else np.sin(t))
    seg = []; br = [xa, xb]
    for p, s, t in S: u, v = sorted((pt(p, s), pt(p, t))); br += [u, v]; seg.append((p, u, v, .5 * (s + t)))
    br = np.sort(np.clip(br, xa, xb)); br = br[np.r_[True, np.diff(br) > 1e-13]]; out = []
    for u, v in zip(br[:-1], br[1:]):
        if v - u < 2e-13: continue
        m = .5 * (u + v); x = np.r_[u + (v - u) * t1, m]; Y = [np.full(x.size, ya), np.full(x.size, yb)]
        for p, a, b, tm in seg:
            if not (a < m < b): continue
            if p[0] == 0: y = p[3 - k] + (p[5 - k] - p[3 - k]) * (x - p[2 + k]) / (p[4 + k] - p[2 + k])
            else: z = np.sqrt(np.maximum(p[4] ** 2 - (x - p[2 + k]) ** 2, 0)); y = p[3 - k] + z * np.sign(np.sin(tm) if k == 0 else np.cos(tm))
            Y.append(np.clip(y, ya, yb))
        Y = sorted(Y, key=lambda y: y[-1])
        for y0, y1 in zip(Y[:-1], Y[1:]):
            if y1[-1] - y0[-1] < 1e-13: continue
            H = np.maximum(y1 - y0, 0); X = np.repeat(x[:-1], t1.size); Z = (y0[:-1, None] + H[:-1, None] * t1).ravel(); w = ((v - u) * w1[:, None] * H[:-1, None] * w1).ravel(); mid = (m, .5 * (y0[-1] + y1[-1]))
            out.append((np.stack([X, Z] if k == 0 else [Z, X], -1), w, mid if k == 0 else mid[::-1]))
    return out
def points(g, bx, bid, ng):
    """boxes -> points X, weights W, box index I (into bx), bad (boxes with no graph direction)"""
    t1, w1 = np.polynomial.legendre.leggauss(ng); t1, w1 = .5 * (t1 + 1), .5 * w1; c = np.stack([bx[:, 0] + bx[:, 1], bx[:, 2] + bx[:, 3]], -1) / 2; D = .5 * np.hypot(bx[:, 1] - bx[:, 0], bx[:, 3] - bx[:, 2])
    s = g.sd(c); full = s >= D; near = np.flatnonzero(abs(s) < D * (1 + 1e-9)); near = near[~full[near]]; bad = np.zeros(len(bx), bool)
    bb = np.empty((len(g.E), 4))
    for i, p in enumerate(g.E):
        if p[0] == 0: bb[i] = (min(p[2], p[4]), max(p[2], p[4]), min(p[3], p[5]), max(p[3], p[5]))
        else: th = np.r_[p[5], p[6], [q for q in np.arange(-8, 9) * np.pi / 2 if p[5] < q < p[6]]]; x, y = p[2] + p[4] * np.cos(th), p[3] + p[4] * np.sin(th); bb[i] = (x.min(), x.max(), y.min(), y.max())
    e = 1e-12; Xs, Ws, Is, Ms, Mi, Mn = [], [], [], [], [], []; plain = []
    for i in near:
        B = bx[i]; m = (bb[:, 0] <= B[1] + e) & (bb[:, 1] >= B[0] - e) & (bb[:, 2] <= B[3] + e) & (bb[:, 3] >= B[2] - e); o = cut(B, g.E[m], t1, w1) if m.any() else 'none'
        if o is None: bad[i] = True; continue
        if isinstance(o, str): plain.append(i); continue
        for X, w, mid in o: Xs.append(X); Ws.append(w); Is.append(np.full(w.size, i)); Ms.append(mid)
    if Xs:
        ok = g.sd(np.array(Ms)) > 0; X, w, I = [np.concatenate([a for a, k in zip(L, ok) if k]) if ok.any() else None for L in (Xs, Ws, Is)]
    else: ok = np.zeros(0, bool)
    if plain: plain = np.array(plain); full[plain[s[plain] > 0]] = True
    f = np.flatnonzero(full); b = bx[f]; n2 = ng * ng; T0, T1 = np.repeat(t1, ng), np.tile(t1, ng); w2 = np.outer(w1, w1).ravel()
    XF = np.stack([(b[:, :1] + (b[:, 1] - b[:, 0])[:, None] * T0).ravel(), (b[:, 2:3] + (b[:, 3] - b[:, 2])[:, None] * T1).ravel()], -1); WF = (((b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2]))[:, None] * w2).ravel(); IF = np.repeat(f, n2)
    if ok.any(): XF, WF, IF = np.concatenate([XF, X]), np.concatenate([WF, w]), np.concatenate([IF, I])
    return XF, WF, IF, bad
def volume(g, l, tol=1e-5, ng=6, factor=True, maxlev=14, log=None):
    """quadrature of the fluid, cell by cell. A box is halved until its indicators change by less than tol of its cell's. -> X, W, cell (ix, iy), Fields"""
    h = g.h; i0, i1 = np.floor(g.lo / h).astype(int) - 1, np.ceil(g.hi / h).astype(int) + 1; nx, ny = i1 - i0; I, J = [a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')]
    bx = np.stack([(i0[0] + I) * h, (i0[0] + I + 1) * h, (i0[1] + J) * h, (i0[1] + J + 1) * h], -1); cell = I * ny + J; nc = nx * ny
    def ev(bx, cl):
        X, W, i, bad = points(g, bx, cl, ng); F = Fields(g, X, l, factor); q = np.c_[(F.dw ** 2).sum(1) + (F.w / h) ** 2, F.n ** 2, (F.dsh ** 2).sum(2)]
        S = np.stack([np.bincount(i, W * q[:, k], len(bx)) for k in range(q.shape[1])], -1); return X, W, i, bad, F, S
    keep = []; X, W, i, bad, F, S = ev(bx, cell); fl = np.bincount(i, W, len(bx)) > 0; fl |= bad; bx, cell, S, bad = bx[fl], cell[fl], S[fl], bad[fl]; tot = np.zeros((nc, S.shape[1])); done = np.zeros_like(tot)
    for lev in range(maxlev):
        xm, ym = .5 * (bx[:, 0] + bx[:, 1]), .5 * (bx[:, 2] + bx[:, 3]); ch = np.concatenate([np.stack(c, -1) for c in ((bx[:, 0], xm, bx[:, 2], ym), (xm, bx[:, 1], bx[:, 2], ym), (bx[:, 0], xm, ym, bx[:, 3]), (xm, bx[:, 1], ym, bx[:, 3]))]); n = len(bx); par = np.tile(np.arange(n), 4); cc = cell[par]
        X, W, i, cb, F, T = ev(ch, cc); Tp = np.stack([np.bincount(par, T[:, k], n) for k in range(T.shape[1])], -1); act = np.stack([np.bincount(cell, Tp[:, k], nc) for k in range(T.shape[1])], -1); tot = done + act
        pb = bad | (np.bincount(par, cb, n) > 0); ok = ~pb & (abs(Tp - S) <= tol * tot[cell] + 1e-300).all(1); a = ok[par]; k = a[i]
        keep.append((X[k], W[k], cc[i[k]], F.take(k)))
        for q in range(T.shape[1]): done[:, q] += np.bincount(cell[ok], Tp[ok, q], nc)
        r = ~a & ((np.bincount(i, W, len(ch)) > 0) | cb); bx, cell, S, bad = ch[r], cc[r], T[r], cb[r]
        if log: log(f"  level {lev}: {n} boxes, {len(X)} points, {r.sum()} left")
        if not r.any(): break
    else:
        X, W, i, cb, F, T = ev(bx, cell); keep.append((X, W, cell[i], F))
    X, W, c = [np.concatenate([k[q] for k in keep]) for q in range(3)]; F = Fields.cat([k[3] for k in keep]); o = np.argsort(c, kind='stable'); return X[o], W[o], c[o], F.take(o), i0, (nx, ny)

# ------------------------------------------------------------------ assembly
def lag(t): return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1), np.stack([-3 + 4 * t, 4 - 8 * t, 4 * t - 1], -1)
class Problem:
    """K, C and the lift columns. Lift columns: 3 a body (translation x, y in the lattice frame, spin about its centre), then 2 for the box's walls."""
    def __init__(p, case, h=1.0, pose=(0., 0., 0.), l=1.0, tol=1e-5, ng=6, rows='n', factor=True, log=None, ext=0):
        p.case, p.h, p.l, p.fac = case, h, l * h, factor; g = p.g = Geo(case, h, pose, ext); X, W, c, F, p.i0, p.nc = volume(g, p.l, tol, ng, factor, log=log); p.nq = len(W); p.area = W.sum()
        nx, ny = p.nc; p.nby = 2 * ny + 1; nn = (2 * nx + 1) * p.nby; nl = 3 * g.nb + 2; p.nl = nl; p.ns = 2 * nn; cs, st = np.unique(c, return_index=True); st = np.r_[st, len(c)]; s2 = np.sqrt(.5)
        q = case.get('source'); Q = np.zeros(p.nq) if q is None else q(g.W(X)); p.qtot = W @ Q
        KI, KV, CV, p.cells = [], [], [], cs; ids = []; KL = np.zeros((p.ns, nl)); LL = np.zeros((nl, nl)); nr = p.nr = {'n': 3, 'p': 3, 'n1': 4, '1g': 4, '1g6': 6, 'c2': 8, 'c1': 4, 'cp': 4, 'm': 7}[rows]; cont = rows[0] == 'c'; nv = (nx + 1) * (ny + 1); nR = p.nR = 3 * len(cs) + nv if rows == 'm' else nv * nr // 4 if cont else nr * len(cs); CL = np.zeros((nR, nl)); cq = np.zeros(nR); RI = []; GV = []
        for k, cc in enumerate(cs):
            s = slice(st[k], st[k + 1]); ix, iy = divmod(cc, ny); x = X[s] / h - (p.i0 + (ix, iy)); (Nx, dNx), (Ny, dNy) = lag(x[:, 0]), lag(x[:, 1]); N = (Nx[:, :, None] * Ny[:, None, :]).reshape(-1, 9)
            gx = (dNx[:, :, None] * Ny[:, None, :]).reshape(-1, 9) / h * F.w[s, None] + N * F.dw[s, :1]; gy = (Nx[:, :, None] * dNy[:, None, :]).reshape(-1, 9) / h * F.w[s, None] + N * F.dw[s, 1:]
            a, b, e, dv = p.lift(X[s], F.sh[s], F.dsh[s]); z = np.zeros_like(gx); q2 = np.sqrt(2 * MU * W[s])[:, None]
            D = np.concatenate([np.hstack([gx, z, a]) * q2, np.hstack([z, gy, b]) * q2, np.hstack([gy, gx, e]) * (q2 * s2)]); M = D.T @ D
            nd = ((2 * ix + np.arange(3))[:, None] * p.nby + 2 * iy + np.arange(3)).ravel(); nd = np.r_[nd, nd + nn]; ids.append(nd); KV.append(M[:18, :18]); KL[nd] += M[:18, 18:]; LL += M[18:, 18:]
            one, x_, y_, nn_ = np.ones(len(x)), x[:, 0] - .5, x[:, 1] - .5, F.n[s]; H = np.stack([(1 - x[:, 0]) * (1 - x[:, 1]), (1 - x[:, 0]) * x[:, 1], x[:, 0] * (1 - x[:, 1]), x[:, 0] * x[:, 1]]); R = W[s] * np.concatenate([H, H * nn_]) if rows == 'c2' else W[s] * H * nn_ if rows == 'c1' else W[s] * H if rows == 'cp' else W[s] * np.concatenate([np.stack([one, x_, y_]), H * nn_]) if rows == 'm' else W[s] * np.stack({'n': [nn_, nn_ * x_, nn_ * y_], 'p': [one, x_, y_], 'n1': [one, nn_, nn_ * x_, nn_ * y_], '1g': [one, x_, y_, nn_ - 1], '1g6': [one, x_, y_, nn_ - 1, (nn_ - 1) * x_, (nn_ - 1) * y_]}[rows])
            if cont or rows == 'm': v = np.array([ix * (ny + 1) + iy, ix * (ny + 1) + iy + 1, (ix + 1) * (ny + 1) + iy, (ix + 1) * (ny + 1) + iy + 1]); ri = np.r_[v, v + nv] if nr == 8 else np.r_[3 * k + np.arange(3), 3 * len(cs) + v] if rows == 'm' else v
            else: ri = np.arange(nr * k, nr * k + nr)
            RI.append(ri); GV.append((R / W[s]) @ R.T); CV.append(R @ np.hstack([gx, gy])); CL[ri] += R @ dv; cq[ri] += R @ Q[s]
        if rows == 'm': p.fluxform(cs, ids, CV, CL)
        ids = np.array(ids); p.K = sp.csr_matrix((np.array(KV).ravel(), (np.repeat(ids, 18, 1).ravel(), np.tile(ids, (1, 18)).ravel())), (p.ns, p.ns)); p.KL, p.LL, p.CL, p.cq = KL, LL, CL, cq
        p.C = sp.csr_matrix((np.array(CV).ravel(), (np.repeat(np.array(RI).ravel(), 18), np.repeat(ids, nr, 0).ravel())), (nR, p.ns)); RI = np.array(RI); p.G = sp.csr_matrix((np.array(GV).ravel(), (np.repeat(RI, nr, 1).ravel(), np.tile(RI, (1, nr)).ravel())), (nR, nR)); p.loads()
    def lift(p, X, sh, dsh):
        """dudx, dvdy, dudy + dvdx, div of every lift column"""
        g = p.g; n = len(X); a, b, e = np.zeros((n, p.nl)), np.zeros((n, p.nl)), np.zeros((n, p.nl))
        for k in range(g.nb + 1):
            j = 3 * k; a[:, j] = dsh[:, k, 0]; e[:, j] = dsh[:, k, 1]; b[:, j + 1] = dsh[:, k, 1]; e[:, j + 1] = dsh[:, k, 0]
            if k < g.nb: r = X - g.cen[k]; a[:, j + 2] = -r[:, 1] * dsh[:, k, 0]; b[:, j + 2] = r[:, 0] * dsh[:, k, 1]; e[:, j + 2] = -r[:, 1] * dsh[:, k, 1] + r[:, 0] * dsh[:, k, 0]        # share' of -y, x; the shears of the spin itself cancel
        return a, b, e, a + b
    def fluxform(p, cs, ids, CV, CL, tol=1e-9, ng=10):
        """constant rows as flux through the cell's edges and open ends (each edge integrated once, shared by its two cells) plus the faces' own flux"""
        g, h = p.g, p.h; ny = p.nc[1]; pos = {int(c): k for k, c in enumerate(cs)}; new = np.zeros((len(cs), 18)); nl = np.zeros((len(cs), p.nl)); t1, w1 = np.polynomial.legendre.leggauss(ng); A, B, N, own = [], [], [], []
        col = [{int(j): q for q, j in enumerate(i)} for i in ids]; face = [i in g.faceE for i in range(len(g.E))]
        for k, c in enumerate(cs):
            i, j = divmod(int(c), ny); x0, y0 = (p.i0 + (i, j)) * h; bx = (x0, x0 + h, y0, y0 + h)
            for (a, b, n, o) in (((x0 + h, y0), (x0 + h, y0 + h), (1., 0.), (i + 1) * ny + j), ((x0, y0 + h), (x0 + h, y0 + h), (0., 1.), int(c) + 1)):
                if o in pos and (j + 1 < ny or n[0]):                              # shared edge, split where edges of the fluid cross it
                    a, b = np.array(a), np.array(b); br = [0., 1.]; e = 0 if n[1] else 1
                    for q in g.E:
                        if q[0] == 0:
                            d = q[4:6] - q[2:4]
                            if abs(d[1 - e]) > 1e-14:
                                s = (a[1 - e] - q[3 - e]) / d[1 - e]
                                if -1e-12 <= s <= 1 + 1e-12: br.append((q[2 + e] + s * d[e] - a[e]) / h)
                        else:
                            z = (a[1 - e] - q[3 - e]) / q[4]
                            if abs(z) < 1: r = q[4] * np.sqrt(1 - z * z); br += [(q[2 + e] + r - a[e]) / h, (q[2 + e] - r - a[e]) / h]
                    br = np.unique(np.clip(br, 0, 1)); br = br[np.r_[True, np.diff(br) > 1e-13]]
                    for u, v in zip(br[:-1], br[1:]): A.append(a + (b - a) * u); B.append(a + (b - a) * v); N.append(n); own.append((k, pos[o]))
            for iq, q in enumerate(g.E):
                for u, v in spans(q, bx):
                    if q[0] == 0: P, Q = q[2:4] + (q[4:6] - q[2:4]) * u, q[2:4] + (q[4:6] - q[2:4]) * v; T = Q - P; L = np.hypot(*T); n = np.array([-T[1], T[0]]) / L; X = .5 * (P + Q) + .5 * t1[:, None] * T; w = .5 * L * w1; n = np.tile(n, (ng, 1))
                    else: th = .5 * (u + v) + .5 * (v - u) * t1; er = np.stack([np.cos(th), np.sin(th)], -1); X = q[2:4] + q[4] * er; n = -q[7] * er; w = .5 * (v - u) * q[4] * w1
                    m = X[ng // 2] - 1e-9 * n[ng // 2]
                    if not (bx[0] <= m[0] < bx[1] and bx[2] <= m[1] < bx[3]): continue
                    if face[iq]:
                        b = int(q[1]); r = 3 * b; nl[k, r] += w @ n[:, 0]; nl[k, r + 1] += w @ n[:, 1]
                        if b < g.nb: z = X - g.cen[b]; nl[k, r + 2] += w @ (-z[:, 1] * n[:, 0] + z[:, 0] * n[:, 1])
                    else: A.append(P); B.append(Q); N.append(n[0]); own.append((k, -1))
        A, B, N, own = np.array(A), np.array(B), np.array(N), np.array(own); ok = (g.sd(.5 * (A + B)) > 1e-13) | (own[:, 1] < 0); A, B, N, own = A[ok], B[ok], N[ok], own[ok]; p.outS, p.outL = np.zeros(p.ns), np.zeros(p.nl)
        def ev(A, B): X = (.5 * (A + B)[:, None] + .5 * t1[None, :, None] * (B - A)[:, None]).reshape(-1, 2); w = (.5 * np.hypot(*(B - A).T)[:, None] * w1).ravel(); f = Fields(g, X, p.l, p.fac); return X, w, (w * f.w).reshape(-1, ng).sum(1)
        X, w, I = ev(A, B); ref = I.copy()
        for lev in range(24):
            M = .5 * (A + B); n = len(A); A2, B2 = np.r_[A, M], np.r_[M, B]; X, w, J = ev(A2, B2); ok = (abs(J[:n] + J[n:] - I) <= tol * ref) | (lev == 23); o2 = np.r_[ok, ok]; q = np.flatnonzero(np.repeat(o2, ng)); N2, W2 = np.r_[N, N], np.r_[own, own]
            if len(q):
                S, T = p.basis(X[q]); m = len(q); par = np.repeat(np.arange(2 * n), ng)[q]; idx = sp.csr_matrix((np.r_[w[q] * N2[par, 0], w[q] * N2[par, 1]], (np.r_[par, par], np.arange(2 * m))), (2 * n, 2 * m)); SS, TT = (idx @ S).tocsr(), idx @ T
                for r in np.flatnonzero(o2):
                    a, b = W2[r]; js, vs = SS.indices[SS.indptr[r]:SS.indptr[r + 1]], SS.data[SS.indptr[r]:SS.indptr[r + 1]]
                    if b < 0: p.outS[js] += vs; p.outL += TT[r]
                    for k, sg in ((a, 1.), (b, -1.)):
                        if k < 0: continue
                        nl[k] += sg * TT[r]
                        for z, v in zip(js, vs):
                            if z in col[k]: new[k, col[k][z]] += sg * v
            r = ~o2
            if not r.any(): break
            A, B, N, own, I, ref = A2[r], B2[r], N2[r], W2[r], J[r], np.r_[ref, ref][r]
        p.ff = [float(max(abs(new[k] - CV[k][0]).max() for k in range(len(cs)))), float(abs(nl - CL[np.arange(len(cs)) * 3]).max()), float(abs(nl.sum(0) - p.outL).max())]
        for k in range(len(cs)): CV[k][0] = new[k]; CL[3 * k] = nl[k]
    def basis(p, X):
        """values at points: sparse (2 N, ns) lattice part and dense (2 N, nl) lift part"""
        g, h = p.g, p.h; F = Fields(g, X, p.l, p.fac); t = X / h - p.i0; i = np.clip(np.floor(t).astype(int), 0, np.array(p.nc) - 1); x = t - i; Nx, Ny = lag(x[:, 0])[0], lag(x[:, 1])[0]; N = (Nx[:, :, None] * Ny[:, None, :]).reshape(-1, 9) * F.w[:, None]; n = len(X)
        nd = ((2 * i[:, :1] + np.arange(3))[:, :, None] * p.nby + (2 * i[:, 1:] + np.arange(3))[:, None, :]).reshape(-1, 9); r = np.repeat(np.arange(n), 9); S = sp.csr_matrix((np.r_[N.ravel(), N.ravel()], (np.r_[r, r + n], np.r_[nd.ravel(), nd.ravel() + p.ns // 2])), (2 * n, p.ns)); T = np.zeros((2 * n, p.nl))
        for k in range(g.nb + 1):
            T[:n, 3 * k] = T[n:, 3 * k + 1] = F.sh[:, k]
            if k < g.nb: r = X - g.cen[k]; T[:n, 3 * k + 2] = -r[:, 1] * F.sh[:, k]; T[n:, 3 * k + 2] = r[:, 0] * F.sh[:, k]
        return S, T
    def line(p, P, Q, ng=12, tol=None):
        """Gauss points on the fluid part of a straight line in the WORLD frame, split at lattice lines and graded to its ends"""
        A, B = p.g.L(P), p.g.L(Q); d = B - A; L = np.hypot(*d); br = [0., 1.]
        for k in (0, 1):
            if abs(d[k]) > 1e-14: j = np.arange(np.floor(min(A[k], B[k]) / p.h), np.ceil(max(A[k], B[k]) / p.h) + 1) * p.h; s = (j - A[k]) / d[k]; br += list(s[(s > 0) & (s < 1)])
        e = 2. ** -np.arange(1, 24); br = np.unique(np.r_[br, e, 1 - e]); br = br[np.r_[True, np.diff(br) > 1e-13]]; t, w = np.polynomial.legendre.leggauss(ng)
        s = (.5 * (br[:-1] + br[1:])[:, None] + .5 * np.diff(br)[:, None] * t).ravel(); return A + s[:, None] * d, (.5 * np.diff(br)[:, None] * w).ravel() * L
    def loads(p):
        """traction ends and the flux through each"""
        p.fS, p.fL = np.zeros(p.ns), np.zeros(p.nl); p.flux = {}
        for n, (P, Q) in p.g.ends.items():
            X, w = p.line(P, Q); S, T = p.basis(X); d = (Q - P) / np.hypot(*(Q - P)); nv = p.g.rot(np.array([-d[1], d[0]])); v = np.r_[w * nv[0], w * nv[1]]; p.flux[n] = (S.T @ v, T.T @ v)
            pr = p.case.get({'left': 'P_left', 'right': 'P_right'}[n], 0.0); p.fS -= pr * p.flux[n][0]; p.fL -= pr * p.flux[n][1]
    def rhs(p, U):
        """U[nl, m]: lift coefficients. Minimise s K s / 2 + s f, C s = c"""
        U = np.atleast_2d(U.T).T; load = 1.0 if p.case.get('P_left') or p.case.get('source') else 0.0; p.load = load; return p.KL @ U - load * p.fS[:, None], load * p.cq[:, None] - p.CL @ U
    def reduce(p):
        """drop exactly-zero unknowns and rows; diagonal scaling"""
        d = p.K.diagonal(); p.kS = np.flatnonzero(d > 0); p.sc = 1 / np.sqrt(d[p.kS]); S = sp.diags(p.sc); K = (S @ p.K[p.kS][:, p.kS] @ S).tocsr(); C = (p.C[:, p.kS] @ S).tocsr(); r = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); p.kC = np.flatnonzero(r > 0); p.rs = 1 / r[p.kC]
        p.Ks, p.Cs = K, (sp.diags(p.rs) @ C[p.kC]).tocsr(); return p.Ks, p.Cs
    def back(p, x, y): s = np.zeros((p.ns, x.shape[1])); s[p.kS] = p.sc[:, None] * x; m = np.zeros((p.C.shape[0], x.shape[1])); m[p.kC] = p.rs[:, None] * y; return s, m
    def forces(p, s, m, U):
        """fluid's force on every lift column (bodies' x, y, spin; walls), lattice frame"""
        U = np.atleast_2d(U.T).T; return -(p.KL.T @ s + p.LL @ U - p.load * p.fL[:, None] + p.CL.T @ m)
