"""One way to lay the points. Every body lays points in its own spline grid, the room in its lattice; smooth shares hand each place over.
Share of body k's points: win(rest place) * prod over every other surface G(d/(d+e)); G falls from 1 to 0, G(s)+G(1-s) = 1. Of any two surfaces one wins,
so the bodies' shares never add to more than 1 (also for many bodies): the room's points take the rest, always >= 0. A share is 0 on every foreign face: nothing is cut there.
A body's points go closer to a wall (share 1 to 0 for s = .5 to .95), the room's take the last bit; between bodies .2 to .8.
A piece starts as one cell of its own grid and is halved in a direction while an argument that the form declares changes by more than dl along it:
the hand-over argument s of every coat, the shares of the points, 1-exp(-d/L) of every thin layer, the knot number of every foreign body grid alive there
(two knots a piece), and min(1, (1-s)/.25) of every foreign coat, the stretch over which it fades out. A foreign grid needs 1.5 points a knot more than n - 2.
The count a direction is n, less 1 or 2 where the greatest change is under .3 or .06."""
import numpy as np, scene3 as sc, soft3 as s3
from soft3 import gauss, boxes, columns, rows
def step(t, deg=5): t = np.clip(t, 0, 1); return t**3 * (10 - 15 * t + 6 * t * t) if deg == 5 else t**4 * (35 - 84 * t + 70 * t * t - 20 * t**3)
CAP = 14                                           # R7RNA: at most 14 halvings a piece (was 40): on a bent map the rule can halve without end
WAY = dict(cut=.5, lo=.2, dl=.6, deg=5, wl=.5, wh=.95)            # the solve's points
OTHER = dict(cut=.42, lo=.1, dl=.5, deg=7, wl=.4, wh=.97)         # the reading's points: other shares, other cuts
def dist(b, x):                                    # true distance, 0 inside
    y = (x - b.c) @ b.Q
    if not b.bent: return np.sqrt((np.maximum(np.abs(y) - b.h, 0)**2).sum(-1))
    Z = b.R - y[..., 2]; r = np.hypot(y[..., 0], Z); th = np.arctan2(y[..., 0], Z); l = b.h[0] / b.R; t = np.clip(th, -l, l); a = y[..., 0] * np.cos(t) - Z * np.sin(t); q = y[..., 0] * np.sin(t) + Z * np.cos(t)
    return np.sqrt(np.where(np.abs(th) > l, a, 0)**2 + np.maximum(np.abs(y[..., 1]) - b.h[1], 0)**2 + np.maximum(np.abs(b.R - q) - b.h[2], 0)**2)


class Model(s3.Model):
    way = WAY; byrule = True; kc = .3; least = 3; rich = (0., 1.5); fade = .25
    def __init__(s, *a, **k): s3.Model.__init__(s, *a, **k); s.way = WAY; s.laid = {}
    def fields(s, x, W):
        """distances to all surfaces (bodies, six walls), points' shares of the bodies without their windows, windows"""
        D = [dist(b, x) for b in s.bd]; D += [f for k in range(3) for f in (x[..., k], s.room[k] - x[..., k])]; nb = len(s.bd); H, V = [], []
        for k in range(nb):
            g = 1.
            for l, e in enumerate(D):
                if l != k: v = np.where(e <= 0, 1., D[k] / np.where(e <= 0, 1., D[k] + e)); p, q = (W['lo'], 1 - W['lo']) if l < nb else (W['wl'], W['wh']); g = g * (1 - step((v - p) / (q - p), W['deg']))
            H.append(g); q = np.abs(s.bd[k].inv(x)) - s.bd[k].h; V.append(np.prod(1 - step((q / s.w - 1) / .35, W['deg']), -1))
        return D, H, V
    def args(s, x, own, D, H, V):
        nb = len(s.bd); A = list(H) if own else [h * v for h, v in zip(H, V)]
        if own: A = [H[own - 1]]
        for k in range(nb):
            d = np.minimum(D[k] / s.w, 1); z = 1 - d**4
            for l, e in enumerate(D):
                if l != k: z = z * (1 - np.where(e <= 0, 1., D[k] / np.where(e <= 0, 1., D[k] + e))**4)
            r = np.where(D[k] > 0, np.maximum(1 - z, 0)**.25, 0.); A.append(r)
            if own != k + 1:
                if s.fade: A.append(np.minimum(1, (1 - r) / s.fade))   # the stretch over which a foreign function fades out
                X = s.knot(k, x, D[k]); live = (r < 1).reshape(len(x), -1).any(1)[:, None, None, None]
                A += [np.where(live, X[..., i], 0) for i in range(3)] + [1 - np.exp(-D[k] / L) for L in s.lay]
        return A
    def knot(s, k, x, d):
        X = s.bd[k].inv(x)
        if s.kc == 0: return X / (1.67 * s.bd[k].cell)
        o = np.empty_like(X)                       # knot number of the rest place; lines closer than kc of the way to the body count as one
        for a in range(3): v = s.bd[k].kT[a] if s.kc < 0 else s.bd[k].kS[a]; v = np.unique(np.round(v, 9)); o[..., a] = np.interp(X[..., a], v, np.arange(len(v)))
        return o * s.kc
    def cut(s, lo, hi, own, W):
        """halve pieces until every argument changes by at most dl; returns pieces and the greatest change along each direction"""
        t = np.linspace(0, 1, 5); g = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1); LO, HI, CH = [], [], []; b = s.bd[own - 1] if own else None
        for it in range(CAP):
            if not len(lo): break
            nl, nh = [], []
            for q in np.array_split(np.arange(len(lo)), max(1, len(lo) // 1500)):
                l, h = lo[q], hi[q]; X = l[:, None, None, None] + (h - l)[:, None, None, None] * g; x = sc.place(b.b, X) if own else X; D, H, V = s.fields(x, W); A = s.args(x, own, D, H, V); ch = np.zeros((len(q), 3))
                for v in A:
                    for a in range(3): r = v.max(a + 1) - v.min(a + 1); ch[:, a] = np.maximum(ch[:, a], r.reshape(len(q), -1).max(1))
                S = H[own - 1] if own else 1 - sum(u * v for u, v in zip(H, V)); dead = S.reshape(len(q), -1).max(1) < 1e-9; a = ch.argmax(1); i = np.arange(len(q)); sp = (ch[i, a] > W['dl'] * (1 + 1e-9)) & ~dead & (it < CAP - 1); ok = ~sp; LO.append(l[ok]); HI.append(h[ok]); CH.append(ch[ok]); l, h, a = l[sp], h[sp], a[sp]; i = np.arange(len(l)); m = l[i, a] + W['cut'] * (h - l)[i, a]; h1 = h.copy(); h1[i, a] = m; l2 = l.copy(); l2[i, a] = m; nl += [l, l2]; nh += [h1, h]
            lo, hi = np.concatenate(nl), np.concatenate(nh)
        return np.concatenate(LO), np.concatenate(HI), np.concatenate(CH)
    def layout(s):
        key = tuple(s.way.values())
        if key in s.laid: return s.laid[key]
        out = []; W = s.way
        for b in s.bd: b.cell = np.array([np.diff(np.unique(np.round(k, 9))) .max() for k in b.kT]); b.cell = np.minimum(b.cell, .5 * s.h)
        for own in range(len(s.bd) + 1):
            if own: b = s.bd[own - 1]; e = [s.lines(d, b) for d in range(3)]
            else: e = [np.arange(round(L / s.h) + 1) * s.h for L in s.room]
            E = np.stack(np.meshgrid(*[np.arange(len(v) - 1) for v in e], indexing='ij'), -1).reshape(-1, 3); lo = np.stack([e[d][E[:, d]] for d in range(3)], 1); hi = np.stack([e[d][E[:, d] + 1] for d in range(3)], 1); half = (lo + hi)[:, 1] / 2 > (0 if own else s.room[1] / 2)
            if s.mir: lo, hi = lo[half], hi[half]
            lo, hi, ch = s.cut(lo, hi, own, W); ch = np.maximum(ch, (hi - lo) / s.w); out.append((lo, hi, ch))
            s.foreign(own, lo, hi, W)
        s.laid[key] = out; return out
    def enough(s, c, n, own):
        f, q = s.far[tuple(s.way.values()), own]; g, p = s.rich
        if p: c = np.maximum(c, np.where(q > 1e-9, n - 2 + np.ceil(p * q - 1e-9), 0).astype(int))
        if g:                                      # five strain readings a point, g for each function (more as n rises)
            need = g * f * (n / 5)**3 / 5; c = c.copy()
            for _ in range(12):
                i = np.flatnonzero(c.prod(1) < need)
                if not len(i): break
                a = ((q[i] + .5) / c[i]).argmax(1); c[i, a] += 1
        return c
    def foreign(s, own, lo, hi, W):
        """functions of the grids that a piece is not aligned with: number alive on it, and knots crossed along each direction"""
        t = np.linspace(0, 1, 5); g = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1); b = s.bd[own - 1] if own else None; f = np.zeros(len(lo)); q = np.zeros((len(lo), 3))
        for i in np.array_split(np.arange(len(lo)), max(1, len(lo) // 1500)):
            X = lo[i][:, None, None, None] + (hi - lo)[i][:, None, None, None] * g; x = sc.place(b.b, X) if own else X
            for k, o in enumerate(s.bd):
                if k + 1 == own: continue
                Y = o.inv(x); D = dist(o, x) < s.w
                for l, e in enumerate(s.bd):
                    if l != k: D &= dist(e, x) > 0
                live = D.reshape(len(i), -1).any(1); fs = np.ones(len(i))
                for v, m in ((o.kS, 1), (o.kT, 1 + len(s.lay))):
                    p = np.ones(len(i))
                    for a in range(3):
                        u = np.unique(np.round(v[a], 9)); z = np.interp(Y[..., a], u, np.arange(len(u))).reshape(len(i), 5, 5, 5); p *= np.floor(z.reshape(len(i), -1).max(1) - 1e-9) - np.floor(z.reshape(len(i), -1).min(1)) + 4
                        if m == 1 and v is o.kS:
                            for c in range(3): r = z.max(c + 1) - z.min(c + 1); q[i, c] = np.maximum(q[i, c], live * r.reshape(len(i), -1).max(1))
                    f[i] += live * 2.3 * m * p
        s.far = getattr(s, 'far', {}); s.far[tuple(W.values()), own] = f, q
    def pieces(s, n, nr):
        if not s.byrule: yield from s3.Model.pieces(s, n, nr); return
        W = s.way
        for own, (lo, hi, ch) in enumerate(s.layout()):
            c = np.maximum(n - (ch < .3).astype(int) - (ch < .06), s.least); c = s.enough(c, n, own); k = c @ np.array([10000, 100, 1]); b = s.bd[own - 1] if own else None
            for v in np.unique(k):
                q = np.flatnonzero(k == v); g = [gauss(m) for m in c[q[0]]]; g3 = np.stack(np.meshgrid(*[a[0] for a in g], indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', *[a[1] for a in g]).ravel()
                for r in np.array_split(q, max(1, len(q) * len(w3) // 20000)):
                    l, h = lo[r][:, None], hi[r][:, None]; X = l + (h - l) * g3; w = np.prod(hi[r] - lo[r], 1)[:, None] * w3; lab = np.zeros(len(r), int)
                    if own: x, *_, det, J, M = b.fwd(X.reshape(-1, 3)); x = x.reshape(X.shape); w = w * det.reshape(w.shape); lab = own * (np.abs((lo[r] + hi[r]) / 2) < b.h).all(1)
                    else: x = X
                    D, H, V = s.fields(x, W); S = H[own - 1] * V[own - 1] if own else 1 - sum(u * v for u, v in zip(H, V)); S = np.where(S < 1e-13, 0, S); s.now = own; yield x, w * S, lab
    def sweep(s, n, nr, do):                       # as the old one, but points without weight are left out (they may lie outside the room)
        nr3 = 9 if s.al else 6
        for x, w, lab in s.pieces(n, nr):
            w = 2 * w if s.mir else w; ok = w > 1e-15; keep = ok.any(1); x, w, lab, ok = x[keep], w[keep], lab[keep], ok[keep]
            if not len(x): continue
            c = np.r_[0, np.cumsum(ok.sum(1))]; X, P, Q, dP, phi = s.factors(x[ok])
            for e in range(len(w)): i = slice(c[e], c[e + 1]); do(X[:, i], P[:, i], Q[:, i], dP[:, i], phi[:, i], x[e][ok[e]], w[e][ok[e]], lab[e], nr3)
    def count(s, n, nr): c = [0, 0.]; s.sweep(n, nr, lambda X, P, Q, dP, phi, x, w, lab, r: c.__setitem__(slice(0, 2), [c[0] + len(w), c[1] + w.sum()])); return c
    def reading(s, n, nr, way=OTHER, new=True):
        """the solved flow read once more on other points: every sum (losses, motion energy, loads, volumes) and all mixtures of loads"""
        w0, n0 = s.way, s.byrule; s.way, s.byrule = way, new; nl = s.c.shape[1]; K = np.zeros((nl, nl)); D = np.zeros((len(s.mu), nl, nl)); B_ = np.zeros((nl, nl)); vol = np.zeros(len(s.mu)); mo = np.zeros(3); np_ = [0]
        def do(X, P, Q, dP, phi, x, w, lab, r):
            b = np.zeros((len(s.F), 3, 3, 2), np.int64); m = boxes(X, phi, s.kn, s.nk, s.fb, b); I = np.empty(m, np.int64); columns(b, s.off, s.shp, I); B = np.empty((9 * len(w), m)); rows(X, phi, s.kn, s.nk, s.fb, b, P, Q, dP, np.sqrt(w * s.mu[lab]), np.sqrt(w), 9, B); vol[lab] += w.sum(); mo[:] += w @ (x**2); np_[0] += len(w)
            G = [(B @ c[I]).reshape(len(w), 9, nl) for c in s.cs]
            for g in G: D[lab] += np.einsum('qri,qrj->ij', g[:, :6], g[:, :6]); K[:] += np.einsum('qri,qrj->ij', g[:, 6:], g[:, 6:]) / 2
            if lab:                                # with a mirror: the load's part that fits each half of the flows
                f = s.loads(x, lab, np.sqrt(w)); y = x * [1, -1, 1] + [0, s.room[1], 0]; g = s.loads(y, lab, np.sqrt(w)) * np.array([1, -1, 1])[None, :, None] if s.mir else 0 * f
                for a, u in enumerate(G): B_[:] += np.einsum('idq,qdj->ij', (f + (1 - 2 * a) * g) / len(G), u[:, 6:])
        s.sweep(n, nr, do); s.way, s.byrule = w0, n0; E = 2 * s.al * K + D.sum(0); J = s.C - B_ - B_.T + E; d = np.sqrt(np.diag(s.C)); C1, J1 = s.C / d / d[:, None], J / d / d[:, None]; v, U = np.linalg.eigh(C1); U = U[:, v > 1e-9 * v.max()] / np.sqrt(v[v > 1e-9 * v.max()]); m = np.linalg.eigvalsh(U.T @ J1 @ U)
        real = np.array([1.] * 1); return dict(one=100 * np.diag(J1), mix=100 * m[[0, -1]], load=100 * (np.diag(B_) / np.diag(s.C) - 1), vol=vol, mo=mo, K=K, D=D, points=np_[0])
