"""Independent reference, the plane: a triangle mesh fitted to the outlines (curved edges), quadratic velocity with a bubble, linear pressure in each triangle (volume kept in every triangle),
symmetric form with an iterated penalty. Resistance matrix for unit motions of every body, and the velocity at any point."""
import numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree
import triangle


def rule():
    a, b, c, d = .063089014491502, .249286745170910, .310352451033785, .053145049844816; P, W = [], []
    for z, w in ((a, .050844906370207), (b, .116786275726379)):
        for p in ((z, z, 1 - 2 * z), (z, 1 - 2 * z, z), (1 - 2 * z, z, z)): P.append(p); W.append(w)
    e = 1 - c - d
    for p in ((c, d, e), (d, c, e), (c, e, d), (e, c, d), (d, e, c), (e, d, c)): P.append(p); W.append(.082851075618374)
    return np.array(P), np.array(W)


def shape(l):
    """six quadratic functions and the bubble, and their slopes by the second and third place (first = 1 - both)"""
    a, b, c = np.moveaxis(l, -1, 0); N = np.stack([a * (2 * a - 1), b * (2 * b - 1), c * (2 * c - 1), 4 * a * b, 4 * b * c, 4 * c * a, 27 * a * b * c], -1); o = 0 * a
    D = np.stack([np.stack([4 * a - 1, o, o, 4 * b, o, 4 * c, 27 * b * c], -1), np.stack([o, 4 * b - 1, o, 4 * a, 4 * c, o, 27 * a * c], -1), np.stack([o, o, 4 * c - 1, o, 4 * b, 4 * a, 27 * a * b], -1)], -1)
    return N, D[..., 1:] - D[..., :1]


class Piece:
    def __init__(p, seg, cv):
        p.arc = seg[0] == 'a'
        if p.arc: p.c = cv.world(np.array(seg[1], float)); p.R = seg[2]; p.a0, p.a1 = seg[3] + cv.th, seg[4] + cv.th; p.L = abs(p.a1 - p.a0) * p.R
        else: p.p, p.q = cv.world(np.array(seg[1], float)), cv.world(np.array(seg[2], float)); p.L = np.hypot(*(p.q - p.p)); p.R = np.inf
    def at(p, t):
        t = np.asarray(t, float)[:, None]
        if p.arc: a = (p.a0 + t * (p.a1 - p.a0))[:, 0]; return p.c + p.R * np.stack([np.cos(a), np.sin(a)], 1)
        return p.p + t * (p.q - p.p)
    def tan(p, t):
        if p.arc: a = p.a0 + np.asarray(t) * (p.a1 - p.a0); return np.sign(p.a1 - p.a0) * np.stack([-np.sin(a), np.cos(a)], 1)
        return np.tile((p.q - p.p) / p.L, (len(t), 1))
    def near(p, x):
        """nearest point of the piece to each x"""
        if p.arc:
            m = .5 * (p.a0 + p.a1); w = .5 * abs(p.a1 - p.a0); d = x - p.c; a = (np.arctan2(d[:, 1], d[:, 0]) - m + np.pi) % (2 * np.pi) - np.pi; a = m + np.clip(a, -w, w); return p.c + p.R * np.stack([np.cos(a), np.sin(a)], 1), (a - p.a0) / (p.a1 - p.a0)
        e = p.q - p.p; t = np.clip((x - p.p) @ e / (e @ e), 0, 1); return p.p + t[:, None] * e, t


def corner(a, b): u, v = a.tan(np.array([1.]))[0], b.tan(np.array([0.]))[0]; return abs(u[0] * v[1] - u[1] * v[0]) > 1e-6 or u @ v < 0


def outline(curves, f, c0, cap=.25):
    """curves: list of lists of pieces -> points, segments, piece of each segment"""
    allp = [p for c in curves for p in c]; cor = np.array([c[(i + 1) % len(c)].at([0.])[0] for c in curves for i in range(len(c)) if corner(c[i], c[(i + 1) % len(c)])]).reshape(-1, 2)
    V, S, M, o, k = [], [], [], 0, 0
    for c in curves:
        P = []; own = []
        for i, p in enumerate(c):
            z = np.r_[0., 1.]; cl = np.r_[0, np.geomspace(1e-5, 1, 60)]; cl = np.r_[-cl[::-1], cl]
            for x in ([p.near(cor)[1]] if len(cor) else []): z = np.r_[z, (x[:, None] + cl).ravel()]
            for q in allp:
                if q is not p and q.arc:                    # where an arc comes nearest
                    g = np.linspace(0, 1, 400); d = np.hypot(*(p.at(g) - q.c).T); z = np.r_[z, g[np.argmin(abs(d - q.R))] + cl]
            t = np.unique(np.clip(np.r_[z, np.linspace(0, 1, 401), cl, 1 + cl], 0, 1)); t = t[np.r_[True, np.diff(t) > 1e-9]]; x = p.at(t); T = p.tan(t); n = np.stack([T[:, 1], -T[:, 0]], 1); gap = np.full(len(t), np.inf)
            for q in allp:
                if q is p: continue
                y, _ = q.near(x); d = y - x; r = np.hypot(*d.T); m = (abs((d * n).sum(1)) > .5 * r) & (r > 0); gap = np.where(m, np.minimum(gap, r), gap)        # either side: solid thickness too
            dc = np.min(np.hypot(*(x[:, None] - cor[None]).transpose(2, 0, 1)), 1) if len(cor) else np.inf
            s = np.minimum(np.minimum(np.maximum(.6 * gap, c0 / f), c0 / f + .35 * dc), min(cap, .25 * p.R)) * f; l = t * p.L
            for _ in range(1): s = np.minimum.accumulate(s - .4 * l) + .4 * l; s = (np.minimum.accumulate((s + .4 * l)[::-1]) - .4 * l[::-1])[::-1]
            I = np.r_[0, np.cumsum(np.diff(l) * .5 * (1 / s[1:] + 1 / s[:-1]))]; m = max(2, int(np.ceil(I[-1]))); u = np.interp(np.arange(m) / m * I[-1], I, t); P.append(p.at(u)); own += [k] * m; k += 1
        P = np.concatenate(P); m = len(P); V.append(P); S.append(o + np.stack([np.arange(m), (np.arange(m) + 1) % m], 1)); M += own; o += m
    return np.concatenate(V), np.concatenate(S), np.array(M), allp


def inside(P, x):
    n = np.zeros(len(x), bool); Q = np.roll(P, -1, 0)
    for i in range(0, len(x), 2000):
        X, Y = x[i:i + 2000, :1], x[i:i + 2000, 1:]; c = (P[:, 1] > Y) != (Q[:, 1] > Y); e = Q[:, 1] - P[:, 1]; n[i:i + 2000] = (c & (X < P[:, 0] + (Y - P[:, 1]) * (Q[:, 0] - P[:, 0]) / np.where(e == 0, 1, e))).sum(1) % 2 == 1
    return n


class Ref:
    def __init__(s, case, f=1., c0=1e-3, amax=.03):
        """case: box curve(s) and bodies with curves and centre"""
        cv, own = [[Piece(q, c) for q in c.segs] for c in case['box']['curves']], [-1] * len(case['box']['curves'])
        for b, B in enumerate(case['bodies']):
            for c in B['curves']: cv.append([Piece(q, c) for q in c.segs]); own.append(b)
        for c in cv:
            i = [p for p in c if p.L > 1e-12]; c[:] = i
        V, S, M, allp = outline(cv, f, c0); po = np.array([own[k] for k, c in enumerate(cv) for _ in c])
        r = triangle.triangulate(dict(vertices=V, segments=S, segment_markers=M[:, None] + 2), 'pq28a%.6f' % (amax * f * f)); X, T = r['vertices'], r['triangles'].astype(np.int64); sg, sm = np.sort(r['segments'].astype(np.int64), 1), r['segment_markers'].ravel() - 2
        c = X[T].mean(1); st = 0; keep = None
        for k, cc in enumerate(cv):
            m = np.isin(M, np.arange(st, st + len(cc))); P = V[S[m][:, 0]]; st += len(cc); q = inside(P, c); keep = q if own[k] < 0 else keep & ~q
        T = T[keep]; X_ = X; e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, i, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True); i = i.ravel(); n = len(T); nv = len(X)
        X = np.concatenate([X, .5 * (X[u[:, 0]] + X[u[:, 1]])]); T6 = np.concatenate([T, nv + np.stack([i[:n], i[n:2 * n], i[2 * n:]], 1)], 1); key = lambda z: z[:, 0] * nv + z[:, 1]
        bd = np.flatnonzero(cnt == 1); od = np.argsort(key(sg)); j = np.searchsorted(key(sg)[od], key(u[bd])); assert (key(sg)[od][j] == key(u[bd])).all(); pm = sm[od][j]; s.body = np.full(len(X), -9)
        for k, p in enumerate(allp):
            m = bd[pm == k]; nd = np.concatenate([u[m].ravel(), nv + m]); s.body[nd] = po[k]
            if p.arc: X[nd] = p.near(X[nd])[0]
        nn = len(X) + n; s.T = np.concatenate([T6, len(X) + np.arange(n)[:, None]], 1); s.X = X; s.x6 = X[T6]; s.nt = n; s.case = case; body = np.r_[s.body, np.full(n, -9)]; nb = len(case['bodies']); s.nb = nb
        l, w = rule(); N, D = shape(l); J = np.einsum('qar,tac->tqcr', D[:, :6], s.x6); d = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]; assert d.min() > 0, 'folded'
        I = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1), np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2) / d[..., None, None]; g = np.einsum('qar,tqrc->tqac', D, I); W = .5 * d * w; s.area = W.sum()
        K = np.einsum('tq,tqac,tqbd->tabcd', W, g, g, optimize=True); L = K[..., 0, 0] + K[..., 1, 1]; A = np.zeros((n, 14, 14))
        for a in (0, 1):
            for b in (0, 1): A[:, 7 * a:7 * a + 7, 7 * b:7 * b + 7] = K[..., b, a] + (L if a == b else 0)
        Bm = np.einsum('tq,qp,tqac->tpca', W, l, g, optimize=True).reshape(n, 3, 14); Mp = np.einsum('tq,qp,qr->tpr', W, l, l); MB = np.linalg.solve(Mp, Bm); r = 1e7; Ar = A + r * np.einsum('tpa,tpb->tab', Bm, MB)
        dof = np.concatenate([s.T, s.T + nn], 1); mat = lambda E: sp.csr_matrix((E.ravel(), (np.repeat(dof, 14, 1).ravel(), np.tile(dof, 14).ravel())), (2 * nn, 2 * nn)); A, Ar = mat(A), mat(Ar)
        U = np.zeros((2 * nn, 3 * nb))
        for b in range(nb): m = np.flatnonzero(body == b); q = X[m] - case['bodies'][b]['c']; U[m, 3 * b] = 1; U[m + nn, 3 * b + 1] = 1; U[m, 3 * b + 2] = -q[:, 1]; U[m + nn, 3 * b + 2] = q[:, 0]
        used = np.zeros(nn, bool); used[s.T] = True; fr = used & (body == -9); F = np.flatnonzero(np.r_[fr, fr]); s.n = len(F); from pypardiso import PyPardisoSolver
        Kf = Ar[F][:, F].tocsr(); sc = 1 / np.sqrt(Kf.diagonal()); Kf = (sp.diags(sc) @ Kf @ sp.diags(sc)).tocsr(); up = sp.triu(Kf, format='csr'); up.sort_indices(); ps = PyPardisoSolver(mtype=2); ps.factorize(up); sol = lambda b: sc[:, None] * ps.solve(up, sc[:, None] * b)
        V = U.copy(); p = np.zeros((n, 3, 3 * nb)); s.div = []
        for it in range(30):                                       # p = accumulated; each round solves for the whole
            g_ = np.zeros_like(V); np.add.at(g_, dof, np.einsum('tpa,tpj->taj', Bm, p)); res = -(Ar @ V + g_)[F]; V[F] += sol(res); V[F] += sol(-(Ar @ V + g_)[F]); dv = np.einsum('tpa,taj->tpj', MB, V[dof]); p += r * dv; s.div.append(float(abs(np.einsum('tpa,taj->tpj', Bm, V[dof])).max()))
            if it and (s.div[-1] < 1e-13 or it > 3 and s.div[-1] > .7 * s.div[-3]): break
        ps.free_memory(everything=True); s.V = V.reshape(2, nn, 3 * nb).transpose(1, 0, 2); s.R = V.T @ (A @ V); s.tree = cKDTree(s.x6[:, :3].mean(1)); s.size = np.sqrt(.5 * d.max(1))

    def val(s, x):
        """velocity (n, 2, motions) at points in the fluid; s.out: the furthest any point lay outside its triangle (in shares of it)"""
        x = np.asarray(x, float); best = np.full(len(x), -np.inf); who = np.zeros(len(x), int); lam = np.zeros((len(x), 3)); todo = np.arange(len(x))
        for k0, k1 in ((0, 6), (6, 24), (24, 100), (100, 600)):
            if not len(todo): break
            k1 = min(k1, s.nt); _, c = s.tree.query(x[todo], k=k1); c = c[:, k0:]
            for a in range(0, len(todo), 4000 if k1 < 200 else 400):
                I = todo[a:a + (4000 if k1 < 200 else 400)]; C = c[a:a + len(I)]; q = s.x6[C]; l = np.full((*C.shape, 2), 1 / 3); y = x[I][:, None]
                for it in range(5):
                    L = np.concatenate([1 - l.sum(-1, keepdims=True), l], -1); N, D = shape(L); e = y - np.einsum('ija,ijac->ijc', N[..., :6], q); J = np.einsum('ijar,ijac->ijcr', D[..., :6, :], q); d = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]; d = np.where(abs(d) < 1e-300, 1e-300, d)
                    l = np.clip(l + np.stack([J[..., 1, 1] * e[..., 0] - J[..., 0, 1] * e[..., 1], -J[..., 1, 0] * e[..., 0] + J[..., 0, 0] * e[..., 1]], -1) / d[..., None], -50, 50)
                L = np.concatenate([1 - l.sum(-1, keepdims=True), l], -1); m = L.min(-1); j = m.argmax(1); z = np.arange(len(I)); b = m[z, j] > best[I]; best[I[b]] = m[z, j][b]; who[I[b]] = C[z, j][b]; lam[I[b]] = L[z, j][b]
            todo = todo[best[todo] < -1e-9]
        s.out = float(-best.min()); N, _ = shape(lam); o = np.empty((len(x), 2, s.V.shape[2]))
        for a in range(0, len(x), 50000): o[a:a + 50000] = np.einsum('na,nacj->ncj', N[a:a + 50000], s.V[s.T[who[a:a + 50000]]])
        return o
