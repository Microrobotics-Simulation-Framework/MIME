"""choice of cells for an octree from closed distances: single surfaces and pairs of surfaces.
A shape: dict(d=function X -> signed distance (n) and gradient (n, 3), k=largest principal curvature (signed: + convex body, - cavity), bend=lower bound of the
distance's second derivative (0 for convex bodies, -1/(R - reach) for a ball cavity), ask=length asked by the single surface, flat=side length of its flat faces or 0)"""
import numpy as np
FACE = .5          # two faces make a film when they open by less than 60 degrees; wider corners and rims ask by the edge's own size
O8 = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
N26 = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
def ball(c, r, sg=1):
    c = np.array(c, float)
    def d(X):
        v = X - c; q = np.sqrt((v * v).sum(1)); return sg * (q - r), sg * v / np.maximum(q, 1e-300)[:, None]
    return dict(d=d, k=sg / r, bend=0. if sg > 0 else -2. / r, ask=r, flat=0.)
def plane(z=0.):
    return dict(d=lambda X: (X[:, 2] - z, np.tile([0., 0., 1.], (len(X), 1))), k=0., bend=0., ask=np.inf, flat=np.inf)
def capsule(p, q, r):
    p, q = np.array(p, float), np.array(q, float); L = np.linalg.norm(q - p); t = (q - p) / L
    def d(X):
        z = np.clip((X - p) @ t, 0, L); v = X - p - z[:, None] * t; s = np.sqrt((v * v).sum(1)); return s - r, v / np.maximum(s, 1e-300)[:, None]
    return dict(d=d, k=1 / r, bend=0., ask=r, flat=0.)
def box(c, hs, R=np.eye(3), edge=.25):
    c, hs, R = np.array(c, float), np.array(hs, float), np.array(R, float)
    def d(X):
        y = (X - c) @ R; e = np.abs(y) - hs; v = np.maximum(e, 0); s = np.sqrt((v * v).sum(1)); j = e.argmax(1); g = v * np.sign(y) / np.maximum(s, 1e-300)[:, None]
        G = np.zeros_like(y); G[np.arange(len(y)), j] = np.sign(y[np.arange(len(y)), j]); return np.where(s > 0, s, e.max(1)), np.where((s > 0)[:, None], g, G) @ R.T
    def edges(X):
        y = np.abs((X - c) @ R) - hs; out = np.full(len(X), np.inf)
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3; out = np.minimum(out, np.sqrt(y[:, i] ** 2 + y[:, j] ** 2 + np.maximum(y[:, k], 0) ** 2))
        return out
    def faces(X, r):
        y = (X - c) @ R; o = []
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3; m = (np.abs(y[:, i]) < hs[i] + r) & (np.abs(y[:, j]) < hs[j] + r)
            for sg in (-1, 1): o.append((sg * y[:, k] - hs[k], np.tile(sg * R[:, k], (len(X), 1)), m))
        return o
    return dict(d=d, faces=faces, k=0., bend=0., ask=1.6 * hs.min(), flat=2 * np.sort(hs)[1], edges=edges, size=edge * hs.min())
class Pick3:
    def __init__(s, shapes, org, h, n0, rho, gamma, kappa, beta=1., mode='P', depth=9, Kmax=24, rim=np.inf):
        s.rim = rim              # cell asked where an edge of a face meets a film
        s.sh, s.org, s.h, s.n0, s.rho, s.gam, s.kap, s.beta, s.mode, s.depth, s.Kmax = shapes, np.array(org, float), h, n0, rho, gamma, kappa, beta, mode, depth, Kmax; s.work = 0
    def want(s, I, H):
        X = s.org + H * (I + .5); r = np.sqrt(3) / 2 * H; out = np.zeros(len(I), bool); D = [q['d'](X)[0] for q in s.sh]; s.work += len(I)
        wet = np.all([d > -r for d in D], 0)
        for q, d in zip(s.sh, D):
            lb = np.maximum(abs(d) - r, 0.); out |= H > q['ask'] / s.rho + s.beta * lb
            if 'edges' in q: out |= H > q['size'] / s.rho + s.beta * np.maximum(q['edges'](X) - r, 0.)
        out &= wet
        for i, p in enumerate(s.sh):
            for j in range(i):
                q = s.sh[j]; K = p['k'] + q['k'] if s.mode != 'S' else abs(p['k']) + abs(q['k']); th = min(s.gam * H, (s.kap * H) ** 2 * K / 2)
                if s.mode == 'S' and K == 0 and H > min(p['flat'], q['flat']) / s.kap: th = s.gam * H
                for e in (p, q):
                    if 'edges' in e and s.rim < np.inf: ed = np.maximum(e['edges'](X) - r, 0.); out |= wet & (H > s.rim + s.beta * ed) & (D[i] + D[j] - 2 * r < H)
                if s.mode == 'G' and ('faces' in p or 'faces' in q): out |= wet & s.flats(p, q, X, H, max(K, 0)); continue
                if th <= 0: continue
                t = np.flatnonzero(wet & ~out & (D[i] + D[j] - 4 * r < th))
                if len(t): out[t] = s.below(p, q, I[t], H, th)
        return out
    def flats(s, p, q, X, H, K):
        """a flat face against a face or a curved surface: the gap is linear (or nearly) in a cell, so its least value there is closed.  Split if H is over 1/kappa of the
        length in which the gap doubles (gap / slope), or, faces parallel, over 1/kappa of the shorter face"""
        out = np.zeros(len(X), bool); r = np.sqrt(3) / 2 * H
        F = [w['faces'](X, r) if 'faces' in w else [(*w['d'](X), np.ones(len(X), bool))] for w in (p, q)]; L = min(p['flat'] or np.inf, q['flat'] or np.inf); par = 'faces' in p and 'faces' in q
        for d, g, m in F[0]:
            for e, k, n in F[1]:
                t = np.flatnonzero(m & n & ~out & (d > -r) & (e > -r))
                if not len(t): continue
                v = g[t] + k[t]; f = d[t] + e[t]; low = f - np.abs(v).sum(1) * H / 2 + (min(p['bend'], 0) + min(q['bend'], 0)) * .375 * H * H; sl = np.sqrt((v * v).sum(1)); facing = (g[t] * k[t]).sum(1) < -FACE
                th = np.minimum(s.gam * H, s.kap * H * sl + (s.kap * H) ** 2 * K / 2)
                if par and H > L / s.kap: th = np.full(len(t), s.gam * H)
                out[t] = facing & (low < th); s.work += len(t)
        return out
    def below(s, p, q, I, H, th):
        x = s.org + H * (I + .5); own = np.arange(len(I)); yes = np.zeros(len(I), bool); z = H; bend = min(p['bend'], 0) + min(q['bend'], 0)
        for it in range(s.depth):
            a, ga = p['d'](x); b, gb = q['d'](x); s.work += len(x); f = a + b; g = ga + gb
            step = np.clip(-g / np.maximum(np.abs(g).max(1), 1e-300)[:, None], -1, 1) * z / 2; y = x + step      # the corner the slope points to
            f2 = np.minimum(f, p['d'](y)[0] + q['d'](y)[0]); yes[own[f2 < th]] = True
            low = f - np.abs(g).sum(1) * z / 2 + bend * .5 * .75 * z * z; r = np.sqrt(3) / 2 * z
            k = (low < th) & ~yes[own] & (a > -r) & (b > -r)
            if not k.any(): return yes
            x, own = x[k], own[k]; z = z / 2; x = np.concatenate([x + (o - .5) * z for o in O8]); own = np.tile(own, 8)
            if len(x) > 3000000: break
        yes[own] = True; return yes
    def sets(s):
        g = np.arange(s.n0); L = [np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)]; S = []
        for k in range(s.Kmax):
            m = s.want(L[-1], s.h / 2 ** k)
            if not m.any(): break
            S.append({tuple(q) for q in L[-1][m].tolist()}); L.append((2 * L[-1][m][:, None] + O8).reshape(-1, 3))
        s.capped = len(S) == s.Kmax
        for k in range(len(S) - 1, 0, -1):
            c = np.array(sorted(S[k])); q = np.unique((c[:, None] + N26).reshape(-1, 3), axis=0); q = q[((q >= 0) & (q < s.n0 * 2 ** k)).all(1)] >> 1; S[k - 1] |= {tuple(z) for z in np.unique(q, axis=0).tolist()}
        s.S = [np.array(sorted(q)) for q in S]; return s.S
    def leaves(s):
        out = []; g = np.arange(s.n0); c = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        for k in range(len(s.S) + 1):
            if k < len(s.S):
                q = {tuple(z) for z in s.S[k].tolist()}; keep = np.array([tuple(z) not in q for z in c.tolist()]); nxt = (2 * s.S[k][:, None] + O8).reshape(-1, 3)
            else: keep = np.ones(len(c), bool); nxt = c[:0]
            z = c[keep]; H = s.h / 2 ** k; X = s.org + H * (z + .5); r = np.sqrt(3) / 2 * H; wet = np.all([q['d'](X)[0] > -r for q in s.sh], 0) if len(z) else np.zeros(0, bool); out.append(z[wet]); c = nxt
        return out
    def mark(s): return sum(int(s.want(c, s.h / 2 ** k).sum()) for k, c in enumerate(s.leaves()) if len(c))
