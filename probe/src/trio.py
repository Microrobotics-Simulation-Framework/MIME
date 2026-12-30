"""Two balls and a floor, every gap = eps (they lean together over the floor); every body has its own grid, turned; known smooth flow, still on the floor; same stiffness everywhere.
So nothing in the FLOW is sharp: what grows as the gaps close comes from the hand-over alone."""
from scenes import *
def quart(d, others, W):                         # s^4 = 1 - (1-(d/W)^4) prod (1-(d/(d+e))^4), W none: no fade end
    n = d.shape[1]; Z = one(n, W**-4. if W else 0.); d4 = comp(d, d[0]**4, 4 * d[0]**3, 12 * d[0]**2)     # s = d Z^(1/4), Z built one limit at a time (no small difference is taken)
    for e in others: t = d + e; z = comp(t, t[0]**-4., -4 * t[0]**-5., 20 * t[0]**-6.); Z = Z + z - mul(d4, mul(Z, z))
    return mul(d, comp(Z, Z[0]**.25, .25 * Z[0]**-.75, -.1875 * Z[0]**-1.75))
def smin(ds, p): a = sum(comp(e, e[0]**-p, -p * e[0]**(-p - 1.), p * (p + 1.) * e[0]**(-p - 2.)) for e in ds); return comp(a, a[0]**(-1. / p), -a[0]**(-1. / p - 1) / p, (1. / p) * (1. / p + 1) * a[0]**(-1. / p - 2))
def least(ds): i = np.argmin([e[0] for e in ds], 0); return np.take_along_axis(np.array(ds), i[None, None], 0)[0]
def way(kind, d, others, W):
    if kind[:5] == 'quart': return quart(d, others, W)
    if kind == 'min': D = least(others); t = d + D; i = t[0] > W; t[:, i] = one(i.sum(), W); return mul(d, inv(t))
    return mul(d, inv(smin([d + smin(others, 2.), one(d.shape[1], W)], 2.)))    # 'soft2': one over the square, summed, for all limits
def boxd(x, c, Q, H):                            # true distance outside a box, inside the greatest (negative) face distance
    u = [lin(Q[:, k], c @ Q[:, k], x) for k in range(3)]; p = np.stack([np.abs(v[0]) for v in u]) - H[:, None]; pos = np.maximum(p, 0); d = np.sqrt((pos**2).sum(0)); i = d <= 0; r = np.where(i, 1, d); o = np.zeros_like(u[0]); o[0] = np.where(i, p.max(0), d); g = [pos[k] * np.sign(u[k][0]) / r for k in range(3)]
    for k in range(3):
        o[1:4] += g[k] * u[k][1:4]
        for l in range(3):
            q = ((k == l) * (pos[k] > 0) - g[k] * g[l]) / r * ~i
            for a in range(3):
                for b in range(a, 3): o[HI[a, b]] += q * u[k][1 + a] * u[l][1 + b]
    return o
def build(o):
    """shape: balls (two), or one box over the floor: level, edge (turned .5 about y: a whole edge down), corner (turned .6 about (1,2,3))"""
    p, h, hb, n, g, W = (o[k] for k in ('p', 'h', 'hb', 'n', 'eps', 'W')); R = .8; q = (2 * R + g) / 2; box = np.array([4., 3.5, 2.8]); H0 = .5; ad = int(o['add']); sh = o.get('shape', 'balls'); H = np.array([1., .8, .6])
    if sh == 'balls': C = [np.array([1.93 - q, 1.71, R + g]), np.array([1.93 + q, 1.71, R + g])]; Qs = [turn([1, 2, 3], .6), turn([2, -1, 1], .9)]; bd = [lambda x, c=c: radius(x, c) - one(len(x), R) for c in C]; ext = [np.full(3, R + W)] * 2
    else: Q = {'level': turn([0, 0, 1], .5), 'edge': turn([0, 1, 0], .5), 'corner': turn([1, 2, 3], .6)}[sh]; c = np.array([1.93, 1.71, g + np.abs(Q[2]) @ H]); C = [c]; Qs = [Q]; bd = [lambda x: boxd(x, c, Q, H)]; ext = [H + W]
    nb = len(bd)
    def dist(x): return [f(x) for f in bd] + [lin([0, 0, 1], 0, x)]
    kind = o['fade']; Q3 = kind[-1] == 'q'
    def ws(x):
        D = dist(x); out = []; qs = []; ins = [d[0] <= 1e-13 for d in D[:nb]]; far = [d[0] >= W for d in D[:nb]]; wet = ~np.any(ins, 0)
        for k in range(nb):
            w = one(len(x), 0.); qq = one(len(x), 0.); i = wet & ~far[k]
            if i.any(): d = D[k][:, i]; s = way(kind, d, [D[j][:, i] for j in range(nb + 1) if j != k], W); w[:, i] = hcut(s); t = s[0]; v = t < 1; qq[:, i] = mul(d, comp(s, v * t * (1 - t)**2, v * (1 - t) * (1 - 3 * t), v * (6 * t - 4)))
            w[0, ins[k]] = 1; out.append(w); qs.append(qq)
        return out, qs
    def phi(x, z):                               # add=1: room's factor 1; add=2: room keeps 1 - sum w and the bodies share one more copy of its lattice, factor sum w; add=3: room's factor 1 and every body holds a copy of the lattice of its own, factor w
        w, q = ws(x); t = sum(w); return [one(len(x)) - (0 if ad in (1, 3) else 1) * t] + w + (q if Q3 else []) + ([t] if ad == 2 else w if ad == 3 else [])
    # cells halved while they are longer than .7 of the narrowest water beside them (sum of the two least distances), or of their way to a ball's face, down to eps/2
    todo = np.stack(np.meshgrid(*[np.arange(0, b - 1e-9, H0) for b in box], indexing='ij'), -1).reshape(-1, 3); size = H0; P = []; gx, gw = gauss(n); g3 = np.stack(np.meshgrid(gx, gx, gx, indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', gw, gw, gw).ravel(); s_ = np.linspace(0, 1, 4); c3 = np.stack(np.meshgrid(s_, s_, s_, indexing='ij'), -1).reshape(-1, 3)
    while len(todo):
        pt = (todo[:, None] + size * c3).reshape(-1, 3); D = np.array([d[0] for d in dist(pt)]).reshape(nb + 1, len(todo), -1); wet = (D[:nb] > -.3 * size).all(0); a = np.sort(np.abs(D), 0); ell = np.where(wet, np.minimum(a[0] + a[1], W), 9.).min(1); cut = size > o.get('fine', .7) * ell
        if size < g * o.get('stop', .5): cut[:] = False
        for lo in todo[~cut]: x = lo + size * g3; P.append((x, w3 * size**3, np.ones(len(x)), 'all'))
        todo = todo[cut]; size /= 2; todo = (todo[:, None] + size * np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing='ij'), -1).reshape(-1, 3)).reshape(-1, 3)
    def dead(m, sh): z = np.zeros(sh, bool); z[:, :, :1 if m == 2 else 2] = True; return z
    kr = lattice(np.zeros(3), box, h, p); kr[2] = np.r_[[0.] * p, h * np.arange(0, np.ceil(box[2] / h) + 1), [h * np.ceil(box[2] / h)] * p]; fr = [(np.eye(3), np.zeros(3))] + list(zip(Qs, C)); kb = [[knots(-a, a, hb, p) for a in e] for e in ext]
    fams = [dict(frame=0, kind=0, knots=kr, p=p, dead=dead)] + [dict(frame=1 + k, kind=0, knots=kb[k], p=p) for k in range(nb)] * (2 if Q3 else 1) + [dict(frame=0, kind=0, knots=kr, p=p, dead=dead)] * (1 if ad == 2 else nb if ad == 3 else 0)
    F = {'smooth16': trig(16., True), 'smooth': trig(8., True), 'smooth5': trig(5., True, seed=3)}; S = Space(fr, fams)
    def after(x, fl, nm):                        # speed jump where the nearest limiter changes: only 'min' has such places
        r = np.random.default_rng(5); X = r.uniform([.2, .5, .02], [3.7, 2.9, 1.8], (400000, 3)); D = np.array([d[0] for d in dist(X)]); X = X[(D > .002).all(0) & (np.sort(D, 0)[1] < 1)]; Y = X + r.normal(size=X.shape) * .05; lab = lambda x: (lambda D: np.stack([np.argmin(D[[1, 2]], 0), np.argmin(D[[0, 2]], 0), (D[0] + np.minimum(D[1], D[2])) > W, (D[1] + np.minimum(D[0], D[2])) > W], 1))(np.array([d[0] for d in dist(x)]))
        ok = (lab(X) != lab(Y)).any(1) & (np.array([d[0] for d in dist(Y)]) > .001).all(0); X, Y = X[ok][:3000], Y[ok][:3000]
        for _ in range(26): M = (X + Y) / 2; a = (lab(M) == lab(X)).all(1); X[a] = M[a]; Y[~a] = M[~a]
        J = []; one_ = np.ones(1)
        for a, b in zip(X, Y):
            v = []
            for y in (a, b): B, I = S.B(y[None], [np.array(f) for f in phi(y[None], 'all')], one_, one_); v.append(B[6:] @ x[I])
            J.append(np.sqrt(((v[0] - v[1])**2).sum(0)))
        U = np.array([np.sqrt((f(X)[0]**2).sum(1)).mean() for f in fl]); return dict(jump_mean=dict(zip(nm, (100 * np.mean(J, 0) / U).round(4).tolist())), jump_worst=dict(zip(nm, (100 * np.max(J, 0) / U).round(3).tolist())), places=len(X))
    S.after = after if nb == 2 and not o.get('nojump') else None
    if S.after is None: del S.after
    own = list(range(1, len(fams) - (ad == 2))); return S, P, phi, F, {k: None for k in F}, [[0], own] if ad != 2 else [[0], own, [len(fams) - 1]]
