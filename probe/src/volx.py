"""form.py's cut and points and volb.py's adaptive loop, copied; added: every strip's own end points, collected as the extent of the fluid in each cell."""
from form import *
def cut(B, P, t1, w1):
    S = [(p, s, t) for p in P for s, t in spans(p, B)]
    if not S: return 'none'
    q = [1.0, 1.0]
    for p, s, t in S:
        if p[0] == 1:
            for k in (0, 1):
                f = np.sin if k == 0 else np.cos; e = [f(s), f(t)]; q[k] = min(q[k], 0.0 if e[0] * e[1] <= 0 else min(abs(e[0]), abs(e[1])))
    if max(q) < 0.45: return None
    if min(q) >= 0.45:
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
        m = .5 * (u + v); n = t1.size; x = np.r_[u + (v - u) * t1, m, u, v]; Y = [(np.full(x.size, ya), []), (np.full(x.size, yb), [])]
        for p, a, b, tm in seg:
            if not (a < m < b): continue
            ex = []
            if p[0] == 0: y = p[3 - k] + (p[5 - k] - p[3 - k]) * (x - p[2 + k]) / (p[4 + k] - p[2 + k])
            else:
                z = np.sqrt(np.maximum(p[4] ** 2 - (x - p[2 + k]) ** 2, 0)); sg = np.sign(np.sin(tm) if k == 0 else np.cos(tm)); y = p[3 - k] + z * sg
                if u < p[2 + k] < v: ex = [min(max(p[3 - k] + sg * p[4], ya), yb)]
            Y.append((np.clip(y, ya, yb), ex))
        Y = sorted(Y, key=lambda y: y[0][n])
        for (y0, e0), (y1, e1) in zip(Y[:-1], Y[1:]):
            if y1[n] - y0[n] < 1e-13: continue
            H = np.maximum(y1 - y0, 0)[:n]; X = np.repeat(x[:n], n); Z = (y0[:n, None] + H[:, None] * t1).ravel(); w = ((v - u) * w1[:, None] * H[:, None] * w1).ravel(); mid = (m, .5 * (y0[n] + y1[n])); lo = min([*y0[n + 1:], *e0]); hi = max([*y1[n + 1:], *e1])
            out.append((np.stack([X, Z] if k == 0 else [Z, X], -1), w, mid if k == 0 else mid[::-1], (u, v, lo, hi) if k == 0 else (lo, hi, u, v)))
    return out
def points(g, bx, bid, ng):
    t1, w1 = np.polynomial.legendre.leggauss(ng); t1, w1 = .5 * (t1 + 1), .5 * w1; c = np.stack([bx[:, 0] + bx[:, 1], bx[:, 2] + bx[:, 3]], -1) / 2; D = .5 * np.hypot(bx[:, 1] - bx[:, 0], bx[:, 3] - bx[:, 2])
    s = g.sd(c); full = s >= D; near = np.flatnonzero(abs(s) < D * (1 + 1e-9)); near = near[~full[near]]; bad = np.zeros(len(bx), bool); bb = boxes(g); ext = np.tile([np.inf, -np.inf, np.inf, -np.inf], (len(bx), 1))
    e = 1e-12; Xs, Ws, Is, Ms, Es = [], [], [], [], []; plain = []
    for i in near:
        B = bx[i]; m = (bb[:, 0] <= B[1] + e) & (bb[:, 1] >= B[0] - e) & (bb[:, 2] <= B[3] + e) & (bb[:, 3] >= B[2] - e); o = cut(B, g.E[m], t1, w1) if m.any() else 'none'
        if o is None: bad[i] = True; continue
        if isinstance(o, str): plain.append(i); continue
        for X, w, mid, ee in o: Xs.append(X); Ws.append(w); Is.append(np.full(w.size, i)); Ms.append(mid); Es.append(ee)
    if Xs:
        ok = g.sd(np.array(Ms)) > 0; X, w, I = [np.concatenate([a for a, k in zip(L, ok) if k]) if ok.any() else None for L in (Xs, Ws, Is)]
        for k, ee, i in zip(ok, Es, Is):
            if k: join(ext, i[0], ee)
    else: ok = np.zeros(0, bool)
    if plain: plain = np.array(plain); full[plain[s[plain] > 0]] = True
    f = np.flatnonzero(full); b = bx[f]; ext[f] = b; n2 = ng * ng; T0, T1 = np.repeat(t1, ng), np.tile(t1, ng); w2 = np.outer(w1, w1).ravel()
    XF = np.stack([(b[:, :1] + (b[:, 1] - b[:, 0])[:, None] * T0).ravel(), (b[:, 2:3] + (b[:, 3] - b[:, 2])[:, None] * T1).ravel()], -1); WF = (((b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2]))[:, None] * w2).ravel(); IF = np.repeat(f, n2)
    if ok.any(): XF, WF, IF = np.concatenate([XF, X]), np.concatenate([WF, w]), np.concatenate([IF, I])
    return XF, WF, IF, bad, ext
def join(E, i, e): E[i] = min(E[i, 0], e[0]), max(E[i, 1], e[1]), min(E[i, 2], e[2]), max(E[i, 3], e[3])
def boxes(g):
    bb = np.empty((len(g.E), 4))
    for i, p in enumerate(g.E):
        if p[0] == 0: bb[i] = (min(p[2], p[4]), max(p[2], p[4]), min(p[3], p[5]), max(p[3], p[5]))
        else: th = np.r_[p[5], p[6], [q for q in np.arange(-8, 9) * np.pi / 2 if p[5] < q < p[6]]]; x, y = p[2] + p[4] * np.cos(th), p[3] + p[4] * np.sin(th); bb[i] = (x.min(), x.max(), y.min(), y.max())
    return bb
def volume_boxes(g, l, bx, cell, nc, tol=1e-5, ng=6, factor=False, maxlev=14, log=None):
    h = g.h; EX = np.tile([np.inf, -np.inf, np.inf, -np.inf], (nc, 1))
    def ev(bx, cl):
        X, W, i, bad, ex = points(g, bx, cl, ng); F = Fields(g, X, l, factor); q = np.c_[(F.dw ** 2).sum(1) + (F.w / h) ** 2, F.n ** 2, (F.dsh ** 2).sum(2)]
        S = np.stack([np.bincount(i, W * q[:, k], len(bx)) for k in range(q.shape[1])], -1); return X, W, i, bad, F, S, ex
    def add(ex, c):
        for k, f in enumerate((np.minimum, np.maximum) * 2): f.at(EX[:, k], c, ex[:, k])
    keep = []; X, W, i, bad, F, S, _ = ev(bx, cell); fl = np.bincount(i, W, len(bx)) > 0; fl |= bad; bx, cell, S, bad = bx[fl], cell[fl], S[fl], bad[fl]; tot = np.zeros((nc, S.shape[1])); done = np.zeros_like(tot)
    for lev in range(maxlev):
        xm, ym = .5 * (bx[:, 0] + bx[:, 1]), .5 * (bx[:, 2] + bx[:, 3]); ch = np.concatenate([np.stack(c, -1) for c in ((bx[:, 0], xm, bx[:, 2], ym), (xm, bx[:, 1], bx[:, 2], ym), (bx[:, 0], xm, ym, bx[:, 3]), (xm, bx[:, 1], ym, bx[:, 3]))]); n = len(bx); par = np.tile(np.arange(n), 4); cc = cell[par]
        X, W, i, cb, F, T, ex = ev(ch, cc); Tp = np.stack([np.bincount(par, T[:, k], n) for k in range(T.shape[1])], -1); act = np.stack([np.bincount(cell, Tp[:, k], nc) for k in range(T.shape[1])], -1); tot = done + act
        pb = bad | (np.bincount(par, cb, n) > 0); ok = ~pb & (abs(Tp - S) <= tol * tot[cell] + 1e-300).all(1); a = ok[par]; k = a[i]
        keep.append((X[k], W[k], cc[i[k]], F.take(k))); add(ex[a], cc[a])
        for q in range(T.shape[1]): done[:, q] += np.bincount(cell[ok], Tp[ok, q], nc)
        r = ~a & ((np.bincount(i, W, len(ch)) > 0) | cb); bx, cell, S, bad = ch[r], cc[r], T[r], cb[r]
        if not r.any(): break
    else:
        X, W, i, cb, F, T, ex = ev(bx, cell); keep.append((X, W, cell[i], F)); add(ex, cell)
    X, W, c = [np.concatenate([k[q] for k in keep]) for q in range(3)]; F = Fields.cat([k[3] for k in keep]); o = np.argsort(c, kind='stable'); return X[o], W[o], c[o], F.take(o), EX
