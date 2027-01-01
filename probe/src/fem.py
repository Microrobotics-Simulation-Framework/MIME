"""fem.py: the reference. Fitted triangles, cubic speeds, quadratic pressure, round sides truly round. Shares only the outlines (shape.py) with mix.py.
python fem.py key=value,... : name ang by gap f (size factor) a (-1: 0 and 2000) x"""
import sys, json, time
import numpy as np, scipy.sparse as sp, triangle
from pypardiso import PyPardisoSolver
from shape import Shape, Arc
W, Hh = 8., 6.; BASE = dict(name='half', ang=0., by='wall', gap=.1, f=1., a=-1., x=3.9, hc=.001, film=.7, hmax=.3, skin=.12, lay=.02, dele=1e-18)
def shapes(o): g = o['gap'] * .8; return [Shape(o['name'], o['ang'], [o['x'], g])] if o['by'] == 'wall' else [Shape(o['name'], o['ang'], [o['x'], 2.8 + g]), Shape(o['by'], 0, [o['x'], 2.8 - dict(disc=1.6, box=1.2)[o['by']]])]
def mesh(o, S, lay):
    def size(X):
        db = [s.dist(X) for s in S]; dw = [X[:, 0], W - X[:, 0], X[:, 1], Hh - X[:, 1]]; D = np.sort(np.stack(db + [abs(d) for d in dw]), 0); m = np.min(db, 0); h = np.minimum(o['hmax'], o['skin'] + .3 * m); w = np.min(np.abs(dw), 0); h = np.minimum(h, o['film'] * np.min([d + np.minimum(w, db[1 - i] if len(db) > 1 else 9.) for i, d in enumerate(db)], 0)); r = np.min([s.corner(X) for s in S] , 0); h = np.minimum(h, o['hc'] + .3 * r)
        if lay: h = np.minimum(h, o['lay'] + .3 * D[0])
        return h * o['f']
    P = [s.walk(size) for s in S]; C = np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], float); Q = []
    for p, q in zip(C, np.roll(C, -1, 0)): u = np.linspace(0, 1, 20001); g = 1 / size(p + np.outer(u, q - p)); L = np.hypot(*(q - p)); G = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(u) * L)]; k = int(np.ceil(G[-1])); Q.append(p + np.outer(np.interp(np.arange(k) * G[-1] / k, G, u), q - p))
    P.append(np.concatenate(Q)); seg, n = [], 0
    for p in P: k = len(p); seg.append(n + np.stack([np.arange(k), (np.arange(k) + 1) % k], 1)); n += k
    H = np.array([s.star for s in S]); d = triangle.triangulate(dict(vertices=np.concatenate(P), segments=np.concatenate(seg), holes=H), 'pq28')
    for _ in range(20):
        V, E = d['vertices'], d['triangles']; p, q = V[E[:, 1]] - V[E[:, 0]], V[E[:, 2]] - V[E[:, 0]]; ar = abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / 2; mx = .6 * size(V[E].mean(1))**2
        if (ar <= 1.3 * mx).all(): break
        d = triangle.triangulate(dict(vertices=V, triangles=E, segments=d['segments'], holes=H, triangle_max_area=np.maximum(mx, ar / 9)[:, None]), 'rpq28YYa')
    f = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] < 0; E[f] = E[f][:, ::-1]; return V, E.astype(np.int64)
nod = lambda p: np.array([(i, j) for j in range(p + 1) for i in range(p + 1 - j)]) / p
def mon(p, X): x, y = X.T; e = [(i, j) for j in range(p + 1) for i in range(p + 1 - j)]; z = lambda v, k: v**k if k > 0 else np.ones_like(v); return np.stack([z(x, i) * z(y, j) for i, j in e], 1), np.stack([np.stack([i * z(x, i - 1) * z(y, j) if i else 0 * x, j * z(x, i) * z(y, j - 1) if j else 0 * x], 1) for i, j in e], 2)
def number(V, E, p):
    """shared numbers of the degree-p places: by corner, by side, by triangle"""
    N = nod(p); L = np.round(np.concatenate([1 - N.sum(1, keepdims=True), N], 1) * p).astype(int); ed = np.sort(np.concatenate([E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]]), 1); u, inv, cnt = np.unique(ed, axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(3, -1); G = np.zeros((len(E), len(N)), int); nv, ne = len(V), len(u); inn = 0
    for a, l in enumerate(L):
        z = np.flatnonzero(l)
        if len(z) == 1: G[:, a] = E[:, z[0]]
        elif len(z) == 2: i = [(0, 1), (1, 2), (0, 2)].index(tuple(z)); p0 = [(0, 1), (1, 2), (2, 0)][i]; k = l[p0[1]]; G[:, a] = nv + inv[i] * (p - 1) + np.where(E[:, p0[0]] < E[:, p0[1]], k, p - k) - 1
        else: G[:, a] = nv + ne * (p - 1) + inn * len(E) + np.arange(len(E)); inn += 1
    return G, G.max() + 1, L, inv, cnt
def solve(o):
    S = shapes(o); out = []; lay = o['a'] != 0; V, E = mesh(o, S, lay); G, n, L, inv, cnt = number(V, E, 3); G2, n2, *_ = number(V, E, 2); N3 = nod(3); X = V[E[:, 0]][:, None] + np.einsum('qr,erd->eqd', N3, np.stack([V[E[:, 1]] - V[E[:, 0]], V[E[:, 2]] - V[E[:, 0]]], 1)); tag = np.zeros(n, int); vt = np.zeros(len(V), int); tol = 1e-9
    for i, s in enumerate(S): vt[s.dist(V) < tol] = i + 1
    vt[(V[:, 0] < tol) | (V[:, 1] < tol) | (V[:, 0] > W - tol) | (V[:, 1] > Hh - tol)] = 9; cen = np.flatnonzero((L > 0).all(1))[0]
    for i in range(3):
        a, b = E[:, i], E[:, (i + 1) % 3]; e = np.flatnonzero(cnt[inv[i]] == 1); assert (vt[a[e]] == vt[b[e]]).all() and (vt[a[e]] > 0).all(); q = np.flatnonzero(L[:, (i + 2) % 3] == 0); tag[G[np.ix_(e, q)]] = vt[a[e]][:, None]
        for s in S:
            for A in s.arcs:
                m = e[(abs(np.hypot(*(V[a[e]] - A.c).T) - A.R) < tol) & (abs(np.hypot(*(V[b[e]] - A.c).T) - A.R) < tol) & (A.deep(V[a[e]]) > -tol) & (A.deep(V[b[e]]) > -tol)]; m = m[[k for k in range(len(m)) if A.full or max(A.deep(V[a[m[k:k + 1]]])[0], A.deep(V[b[m[k:k + 1]]])[0]) > tol]]; r = X[np.ix_(m, q)] - A.c; new = A.c + r * (A.R / np.hypot(r[..., 0], r[..., 1]))[..., None]; X[m, cen] += .25 * (new - A.c - r).sum(1); X[np.ix_(m, q)] = new
    g, w = np.polynomial.legendre.leggauss(6); g = (g + 1) / 2; w = w / 2; Q = np.array([(a, b * (1 - a)) for a in g for b in g]); wq = np.array([u * v * (1 - a) for a, u in zip(g, w) for v in w]); C3, C2 = np.linalg.inv(mon(3, N3)[0]), np.linalg.inv(mon(2, nod(2))[0]); f3, d3 = mon(3, Q); F3 = f3 @ C3; D3 = np.einsum('qrm,mk->qrk', d3, C3); F2 = mon(2, Q)[0] @ C2
    J = np.einsum('qrk,ekd->eqrd', D3, X); det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]; assert (det > 0).all(); Ji = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1), np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2) / det[..., None, None]; wd = det * wq; D = np.einsum('eqdr,qrk->eqdk', Ji, D3); x, y = D[:, :, 0], D[:, :, 1]; f = lambda a, b: np.einsum('eq,eqi,eqj->eij', wd, a, b, optimize=True); mat = lambda v, r, c, sh: sp.csr_matrix((v.ravel(), (np.repeat(r, c.shape[1], 1).ravel(), np.tile(c, (1, r.shape[1])).ravel())), sh)
    xx, yy, xy = f(x, x), f(y, y), f(x, y); Z = (n, n); Kuv = mat(np.swapaxes(xy, 1, 2), G, G, Z); K = sp.bmat([[mat(2 * xx + yy, G, G, Z), Kuv], [Kuv.T, mat(xx + 2 * yy, G, G, Z)]]).tocsr(); m = mat(np.einsum('eq,qi,qj->eij', wd, F3, F3, optimize=True), G, G, Z); M = sp.block_diag([m, m]).tocsr(); B = sp.hstack([mat(-np.einsum('eq,qi,eqj->eij', wd, F2, z, optimize=True), G2, G, (n2, n)) for z in (x, y)]).tocsr(); XX = np.zeros((n, 2)); XX[G] = X; U = np.zeros((2 * n, 3 * len(S)))
    for i, s in enumerate(S): q = np.flatnonzero(tag == i + 1); r = XX[q] - s.mid; U[q, 3 * i] = 1; U[q + n, 3 * i + 1] = 1; U[q, 3 * i + 2] = -r[:, 1]; U[q + n, 3 * i + 2] = r[:, 0]
    fr = np.flatnonzero(np.tile(tag, 2) == 0); miss = wd.sum() - (W * Hh - sum(s.area() for s in S))
    for a in ((0., 2000.) if o['a'] < 0 else (o['a'],)):
        Ka = K + a * M; q = np.arange(1, n2); Bf = B[q][:, fr]; A = sp.bmat([[Ka[fr][:, fr], Bf.T], [Bf, None]]).tocsr() ; A0 = A.tocsr(); A = A + sp.diags(np.r_[np.zeros(len(fr)), np.full(n2 - 1, -o['dele'])]); rhs = -np.concatenate([Ka[fr] @ U, B[q] @ U]); ps = PyPardisoSolver(mtype=11); A = A.tocsr(); z = ps.solve(A, rhs)
        for it in range(15):
            dz = ps.solve(A, rhs - A0 @ z); z += dz; last = abs(dz).max() / abs(z).max()
            if last < 1e-9: break
        u = U.copy(); u[fr] = z[:len(fr)]; p = np.zeros((n2, U.shape[1])); p[1:] = z[len(fr):]; R = u.T @ (Ka @ u) + 2 * u.T @ (B.T @ p); ps.free_memory(everything=True); out.append((a, np.diag(R), dict(tri=len(E), miss=float('%.1e' % miss), sym=float('%.1e' % abs(R - R.T).max()), res=float('%.0e' % abs(A0 @ z - rhs).max()), it=it, last=float('%.0e' % last), pmax=float('%.1e' % abs(p).max()))))
    return out
for v in sys.argv[1:]:
    o = dict(BASE)
    for z in v.split(','): k, z = z.split('='); o[k] = type(BASE[k])(z)
    t = time.time()
    for a, R, i in solve(o): print(json.dumps({'who': 'fem', **{k: o[k] for k in ('name', 'ang', 'by', 'gap', 'f')}, 'a': a, 'R': [float('%.8g' % r) for r in R], **i, 't': round(time.time() - t)}), flush=True)
