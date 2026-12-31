"""fit.py: the judge. Fitted triangles, cubic speeds and quadratic pressure (Taylor-Hood), curved sides on the discs. Another method and another mesh than rule.py.
Same scene, same six unit motions: resistance matrix by energy, slow flow and one step from rest (a = density/step)."""
import numpy as np, scipy.sparse as sp, sys, time
import triangle
from pypardiso import PyPardisoSolver
from polys import outline
import os
CORN = float(os.environ.get('CORN', .0008))
ROOM = tuple(map(float, os.environ.get('ROOM', '-2,2,-1.75,3.75').split(',')))
def bodies(name, gap, dx):
    if name[0] == 'd' and 'r' in name: r, t = map(float, name[1:].split('r')); return ('disc', np.array([(1 + gap + r) * np.sin(t) + dx * np.cos(t), (1 + gap + r) * np.cos(t) - dx * np.sin(t)]), r)
    if name[0] == 'd': r = float(name[1:]); return ('disc', np.array([dx, 1 + gap + r]), r)
    if name[0] == 'p': P, c = outline(name, gap, dx); return ('poly', c, P)
    s, t = name[1:].split('@'); h = np.array([float(z) for z in s.split('x')]); t = float(t); c, n = np.cos(t), np.sin(t)
    q = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * h @ np.array([[c, n], [-n, c]]); k = q[2] if 0 < t < 1.57 else np.array([0, q[:, 1].min()])
    return ('box', np.array([dx, 1 + gap]) - k, h, t)
def dist(b, X):
    d = X - b[1]
    if b[0] == 'disc': return np.abs(np.hypot(*d.T) - b[2])
    if b[0] == 'poly':
        d = np.full(len(X), np.inf)
        for p, q in zip(b[2], np.roll(b[2], -1, 0)): e = q - p; t = np.clip((X - p) @ e / (e @ e), 0, 1); d = np.minimum(d, np.hypot(*(X - p - t[:, None] * e).T))
        return d
    c, s = np.cos(b[3]), np.sin(b[3]); u = np.abs(np.stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c], 1)) - b[2]
    return np.where((u > 0).any(1), np.hypot(*np.maximum(u, 0).T), -u.max(1))
def corners(b):
    if b[0] == 'poly': return b[2]
    c, s = np.cos(b[3]), np.sin(b[3]); q = b[2] * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]); return b[1] + q @ np.array([[c, s], [-s, c]])
def walk(f, hs):
    """march along a curve f(t), t in [0, 1], with steps hs(point)."""
    t = [0.]; L = np.hypot(*np.diff(f(np.linspace(0, 1, 2001)), axis=0).T).sum()
    while t[-1] < 1: h = hs(f(np.array([t[-1]])))[0] / L; h = hs(f(np.array([min(1, t[-1] + h)])))[0] / L * .5 + h * .5; t.append(t[-1] + h)
    t = np.array(t[:-1]) / t[-1] * 1.0; t = t * 1.0
    return f(t * (1.0))
def mesh(A, B, m, layer):
    """m: size factor. Size: a fraction of the local gap, small at corners, small in the layers of one step."""
    def size(X, wall=True):
        dA, dB = dist(A, X), dist(B, X); h = .5 * (dA + dB) + .0
        h = np.minimum(h, .16)
        if 1:
            C = np.concatenate([corners(A), corners(B)]); r = np.min(np.hypot(X[:, None, 0] - C[:, 0], X[:, None, 1] - C[:, 1]), 1); h = np.minimum(h, CORN + .3 * r)
        if layer: dw = np.min(np.stack([X[:, 0] - ROOM[0], ROOM[1] - X[:, 0], X[:, 1] - ROOM[2], ROOM[3] - X[:, 1]]), 0); h = np.minimum(h, .025 + .3 * np.minimum(np.minimum(dA, dB), dw))
        return h * m
    circ = lambda b: (lambda t: b[1] + b[2] * np.stack([np.cos(2 * np.pi * t + .3), np.sin(2 * np.pi * t + .3)], 1))
    P, S, H = [], [], []; n = 0
    def loop(Q):
        nonlocal n
        k = len(Q); P.append(Q); S.append(n + np.stack([np.arange(k), (np.arange(k) + 1) % k], 1)); n += k
    for Z in (A, B): C = corners(Z); loop(np.concatenate([walk(lambda t, p=C[i], q=C[(i + 1) % len(C)]: p + t[:, None] * (q - p), size) for i in range(len(C))]))
    H.append(A[1]); H.append(B[1]); C = np.array([[ROOM[0], ROOM[2]], [ROOM[1], ROOM[2]], [ROOM[1], ROOM[3]], [ROOM[0], ROOM[3]]])
    loop(np.concatenate([walk(lambda t, p=C[i], q=C[(i + 1) % 4]: p + t[:, None] * (q - p), size) for i in range(4)]))
    d = triangle.triangulate(dict(vertices=np.concatenate(P), segments=np.concatenate(S), holes=np.array(H)), 'pq28YY')
    for _ in range(12):
        V, E = d['vertices'], d['triangles']; c = V[E].mean(1); p, q = V[E[:, 1]] - V[E[:, 0]], V[E[:, 2]] - V[E[:, 0]]; ar = np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / 2; h = size(c); mx = .55 * h * h
        if (ar <= 1.2 * mx).all(): break
        d = triangle.triangulate(dict(vertices=V, triangles=E, segments=d['segments'], holes=np.array(H), triangle_max_area=mx[:, None]), 'rpq28YYa')
    return d['vertices'], d['triangles']
# cubic and quadratic shape functions through monomials
def nodes(p): return np.array([(i / p, j / p) for j in range(p + 1) for i in range(p + 1 - j)])
def mono(p, X): return np.stack([X[:, 0]**i * X[:, 1]**j for j in range(p + 1) for i in range(p + 1 - j)], 1)
def dmono(p, X): return np.stack([np.stack([(i * X[:, 0]**max(i - 1, 0) * X[:, 1]**j), (j * X[:, 0]**i * X[:, 1]**max(j - 1, 0))], 1) for j in range(p + 1) for i in range(p + 1 - j)], 1)
def number(V, E, p):
    """shared numbering of the degree-p nodes, by their place on the straight triangles."""
    N = nodes(p); lam = np.concatenate([1 - N.sum(1, keepdims=True), N], 1); key = np.einsum('qa,ta->tqa', np.round(lam * p).astype(np.int64), np.ones_like(E)); n = len(V)
    I = np.sort(np.where(key > 0, (E[:, None, :] + 1) * 16 + key, 0), 2); base = 16 * (n + 2); code = (I[..., 0] * base + I[..., 1]).astype(object) * base + I[..., 2] if base**3 > 9e18 else (I[..., 0] * base + I[..., 1]) * base + I[..., 2]
    u, inv = np.unique(code.ravel(), return_inverse=True); return inv.reshape(I.shape[:2]), len(u), lam
def pair(name, gap, dx):
    """'NAME1+NAME2': the first with a corner or side up at (0, 1), the second over it"""
    a, b = name.split('+'); P, c = outline(a, 0., 0.); Q, d = outline(b, gap, dx); f = np.array([1, -1.]); return ('poly', c * f + [0, 2], (P * f + [0, 2])[::-1]), ('poly', d, Q)
def solve(name, gap, dx, aa, m):
    A, B = pair(name, gap, dx); V, E = mesh(A, B, m, max(aa) > 0)
    e3, n3, l3 = number(V, E, 3); e2, n2, l2 = number(V, E, 2); X = np.einsum('qa,tad->tqd', l3, V[E]); tol = 1e-9
    bd = lambda X: np.min(np.stack([X[:, 0] - ROOM[0], ROOM[1] - X[:, 0], X[:, 1] - ROOM[2], ROOM[3] - X[:, 1]]), 0)
    tag = np.zeros(n3, int)
    vt = np.full(len(V), 0); vt[dist(A, V) < tol] = 1; vt[dist(B, V) < tol] = 2; vt[bd(V) < tol] = 3
    for i, j in ((0, 1), (1, 2), (2, 0)):
        on = (vt[E[:, i]] == vt[E[:, j]]) & (vt[E[:, i]] > 0); mid = (V[E[:, i]] + V[E[:, j]]) / 2; ln = np.hypot(*(V[E[:, i]] - V[E[:, j]]).T)
        for k, b in ((1, A), (2, B), (3, None)):
            w = on & (vt[E[:, i]] == k); dd = bd(mid) if b is None else dist(b, mid); w &= dd < (ln**2 / (4 * b[2]) if b is not None and b[0] == 'disc' else tol)
            q = np.nonzero(l3[:, 3 - i - j] < 1e-9)[0]; tag[e3[np.ix_(np.nonzero(w)[0], q)]] = k
            if b is not None and b[0] == 'disc':
                t = np.nonzero(w)[0]; Y = X[np.ix_(t, q)]; r = Y - b[1]; new = b[1] + r * (b[2] / np.hypot(r[..., 0], r[..., 1]))[..., None]
                c = np.nonzero((l3 > 1e-9).all(1))[0][0]; X[np.ix_(t, [c])] += .25 * (new - Y).sum(1, keepdims=True) * 1.5 / 1.5; X[np.ix_(t, q)] = new
    g, w = np.polynomial.legendre.leggauss(6); g = (g + 1) / 2; w = w / 2; G = np.array([(a, b * (1 - a)) for a in g for b in g]); W = np.array([wa * wb * (1 - a) for a, wa in zip(g, w) for wb in w])
    C3 = np.linalg.inv(mono(3, nodes(3))); N3 = mono(3, G) @ C3; D3 = np.einsum('qmd,mk->qkd', dmono(3, G), C3); N2 = mono(2, G) @ np.linalg.inv(mono(2, nodes(2)))
    K = M = Bx = 0; nt = len(E); I = lambda a, b: (np.repeat(a, b.shape[1], 1).ravel(), np.tile(b, (1, a.shape[1])).ravel()); Kl, Ml, Bl = [], [], []; area = 0
    J = np.einsum('qkd,tke->tqde', D3, X); det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]; assert (det > 0).all(), 'folded'
    Ji = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1), np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2) / det[..., None, None]; wd = det * W; area = wd.sum()
    D = np.einsum('tqed,qkd->tqke', Ji, D3); x, y = D[..., 0], D[..., 1]; f = lambda a, b: np.einsum('tq,tqi,tqj->tij', wd, a, b, optimize=True); xx, yy, xy = f(x, x), f(y, y), f(x, y)
    i, j = I(e3, e3); S = lambda v, r, c, sh: sp.csr_matrix((v.ravel(), (r, c)), shape=sh); s2 = (n3, n3)
    Kuu = S(2 * xx + yy, i, j, s2); Kvv = S(xx + 2 * yy, i, j, s2); Kuv = S(np.swapaxes(xy, 1, 2), i, j, s2)        # u-row, v-column: u_y v_x
    M = S(np.einsum('tq,qi,qj->tij', wd, N3, N3, optimize=True), i, j, s2)
    i, j = I(e2, e3); Bx, By = [S(-np.einsum('tq,qi,tqj->tij', wd, N2, q, optimize=True), i, j, (n2, n3)) for q in (x, y)]
    K1 = sp.bmat([[Kuu, Kuv], [Kuv.T, Kvv]]).tocsr(); M1 = sp.block_diag([M, M]).tocsr(); Bm = sp.hstack([Bx, By]).tocsr()
    XX = np.zeros((n3, 2)); XX[e3] = X; U = np.zeros((2 * n3, 6))
    for k, b in ((1, A), (2, B)):
        q = tag == k; r = XX[q] - b[1]; o = 3 * (k - 1); z = np.nonzero(q)[0]; U[z, o] = 1; U[z + n3, o + 1] = 1; U[z, o + 2] = -r[:, 1]; U[z + n3, o + 2] = r[:, 0]
    fr = np.nonzero(np.tile(tag, 2) == 0)[0]; out = {}
    for a in aa:
        Ka = K1 + a * M1; q = np.arange(1, n2); Bf = Bm[q][:, fr]; Z = sp.bmat([[Ka[fr][:, fr], Bf.T], [Bf, None]]).tocsr() + sp.diags(np.r_[np.zeros(len(fr)), np.full(len(q), -1e-14)])
        rhs = -np.concatenate([(Ka[fr] @ U), (Bm[q] @ U)]); ps = PyPardisoSolver(mtype=11); s = ps.solve(Z.tocsr(), rhs); s += ps.solve(Z.tocsr(), rhs - Z @ s); u = U.copy(); u[fr] = s[:len(fr)]
        pr = np.zeros((n2, 6)); pr[1:] = s[len(fr):]; R = u.T @ (Ka @ u) + 2 * (u.T @ (Bm.T @ pr)); out[a] = (R + R.T) / 2; info = abs(Bm @ u).max()       # energy with the leftover volume error paid by the pressure ps.free_memory(everything=True)
    return out, dict(nt=nt, n=2 * n3 + n2, area=area, leak=info)
if __name__ == '__main__':
    np.set_printoptions(precision=6, linewidth=160)
    name, gap, dx = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    for m in map(float, sys.argv[4].split(',')):
        t = time.time(); o, i = solve(name, gap, dx, (0., 1280.), m)
        for a in o: print(m, a, o[a][[4, 3, 5, 1, 0, 2], [4, 3, 5, 1, 0, 2]], i, '%.1f s' % (time.time() - t), flush=True)
