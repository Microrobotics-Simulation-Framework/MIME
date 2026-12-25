"""fe.py: flat Stokes reference, own code: degree p velocity, degree p - 1 pressure (both continuous) on a fitted tensor grid, geometric grading to every line of the shape, Gauss-Lobatto nodes.
Resistance a unit length (viscosity 1) for motions (tag, kind): kind 0, 1 in the plane, 2 along the third axis, 3 spin about cen."""
import numpy as np, scipy.sparse as sp
from numpy.polynomial import legendre as lg

def nodes(p):
    if p == 1: return np.array([0., 1.])
    c = np.zeros(p + 1); c[p] = 1; return np.concatenate([[0.], np.sort(lg.legroots(lg.legder(c)).real) / 2 + .5, [1.]])
def basis(p, t):
    x = nodes(p); V = lg.legvander(2 * x - 1, p); I = np.linalg.inv(V); D = np.stack([lg.legval(2 * t - 1, lg.legder(np.eye(p + 1)[k])) if k else 0 * t for k in range(p + 1)], 1) * 2; return lg.legvander(2 * t - 1, p) @ I, D @ I
def lines(must, small, big, q=.2):
    """each stretch between two lines of the shape cut geometrically towards both ends down to 'small' of its length scale"""
    must = np.unique(must); g = np.diff(must); out = [must[0]]
    for i, (a, b) in enumerate(zip(must, must[1:])):
        L = b - a; s = min(small, L / 4) ; k = max(0, int(np.ceil(np.log(L / 2 / s) / np.log(1 / q)))); e = L / 2 * q**np.arange(k, 0, -1.); mid = [L / 2] if L / 2 <= big else []
        up = np.concatenate([[0.], e, [L / 2]]); u = [0.]
        for l, r in zip(up, up[1:]): n = max(1, int(np.ceil((r - l) / big))); u += list(l + (r - l) * np.arange(1, n + 1) / n)
        u = np.array(u); out += list(a + u[1:]) + list(b - u[::-1][1:-1]) + [b]
    return np.array(out)
def solve(a, b, tag, motions, p=5, per=False, fmap=None, jac=None, cen=(0., 0.), shift=1e-7):
    """a, b: grid lines; tag[i, j]: 0 fluid, > 0 body, < 0 held; outside: held, or tag 'edge' given by tag's own frame of ghost cells (shape (nx + 2, ny + 2))"""
    from pypardiso import spsolve
    nx, ny = len(a) - 1, len(b) - 1; G = tag if tag.shape == (nx + 2, ny + 2) else np.pad(tag, 1, constant_values=-1)
    if per: G[:, 0], G[:, -1] = G[:, -2], G[:, 1]
    ce = np.argwhere(G[1:-1, 1:-1] == 0); g, w = lg.leggauss(p + 2); g = g / 2 + .5; w = w / 2; ng = len(g)
    N, D = basis(p, g); M, _ = basis(p - 1, g); hx, hy = np.diff(a)[ce[:, 0]], np.diff(b)[ce[:, 1]]
    A = np.einsum('qi,rj->qrij', D, N).reshape(ng**2, -1); B = np.einsum('qi,rj->qrij', N, D).reshape(ng**2, -1); Q = np.einsum('qi,rj->qrij', M, M).reshape(ng**2, -1); W = np.outer(w, w).ravel()
    X = a[ce[:, 0]][:, None] + hx[:, None] * np.repeat(g, ng); Y = b[ce[:, 1]][:, None] + hy[:, None] * np.tile(g, ng); one = np.ones_like(X); J = jac(X, Y) if jac else ((one, 0 * X), (0 * X, one)); det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
    wq = W * abs(det) * (hx * hy)[:, None]; gx = A[None] / hx[:, None, None]; gy = B[None] / hy[:, None, None]
    Gr = [gx * (J[1][1] / det)[..., None] - gy * (J[1][0] / det)[..., None], gy * (J[0][0] / det)[..., None] - gx * (J[0][1] / det)[..., None]]
    def num(q):
        m = q * ny if per else q * ny + 1; I = q * ce[:, :1] + np.repeat(np.arange(q + 1), q + 1); K = q * ce[:, 1:] + np.tile(np.arange(q + 1), q + 1); c = I * m + (K % m if per else K); u, i = np.unique(c, return_inverse=True); return u, i.reshape(c.shape), m
    u3, d3, m3 = num(p); u2, d2, _ = num(p - 1); n, m = len(u3), len(u2)
    S = lambda E, r, c, s: sp.csr_matrix((E.ravel(), (np.repeat(r, c.shape[1], 1).ravel(), np.tile(c, (1, r.shape[1])).ravel())), s)
    L = [[S(np.einsum('eq,eqa,eqb->eab', wq, Gr[i], Gr[j], optimize=True), d3, d3, (n, n)) for j in (0, 1)] for i in (0, 1)]; Lap = L[0][0] + L[1][1]
    K = sp.bmat([[Lap + L[0][0], L[1][0]], [L[0][1], Lap + L[1][1]]]).tocsr(); C = sp.hstack([S(np.einsum('eq,qa,eqb->eab', wq, Q, Gr[i], optimize=True), d2, d3, (m, n)) for i in (0, 1)]).tocsr()
    I, K3 = u3 // m3, u3 % m3; on = np.zeros(n, int)
    for q in range(n):                                                         # tags of the grid cells round a node
        i, j = I[q], K3[q]; ii = [i // p + 1] + ([i // p] if i % p == 0 else []); jj = [j // p + 1] + ([j // p] if j % p == 0 else []); t = [G[x, y] for x in ii for y in jj if G[x, y] != 0]; on[q] = 0 if not t else max(t)
    z = nodes(p); at = lambda l, k: np.where(k // p < len(l) - 1, l[np.minimum(k // p, len(l) - 2)] + np.diff(l)[np.minimum(k // p, len(l) - 2)] * z[k % p], l[-1]); xa, yb = at(a, I), at(b, K3); xy = np.array(fmap(xa, yb) if fmap else (xa, yb))
    fr = np.flatnonzero(on == 0); V = np.zeros((2 * n, len(motions))); Z = np.zeros((n, len(motions)))
    for t, (bd, k) in enumerate(motions):
        q = np.flatnonzero(on == bd)
        if k < 2: V[q + k * n, t] = 1
        elif k == 2: Z[q, t] = 1
        else: V[q, t] = -(xy[1][q] - cen[1]); V[q + n, t] = xy[0][q] - cen[0]
    Z[fr] = -spsolve(Lap[fr][:, fr].tocsr(), np.asfortranarray(Lap[fr] @ Z)).reshape(len(fr), -1); f2 = np.append(fr, fr + n)
    dg = 1 / np.sqrt(K.diagonal()[f2]); Cs = (C[:, f2] @ sp.diags(dg)).tocsr(); rs = 1 / np.sqrt(np.asarray(Cs.multiply(Cs).sum(1)).ravel()); Cs = sp.diags(rs) @ Cs; Ks = sp.diags(dg) @ K[f2][:, f2] @ sp.diags(dg)
    from scipy.sparse.linalg import splu                                  # (MKL's pivoting is not accurate enough here)
    nf = len(f2); H = sp.bmat([[Ks, Cs.T], [Cs, -shift * sp.identity(m)]]).tocsr(); H0 = sp.bmat([[Ks, Cs.T], [Cs, None]]).tocsr(); r = -np.vstack([dg[:, None] * (K[f2] @ V), rs[:, None] * (C @ V)]); z0 = 1 / rs; z0 /= np.linalg.norm(z0)      # constant pressure
    def pr(y): y[nf:] -= z0[:, None] * (z0 @ y[nf:]); return y
    net = float(abs(z0 @ r[nf:]).max()); r = pr(r); x = 0 * r; h = []; lu = splu(H.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.01, options=dict(SymmetricMode=True))
    for _ in range(60):
        q = pr(r - H0 @ x); h.append(np.linalg.norm(q) / np.linalg.norm(r))
        if h[-1] < 1e-13 or len(h) > 6 and h[-1] > .7 * h[-4]: break
        x = pr(x + lu.solve(q))
    V[f2] = dg[:, None] * x[:nf]; return V.T @ (K @ V) + Z.T @ (Lap @ Z), dict(n=nf + m, res=float(h[-1]), its=len(h), net=net)
