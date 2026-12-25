"""ref2.py: flat reference on a grid fitted to the shape: continuous Q3 velocity, Q2 pressure, graded to the corners. Resistance a unit length for (x, y, axial, spin) of each body"""
import sys, json, os, numpy as np, scipy.sparse as sp, cases
from core import gauss
def lagr(p, t):
    x = np.linspace(0, 1, p + 1); N = np.ones((len(t), p + 1)); D = np.zeros((len(t), p + 1))
    for i in range(p + 1):
        o = [j for j in range(p + 1) if j != i]; N[:, i] = np.prod([(t - x[j]) / (x[i] - x[j]) for j in o], 0); D[:, i] = sum(np.prod([np.ones_like(t) / (x[i] - x[k])] + [(t - x[j]) / (x[i] - x[j]) for j in o if j != k], 0) for k in o)
    return N, D
def solve(a, b, solid, fmap, dmap, per, bodies, cen=(0, 0), probe=None):
    from pypardiso import spsolve
    nx, ny = len(a) - 1, len(b) - 1; ce = np.argwhere(solid == 0); g, w = gauss(5); W = np.outer(w, w).ravel(); T = {}
    for p in (3, 2):
        N, D = lagr(p, g); T[p] = (np.einsum('qi,rj->qrij', N, N).reshape(25, -1), np.einsum('qi,rj->qrij', D, N).reshape(25, -1), np.einsum('qi,rj->qrij', N, D).reshape(25, -1))
    def dof(p, c):
        my = p * ny if per else p * ny + 1; I = p * c[:, 0, None] + np.repeat(np.arange(p + 1), p + 1); J = p * c[:, 1, None] + np.tile(np.arange(p + 1), p + 1); return I * my + (J % my if per else J), my
    hx, hy = np.diff(a)[ce[:, 0]], np.diff(b)[ce[:, 1]]; X = a[ce[:, 0]][:, None] + hx[:, None] * np.repeat(g, 5); Y = b[ce[:, 1]][:, None] + hy[:, None] * np.tile(g, 5); J = dmap(X, Y); det = J[0][0] * J[1][1] - J[0][1] * J[1][0]                       # J[i][k]: d x_i / d s_k
    iv = [[J[1][1] / det, -J[0][1] / det], [-J[1][0] / det, J[0][0] / det]]; wq = W * abs(det) * (hx * hy)[:, None]
    N3, A3, B3 = T[3]; N2 = T[2][0]; g1 = A3[None] / hx[:, None, None]; g2 = B3[None] / hy[:, None, None]; Gx = [g1 * iv[0][i][..., None] + g2 * iv[1][i][..., None] for i in (0, 1)]
    d3, my = dof(3, ce); d2, _ = dof(2, ce); u3, d3 = np.unique(d3, return_inverse=True); d3 = d3.reshape(-1, 16); u2, d2 = np.unique(d2, return_inverse=True); d2 = d2.reshape(-1, 9); n, m = len(u3), len(u2)
    asm = lambda E, r, c, s: sp.csr_matrix((E.ravel(), (np.repeat(r, c.shape[1], 1).ravel(), np.tile(c, (1, r.shape[1])).ravel())), s); L = {(i, j): asm(np.einsum('eq,eqa,eqb->eab', wq, Gx[i], Gx[j]), d3, d3, (n, n)) for i in (0, 1) for j in (0, 1)}; Lap = L[0, 0] + L[1, 1]
    K = sp.bmat([[Lap + L[0, 0], L[1, 0]], [L[0, 1], Lap + L[1, 1]]]).tocsr(); Bd = sp.hstack([asm(-np.einsum('eq,qa,eqb->eab', wq, N2, Gx[i]), d2, d3, (m, n)) for i in (0, 1)]).tocsr()
    sol = np.pad(solid, 1, constant_values=-1); sol[1:-1, 1:-1] = solid
    if per: sol[:, 0], sol[:, -1] = sol[:, -2], sol[:, 1]
    sol[0] = INNER                                                          # inside the innermost line: the rod (or a held wall)
    on = np.zeros(n, int); I3, J3 = u3 // my, u3 % my
    for q in range(n):                                                       # a node on a wall: any solid cell of the grid that touches it
        i, j = I3[q], J3[q]; ii = {i // 3 + 1, (i - 1) // 3 + 1 if i % 3 == 0 else i // 3 + 1}; jj = {j // 3 + 1, (j - 1) // 3 + 1 if j % 3 == 0 else j // 3 + 1}; t = [sol[x, y] for x in ii for y in jj if sol[x, y] != 0]
        if t: on[q] = max(t) if max(t) > 0 else -1
    s1 = lambda k, x, N: x[k // N] if k % N == 0 else x[k // N] + (x[k // N + 1] - x[k // N]) * (k % N) / N; xy = np.array([fmap(s1(i, a, 3), s1(j, b, 3)) for i, j in zip(I3, J3)]); fr = np.flatnonzero(on == 0); nb = len(bodies); O = [(b_, k) for b_ in bodies for k in range(4)]; V = np.zeros((2 * n, len(O))); A = np.zeros((n, len(O)))
    for t, (b_, k) in enumerate(O):
        q = np.flatnonzero(on == b_)
        if k < 2: V[q + k * n, t] = 1
        elif k == 2: A[q, t] = 1
        else: V[q, t] = -(xy[q, 1] - cen[1]); V[q + n, t] = xy[q, 0] - cen[0]
    A[fr] = -spsolve(Lap[fr][:, fr].tocsr(), np.asfortranarray(Lap[fr] @ A)).reshape(len(fr), -1); f2 = np.concatenate([fr, fr + n]); eps = 1e-9; M = asm(np.einsum('eq,qa,qb->eab', wq, N2, N2), d2, d2, (m, m)); Z = sp.bmat([[K[f2][:, f2], Bd[:, f2].T], [Bd[:, f2], -eps * M]]).tocsr(); r = -np.vstack([K[f2] @ V, Bd @ V]); y = 0 * r
    x = np.zeros_like(r)
    for _ in range(3): e = r - Z @ x - np.vstack([0 * x[:len(f2)], eps * (M @ x[len(f2):])]); x = x + spsolve(Z, np.asfortranarray(e)).reshape(e.shape)
    U = V.copy(); U[f2] = x[:len(f2)]; P = x[len(f2):]; R = U.T @ (K @ U) + A.T @ (Lap @ A); o = dict(R=R.tolist(), n=int(len(f2) + m))
    if probe is not None:
        o['p'] = []
        for (sx, sy) in probe:
            i, j = np.searchsorted(a, sx) - 1, np.searchsorted(b, sy) - 1; e = np.flatnonzero((ce == (i, j)).all(1))[0]; Na, _ = lagr(2, np.array([(sx - a[i]) / (a[i + 1] - a[i])])); Nb, _ = lagr(2, np.array([(sy - b[j]) / (b[j + 1] - b[j])])); o['p'].append((np.kron(Na[0], Nb[0]) @ P[d2[e]]).tolist())
    return o
def rod(rod_, rim, al, hm, hc, probe=None):
    a = cases.grid(rod_, 1., [rim], hm, hc); b = np.concatenate([cases.grid(-al, al, [], min(hm, al / 2), min(hc, al / 4)), cases.grid(al, 2 * np.pi - al, [], hm, hc)[1:]]); s = np.where(((a[:-1] + a[1:]) / 2 < rim)[:, None] & ((b[:-1] + b[1:]) / 2 < al)[None], 1, 0)
    sol = s.copy(); f = lambda r, t: (r * np.cos(t), r * np.sin(t)); d = lambda r, t: [[np.cos(t), -r * np.sin(t)], [np.sin(t), r * np.cos(t)]]
    global INNER; INNER = 1; return solve(a, b, sol, f, d, True, [1], probe=probe)
def flat(geo, hm, hc, bodies, cen, probe=None):
    X, Y, T = geo; a = cases.grid(X[0], X[-1], X, hm, hc); b = cases.grid(Y[0], Y[-1], Y, hm, hc); s = np.array([[T((p + q) / 2, (u + v) / 2) for u, v in zip(b, b[1:])] for p, q in zip(a, a[1:])]); one = lambda x, y: [[1. + 0 * x, 0 * x], [0 * x, 1. + 0 * x]]; global INNER; INNER = -1; return solve(a, b, s, lambda x, y: (x, y), one, False, bodies, cen, probe)
INNER = -1
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); import run3 as run; q = {k: run.val(v) for k, v in (t.split('=') for t in sys.argv[2:])}; out = []
    for hm, hc in q['h']:
        c = {**q, 'h': None}
        if q['kind'] == 'rod': o = rod(q['rod'], q['rim'], q['al'], hm, hc, [(np.hypot(*x), np.arctan2(x[1], x[0]) % (2 * np.pi)) for x in q.get('probe', [])] or None)
        if q['kind'] == 'plate': o = flat(cases.plate_geo(q['len'], q['t']), hm, hc, [1], (1, 1), q.get('probe'))
        if q['kind'] == 'wall': o = flat(cases.wall_geo(q['t'], q.get('hole', 0.)), hm, hc, [1, 2], (0, 0), q.get('probe'))
        o.update(q=c, hm=hm, hc=hc); out.append(o); print(c, hm, hc, o['n'], '\n', np.array(o['R']), o.get('p'), flush=True); json.dump(out, open('out/%s.json' % sys.argv[1], 'w'))
