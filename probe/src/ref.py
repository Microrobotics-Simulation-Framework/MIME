"""Fitted tensor-product reference, quarter of the room: Q2 velocity, linear pressure in each cell (removed by a penalty with corrections)."""
import sys, json, numpy as np, scipy.sparse as sp, itertools, time
from pypardiso import PyPardisoSolver
def grade(a, b, s0, r, side):   # cells from size s0 growing by r, away from `side`
    x = [0.]; s = s0
    while x[-1] < b - a: x.append(x[-1] + s); s *= r
    x = np.array(x) * (b - a) / x[-1]
    return a + x if side == 'a' else (b - x)[::-1]
def two(a, b, sa, sb, r):       # fine at both ends
    m = (a + b) / 2; return np.r_[grade(a, m, sa, r, 'a'), grade(m, b, sb, r, 'b')[1:]]
def run(gap, lat, rr, nf, L=4., size=(1., 1., 1.)):
    e = gap / lat; hx = size[0] / 2; mid = L / 2
    xs = np.r_[two(0, mid - hx, .3, e, rr), grade(mid - hx, mid, e, rr, 'a')[1:]]
    zf = two(0, gap, gap / nf / 1.5, gap / nf / 1.5, 1.3)
    z = np.r_[zf, two(gap, gap + size[2], e, e, rr)[1:], two(gap + size[2], L, max(e, .02), .3, rr)[1:]]
    ax = [xs, xs, z]; nc = [len(a) - 1 for a in ax]; nn = [2 * k + 1 for k in nc]
    gx, gw = np.polynomial.legendre.leggauss(3); x = (gx + 1) / 2; w = gw / 2
    N = np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)], 1); D = np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1], 1)
    M1 = np.einsum('q,qi,qj->ij', w, N, N); C1 = np.einsum('q,qi,qj->ij', w, D, N); K1 = np.einsum('q,qi,qj->ij', w, D, D)
    P = np.stack([np.ones(3), x - .5], 1); pn = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    PN = np.einsum('q,qp,qi->pi', w, P, N); PD = np.einsum('q,qp,qi->pi', w, P, D)
    pm = np.array([1, 1 / 12, 1 / 12, 1 / 12]); k3 = lambda a, b, c: np.einsum('ij,kl,mn->ikmjln', a, b, c).reshape(27, 27)
    id3 = np.arange(np.prod(nn)).reshape(nn); I, Jj, V = [], [], []; BE = []; dofs = []; vol = []
    for c in itertools.product(*map(range, nc)):
        mc = [(ax[k][c[k]] + ax[k][c[k] + 1]) / 2 for k in range(3)]
        if mc[0] > mid - hx and mc[1] > mid - hx and gap < mc[2] < gap + size[2]: continue
        s = [ax[k][c[k] + 1] - ax[k][c[k]] for k in range(3)]; v = s[0] * s[1] * s[2]
        G = np.zeros((3, 3, 27, 27))
        for a in range(3):
            for b in range(3):
                t = [K1 if a == b == k else C1 if a == k else C1.T if b == k else M1 for k in range(3)]
                G[a, b] = k3(*t) * v / s[a] / s[b]
        lap = G[0, 0] + G[1, 1] + G[2, 2]; Ke = np.zeros((27, 3, 27, 3))
        for a in range(3):
            for b in range(3): Ke[:, a, :, b] = G[b, a] + (lap if a == b else 0)
        Be = np.zeros((4, 27, 3))
        for q, p in enumerate(pn):
            for a in range(3):
                t = [(PD if k == a else PN)[p[k]] for k in range(3)]; Be[q, :, a] = np.einsum('i,j,k->ijk', *t).ravel() * v / s[a]
        ids = id3[2 * c[0]:2 * c[0] + 3, 2 * c[1]:2 * c[1] + 3, 2 * c[2]:2 * c[2] + 3].ravel(); d = (ids[:, None] * 3 + np.arange(3)).ravel()
        dofs.append(d); BE.append(Be.reshape(4, 81)); vol.append(v); V.append(Ke.reshape(81, 81))
    dofs = np.array(dofs); BE = np.array(BE); vol = np.array(vol); V = np.array(V); n = id3.size * 3; ne = len(vol)
    pen = 1e2 / gap**2; W = pen / (vol[:, None] * pm)
    I = np.repeat(dofs, 81, 1).ravel(); Jj = np.tile(dofs, (1, 81)).ravel()
    Kt = sp.coo_matrix((V.ravel(), (I, Jj)), (n, n)).tocsr()
    V += np.einsum('eqi,eq,eqj->eij', BE, W, BE, optimize=True)
    A = sp.coo_matrix((V.ravel(), (I, Jj)), (n, n)).tocsr(); del V, I, Jj
    B = sp.coo_matrix((BE.ravel(), (np.repeat(np.arange(4 * ne), 81), np.repeat(dofs, 4, 0).reshape(ne, 4, 81).ravel())), (4 * ne, n)).tocsr(); Wd = W.ravel()
    X = np.stack(np.meshgrid(*[np.interp(np.arange(nn[k]), np.arange(0, nn[k], 2), ax[k]) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
    used = np.zeros(id3.size, bool); used[(dofs // 3).ravel()] = True; ev = 1e-9
    wall = (X[:, 0] < ev) | (X[:, 1] < ev) | (X[:, 2] < ev) | (X[:, 2] > L - ev)
    body = (X[:, 0] > mid - hx - ev) & (X[:, 1] > mid - hx - ev) & (X[:, 2] > gap - ev) & (X[:, 2] < gap + size[2] + ev)
    out = {}; org = np.array([mid, mid, gap / 2]); R = np.zeros((3, 3))
    for anti, mots in ((None, ['z']), (0, ['x', 'ry'])):
        fix = np.repeat(~used | wall | body, 3).reshape(-1, 3)
        for k in (0, 1):
            on = X[:, k] > mid - ev
            for a in range(3):
                if (a == k) != (k == anti): fix[on, a] = True    # symmetric: normal part zero; odd: the others
        # odd in x: at the plane u_y = u_z = 0 and u_x free
        fr = np.flatnonzero(~fix.ravel()); U = np.zeros((n, len(mots)))
        for j, q in enumerate(mots):
            v = np.zeros_like(X)
            if q == 'z': v[body, 2] = 1
            elif q == 'x': v[body, 0] = 1
            else: r_ = X[body] - org; v[body, 0] = r_[:, 2]; v[body, 2] = -r_[:, 0]
            U[:, j] = v.ravel()
        s = PyPardisoSolver(mtype=2); Af = sp.triu(A[fr][:, fr], format='csr'); s.factorize(Af)
        lam = np.zeros((4 * ne, len(mots))); hist = []
        for it in range(6):
            r = -(A @ U + B.T @ lam)[fr]; U[fr] += s.solve(Af, np.asfortranarray(r)).reshape(len(fr), -1)
            dv = B @ U; lam += Wd[:, None] * dv; hist.append(float(np.abs(dv).max()))
        E = 4 * U.T @ (Kt @ U); out[str(mots)] = E.tolist(); s.free_memory(everything=True)
        print(gap, lat, mots, "cells", nc, "free", len(fr), E.tolist(), "div", hist, flush=True)
    return dict(gap=gap, lat=lat, grade=rr, nc=nc, E=out)
if __name__ == "__main__":
    t = time.time(); res = []
    for a in sys.argv[2:]:
        g, lat, r, nf, *Lr = a.split(':'); Lr = float(Lr[0]) if Lr else 4.
        try: res.append(run(float(g), float(lat), float(r), int(nf), L=Lr))
        except Exception as e: print("failed", a, e, flush=True)
        json.dump(res, open(sys.argv[1], 'w')); print(time.time() - t, flush=True)
