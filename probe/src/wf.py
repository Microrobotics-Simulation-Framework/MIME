"""From R10AT3 (another hand), unchanged but for the point on an outer face: foot of the inside point (needed beside mirrors).
Split tetrahedra (each cut in 12), cubics with a continuous slope: 28 numbers a cell.
Control points written out from the slope conditions. Numbers: value and slope at a corner, two slopes across each side at its middle."""
import numpy as np, itertools
FACE = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]
EDGE = list(itertools.combinations(range(4), 2))
SUB = [(i, j, 4 + k, 8) for k in range(4) for i, j in itertools.combinations(FACE[k], 2)]
EXPO = [e for e in itertools.product(range(4), repeat=4) if sum(e) == 3]
F3 = [1, 1, 2, 6]
COEF = np.array([6 / (F3[a] * F3[b] * F3[c] * F3[d]) for a, b, c, d in EXPO])
EX = np.array(EXPO)

def bary_in(V, x):
    """barycentric numbers of x [n,3] in V [n,4,3]"""
    A = np.concatenate([V.transpose(0, 2, 1), np.ones((len(V), 1, 4))], 1)
    return np.linalg.solve(A, np.concatenate([x, np.ones((len(x), 1))], 1)[..., None])[..., 0]

class WF:
    def __init__(s, P, T, bad=0.):
        s.P = P; s.T = T = np.sort(T, 1); nt = len(T); V = P[T]
        ar = np.stack([.5 * np.linalg.norm(np.cross(V[:, f[1]] - V[:, f[0]], V[:, f[2]] - V[:, f[0]]), axis=1) for f in FACE], 1)
        beta = ar / ar.sum(1, keepdims=True); c0 = np.einsum('nk,nkd->nd', beta, V)
        faces = {}
        for t in range(nt):
            for k, f in enumerate(FACE): faces.setdefault(tuple(T[t, list(f)]), []).append((t, k))
        fb = np.zeros((nt, 4, 3)); fp = np.zeros((nt, 4, 3))
        for key, L in faces.items():
            a, b, c = P[list(key)]
            n = np.cross(b - a, c - a)
            if len(L) == 2:
                p, q = c0[L[0][0]], c0[L[1][0]]; r = (n @ (a - p)) / (n @ (q - p)); x = p + r * (q - p)
            else: p = c0[L[0][0]]; x = p + (n @ (a - p)) / (n @ n) * n
            A = np.vstack([np.array([a, b, c]).T, ]); lam = np.linalg.lstsq(np.vstack([A, np.ones(3)]), np.append(x, 1), rcond=None)[0]
            if bad and len(L) == 2: lam = lam * (1 - bad) + bad * np.array([.6, .3, .1])
            assert lam.min() > 0.0001, lam
            for (t, k) in L: fb[t, k] = lam; fp[t, k] = lam @ np.array([a, b, c])
        E = np.array([[tuple(T[t, list(e)]) for e in EDGE] for t in range(nt)]).reshape(-1, 2)
        ue, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.reshape(nt, 6)
        d = P[ue[:, 1]] - P[ue[:, 0]]; Le = np.linalg.norm(d, axis=1); th = d / Le[:, None]
        ref = np.eye(3)[np.argmin(np.abs(th), 1)]; n1 = np.cross(th, ref); n1 /= np.linalg.norm(n1, axis=1)[:, None]; n2 = np.cross(th, n1)
        nv = len(P); s.ndof = 4 * nv + 2 * len(ue)
        s.dof = np.concatenate([(4 * T[:, :, None] + np.arange(4)).reshape(nt, 16), (4 * nv + 2 * inv[:, :, None] + np.arange(2)).reshape(nt, 12)], 1)
        X = np.concatenate([V, fp, c0[:, None]], 1); s.X = X
        z = lambda: np.zeros((nt, 28)); C = {}
        val = []; gr = []
        for i in range(4):
            v = z(); v[:, 4 * i] = 1; g = np.zeros((nt, 3, 28))
            for a in range(3): g[:, a, 4 * i + 1 + a] = 1
            val.append(v); gr.append(g); C[i, i, i] = v
            for x in range(9):
                if x != i: C[tuple(sorted((i, i, x)))] = v + np.einsum('nd,ndm->nm', X[:, x] - X[:, i], g) / 3
        for e, (i, j) in enumerate(EDGE):
            I = inv[:, e]; t = th[I]; L = Le[I]
            dt = 1.5 * (val[j] - val[i]) / L[:, None] - .25 * np.einsum('nd,ndm->nm', t, gr[i] + gr[j])
            G = np.einsum('nd,nm->ndm', t, dt)
            G[:, :, 16 + 2 * e] += n1[I]; G[:, :, 17 + 2 * e] += n2[I]
            sm = (C[i, i, i] + 3 * C[i, i, j] + 3 * C[i, j, j] + C[j, j, j]) / 8; m = .5 * (X[:, i] + X[:, j])
            for x in [4 + k for k in range(4) if i in FACE[k] and j in FACE[k]] + [8]:
                D = np.einsum('nd,ndm->nm', X[:, x] - m, G)
                C[i, j, x] = 2 * (D / 3 + sm - .25 * (C[tuple(sorted((i, i, x)))] + C[tuple(sorted((j, j, x)))]))
        g = lambda *k: C[tuple(sorted(k))]
        for k in range(4):
            f = 4 + k
            for i in FACE[k]:
                C[i, f, f] = sum(fb[:, k, q, None] * g(i, j, f) for q, j in enumerate(FACE[k]))
                C[i, f, 8] = sum(fb[:, k, q, None] * g(i, j, 8) for q, j in enumerate(FACE[k]))
            C[f, f, f] = sum(fb[:, k, q, None] * g(j, f, f) for q, j in enumerate(FACE[k]))
            C[f, f, 8] = sum(fb[:, k, q, None] * g(j, f, 8) for q, j in enumerate(FACE[k]))
        for i in range(4): C[i, 8, 8] = sum(beta[:, j, None] * g(i, j, 8) for j in range(4))
        for k in range(4): C[4 + k, 8, 8] = sum(fb[:, k, q, None] * g(j, 8, 8) for q, j in enumerate(FACE[k]))
        C[8, 8, 8] = sum(beta[:, j, None] * g(j, 8, 8) for j in range(4))
        s.M = np.zeros((nt, 12, 20, 28))
        for u, S in enumerate(SUB):
            for q, e in enumerate(EXPO): s.M[:, u, q] = g(*[S[a] for a in range(4) for _ in range(e[a])])
        A = np.ones((nt, 12, 4, 4))
        for u, S in enumerate(SUB): A[:, u, :3, :] = X[:, list(S)].transpose(0, 2, 1)
        s.Ai = np.linalg.inv(A)      # rows: lambda_a = Ai[a,:3].x + Ai[a,3]
        s.vol = np.abs(np.linalg.det(A)) / 6
    def eval(s, t, u, x):
        """values, slopes, second slopes [n,28], [n,28,3], [n,28,3,3] of the 28 functions"""
        Ai = s.Ai[t, u]; lam = np.einsum('nad,nd->na', Ai[:, :, :3], x) + Ai[:, :, 3]; G = Ai[:, :, :3]
        pw = np.stack([np.ones_like(lam), lam, lam ** 2, lam ** 3], 2)
        d1 = np.stack([0 * lam, 0 * lam + 1, 2 * lam, 3 * lam ** 2], 2); d2 = np.stack([0 * lam, 0 * lam, 0 * lam + 2, 6 * lam], 2)
        sel = lambda A: np.stack([A[:, a, EX[:, a]] for a in range(4)], 2)     # n,20,4
        p, q, r = sel(pw), sel(d1), sel(d2); n = len(t)
        B = COEF * p.prod(2); dB = np.zeros((n, 20, 4)); hB = np.zeros((n, 20, 4, 4))
        for a in range(4):
            o = [b for b in range(4) if b != a]; dB[:, :, a] = COEF * q[:, :, a] * p[:, :, o].prod(2); hB[:, :, a, a] = COEF * r[:, :, a] * p[:, :, o].prod(2)
            for b in range(a):
                o2 = [c for c in range(4) if c != a and c != b]
                hB[:, :, a, b] = hB[:, :, b, a] = COEF * q[:, :, a] * q[:, :, b] * p[:, :, o2].prod(2)
        g = np.matmul(dB, G); h = np.einsum('nqab,nbd->nqad', hB, G); h = np.einsum('nqad,nac->nqcd', h, G)
        Mt = s.M[t, u].transpose(0, 2, 1); n10 = np.concatenate([B[:, :, None], g, h.reshape(n, 20, 9)], 2)
        R = np.matmul(Mt, n10)
        return R[:, :, 0], R[:, :, 1:4], R[:, :, 4:].reshape(n, 28, 3, 3)

if __name__ == '__main__':
    rng = np.random.default_rng(1); P = np.vstack([np.array(list(itertools.product([0, 1, 2], repeat=3))) * 1.]); P += rng.uniform(-.13, .13, P.shape)
    idx = lambda i: 9 * i[0] + 3 * i[1] + i[2]; TT = []
    for c0 in itertools.product([0, 1], repeat=3):
        for pm in itertools.permutations(range(3)):
            q = np.array(c0); L = [idx(q)]
            for a in pm: q = q.copy(); q[a] += 1; L.append(idx(q))
            TT.append(L)
    TT = np.array(TT)
    for bad in (0, .05):
        w = WF(P, TT, bad); c = rng.normal(size=w.ndof)
        # cubic kept
        A = rng.normal(size=(3, 3, 3)); f = lambda x: np.einsum('abc,na,nb,nc->n', A, x, x, x)
        df = lambda x: np.einsum('abc,nb,nc->na', A, x, x) + np.einsum('bac,nb,nc->na', A, x, x) + np.einsum('bca,nb,nc->na', A, x, x)
        nv = len(P); cc = np.zeros(w.ndof); cc[0:4 * nv:4] = f(P); g = df(P)
        for a in range(3): cc[1 + a:4 * nv:4] = g[:, a]
        # sides' numbers by least squares on random points
        n = 4000; t = rng.integers(0, len(w.T), n); u = rng.integers(0, 12, n); lam = rng.dirichlet(np.ones(4), n)
        x = np.einsum('na,nad->nd', lam, np.stack([w.X[t[i]][list(SUB[u[i]])] for i in range(n)])); N, dN, hN = w.eval(t, u, x)
        Bm = np.zeros((n, w.ndof)); np.put_along_axis(Bm, w.dof[t], N, 1)
        sol = np.linalg.lstsq(Bm, f(x), rcond=None)[0]; print('cubic kept', abs(Bm @ sol - f(x)).max(), abs(sol - cc)[:4 * nv].max())
        # slope jump at faces of all small cells: points near faces, located from both sides
        from collections import defaultdict
        D = defaultdict(list)
        for tt in range(len(w.T)):
            for uu, S in enumerate(SUB):
                Xs = w.X[tt][list(S)]
                for a in range(4):
                    fc = np.delete(Xs, a, 0); D[tuple(np.round(np.sort(fc @ np.array([1, 1.37, 2.91])), 8))].append((tt, uu, fc))
        jm = 0; ne = 0
        for k, L in D.items():
            if len(L) == 2:
                p = np.array([.2, .5, .3]) @ L[0][2]; r = [w.eval(np.array([a]), np.array([b]), p[None]) for a, b, _ in L]
                v = [np.concatenate([(R[0][0] @ c[w.dof[a]])[None], np.einsum('mk,m->k', R[1][0], c[w.dof[a]])]) for R, (a, b, _) in zip(r, L)]; jm = max(jm, abs(v[0] - v[1]).max()); ne += 1
        h = 1e-5; e = np.array([h, 0, 0]); 
        fd = (w.eval(t, u, x + e)[1] - w.eval(t, u, x - e)[1]) / 2 / h
        print('bad', bad, 'faces', ne, 'jump of value and slope', jm, 'second slopes by differences', abs(fd - hN[:, :, 0]).max())
