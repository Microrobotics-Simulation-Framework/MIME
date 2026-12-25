"""Overlapping lattice cells with flat-topped weights (or quadratic splines), each with its own functions; least squares, V cycle."""
import numpy as np, scipy.linalg as sl
from numba import njit
from jets import mul
from geom import Quad
from form import Form, splines

MON = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
NP = {-1: 0, 0: 1, 1: 3, 2: 6}


def poly(P, c, h, d):
    x = (P[:, 0] - c[0]) / h; y = (P[:, 1] - c[1]) / h; o = np.ones(len(P)); z = 0 * o; k = 1 / h; q = k * k
    J = [[o, z, z, z, z, z], [x, k * o, z, z, z, z], [y, z, k * o, z, z, z], [x * x, 2 * x * k, z, q * o, z, z], [x * y, y * k, x * k, z, q * o, z], [y * y, z, 2 * y * k, z, z, q * o]]
    return np.array(J[:NP[d]]).transpose(1, 0, 2)


def flat1(t, i, h):
    """weights of the cells met by the half box i (t in 0..1 along it, half box side h / 2): list of (cell, value, slope, half second)."""
    if i % 2 == 0: return [(i // 2, np.ones_like(t), 0 * t, 0 * t)]
    H = h / 2; S = t * t * (3 - 2 * t); S1 = 6 * t * (1 - t) / H; S2 = (3 - 6 * t) / H ** 2
    return [((i - 1) // 2, 1 - S, -S1, -S2), ((i + 1) // 2, S, S1, S2)]


class Space:
    def __init__(s, sc, h, deg='2111', wt='F', norm=True):
        s.sc, s.h, s.wt = sc, h, wt; s.F = Form(sc, h, 2, norm=norm); d = [int(c) for c in deg]
        s.base = [d[0], d[1], d[1], d[2], d[3], d[3], d[2], d[3], d[3]] * len(s.F.set) if wt == 'F' else [0] * s.F.nf
        s.off = np.concatenate([[0], np.cumsum([NP[q] for q in s.base])]); s.nf = int(s.off[-1])
        s.nr = 3 * s.F.nb; s.nc = s.F.ns - 1; s.hq = h / 2 if wt == 'F' else h

    def nodes(s, i, j):
        f = (lambda k: [k // 2] if k % 2 == 0 else [(k - 1) // 2, (k + 1) // 2]) if s.wt == 'F' else (lambda k: [k - 1, k, k + 1])
        return [(a, b) for a in f(i) for b in f(j)]

    def center(s, n, l=0): return tuple((2 ** l * k + (2 ** l - 1) / 2 + .25) * s.h for k in n)

    def cols(s, P, i, j):
        """jets (6, columns, n): node functions in the order of nodes(i, j), then lifts of rigid motions and constants."""
        L, F = s.F.local(P)
        if s.wt == 'F':
            X = []; H = s.h / 2; wx = flat1(P[:, 0] / H - i, i, s.h); wy = flat1(P[:, 1] / H - j, j, s.h)
            for a, v, v1, v2 in wx:
                for b, u, u1, u2 in wy:
                    N = np.stack([v * u, v1 * u, v * u1, v2 * u, v1 * u1, v * u2]); Q = poly(P, s.center((a, b)), s.h, 2); NQ = mul(N[:, None], Q, 6)
                    X += [mul(NQ[:, :NP[d]], F[:, k:k + 1], 6) for k, d in enumerate(s.base) if d >= 0]
        else:
            N = splines(P, s.h, i, j); X = [mul(N[:, a:a + 1], F, 6) for a in range(9)]
        return np.concatenate(X + [L], 1)

    def shift(s, cf, cc, hf):
        """fine coefficients of the coarse polynomials."""
        A = np.zeros((s.nf, s.nf)); u = (cf[0] - cc[0]) / (2 * hf); v = (cf[1] - cc[1]) / (2 * hf)
        M = np.array([[1, u, v, u * u, u * v, v * v], [0, .5, 0, u, v / 2, 0], [0, 0, .5, 0, u / 2, v], [0, 0, 0, .25, 0, 0], [0, 0, 0, 0, .25, 0], [0, 0, 0, 0, 0, .25]])
        for k, d in enumerate(s.base): a, b = s.off[k], s.off[k + 1]; A[a:b, a:b] = M[:b - a, :b - a]
        return A

    def parents(s, n, l):
        if s.wt == 'F':
            p = (n[0] // 2, n[1] // 2); return [(p, s.shift(s.center(n, l), s.center(p, l + 1), s.h * 2 ** l))]
        f = lambda m: [((m + 1) // 2 - 1, .25), ((m + 1) // 2, .75)] if m % 2 else [(m // 2 - 1, .25), (m // 2, .75)]
        # node M has the four children 2M-1 .. 2M+2 with weights 1 3 3 1
        g = lambda m: [(M, w) for M in range(m // 2 - 2, m // 2 + 3) for q, w in ((2 * M - 1, .25), (2 * M, .75), (2 * M + 1, .75), (2 * M + 2, .25)) if q == m]
        return [((a, b), u * v * np.eye(s.nf)) for a, u in g(n[0]) for b, v in g(n[1])]

    def rows(s, n=8, alpha=0., old=None, small=0., **kw):
        """triangle of the weighted rows of every quadrature box: [(nodes, R)], columns nodes | constants | right sides.
        alpha: weight of the squared velocity; old: earlier velocities (2, n), each a further right side."""
        q = Quad(s.sc, s.hq, n, **kw); out = []; nr = s.nr; s.np = 0; s.nq = nr + len(old or []); area = {}
        for (i, j) in q.cells():
            P, w = q.cell(i, j)
            if not len(w): continue
            P, w = P[w > 0], w[w > 0]; R = None; s.np += len(w); nd = s.nodes(i, j)
            if small:
                for c in nd: area[c] = area.get(c, 0) + w.sum()
            for a in range(0, len(w), 3000):
                p = P[a:a + 3000]; r = np.sqrt(w[a:a + 3000]); C = s.cols(p, i, j); m = len(nd) * s.nf
                D = [2 * C[4] * r, (2 * C[5] - 2 * C[3]) * r]
                if alpha: be = np.sqrt(alpha); D += [C[2] * r * be, -C[1] * r * be]
                D = np.concatenate(D, 1).T
                D = [D[:, :m], D[:, m + nr + 1:], D[:, m:m + nr]]          # the wall's constant is left out: lifts sum to 1
                for o in old or []: u = o(p) * r * be; D.append(-np.concatenate([np.zeros(2 * len(p)), u[0], u[1]])[:, None])
                D = np.hstack(D); D = D if R is None else np.vstack([R, D]); R = np.linalg.qr(D, 'r') if len(D) > D.shape[1] else D
            out.append((nd, R))
        if small:                                                        # planted fault: cells less than this wet are left out
            bad = {c for c, a in area.items() if a < small * s.h ** 2}; new = []; f = s.nf
            for nd, R in out:
                k = [a for a, c in enumerate(nd) if c not in bad]
                if k: new.append(([nd[a] for a in k], np.hstack([R[:, a * f:(a + 1) * f] for a in k] + [R[:, len(nd) * f:]])))
                else: new.append(([], R[:, len(nd) * f:]))
            out = new
        return out


class Level:
    def __init__(s, sp, boxes, l, ridge, e1=1e-16, patch=2):
        f = s.f = sp.nf; nc, nq = sp.nc, sp.nq; s.nc = nc; ids = sorted({c for nd, _ in boxes for c in nd}); s.id = {c: k for k, c in enumerate(ids)}; s.ids = ids; n = s.n = len(ids)
        st = [[] for _ in ids]
        for nd, R in boxes:
            for a, c in enumerate(nd): st[s.id[c]].append(R[:, a * f:(a + 1) * f])
        s.T = np.zeros((n, f, f)); s.Ti = np.zeros((n, f, f)); s.sig = np.zeros((n, f))
        for k in range(n):
            A = np.vstack(st[k]); A = np.linalg.qr(A, 'r') if len(A) > f else A; d = np.sqrt((A * A).sum(0)); d[d == 0] = 1e300; _, g, V = np.linalg.svd(A / d, full_matrices=True)
            g = np.concatenate([g, np.zeros(f - len(g))]); q = np.sqrt(g * g + e1); s.T[k] = (V.T / q) / d[:, None]; s.Ti[k] = (q[:, None] * V) * np.where(d < 1e299, d, 0); s.sig[k] = g
        w = 1 if sp.wt == 'F' else 2; of = [(a, b) for a in range(-w, w + 1) for b in range(-w, w + 1)]; oi = {o: k for k, o in enumerate(of)}
        s.nb = np.array([[s.id.get((c[0] + a, c[1] + b), -1) for a, b in of] for c in ids]).reshape(n, -1); K = s.K = np.zeros((n, len(of), f, f)); C = s.C = np.zeros((n, f, nc)); s.Kc = np.zeros((nc, nc)); s.b = np.zeros((n, f, nq)); s.bc = np.zeros((nc, nq))
        s.W = []
        for nd, R in boxes:
            m = len(nd) * f; k = [s.id[c] for c in nd]; W = [R[:, a * f:(a + 1) * f] @ s.T[q] for a, q in enumerate(k)]; Rc = R[:, m:m + nc]; Rq = R[:, m + nc:]
            for a, p in enumerate(k):
                for b, q in enumerate(k):
                    K[p, oi[(nd[b][0] - nd[a][0], nd[b][1] - nd[a][1])]] += W[a].T @ W[b]
                C[p] += W[a].T @ Rc; s.b[p] += W[a].T @ Rq
            s.Kc += Rc.T @ Rc; s.bc += Rc.T @ Rq
            if l == 0: s.W.append((np.array(k, int), np.hstack(W) if W else np.zeros((len(R), 0)), Rc, Rq))
        z = oi[(0, 0)]; s.mid = z
        K[:, z] = (K[:, z] + K[:, z].transpose(0, 2, 1)) / 2
        for k in range(n): K[k, z] += e1 * s.T[k].T @ s.T[k] + ridge * np.eye(f)
        s.ridge, s.e1 = ridge, e1
        if patch:
            pt = set(); r = range(patch)
            for c in ids:
                for a in r:
                    for b in r:
                        t = tuple(s.id[q] for q in ((c[0] - a + x, c[1] - b + y) for x in r for y in r) if q in s.id); pt.add(t)
            sets = sorted(pt, key=lambda t: (-len(t), t)); keep = []; has = [set() for _ in ids]
            for t in sets:
                if set.intersection(*[has[q] for q in t]): continue
                for q in t: has[q].add(len(keep))
                keep.append(t)
            keep.sort(key=lambda t: min(ids[q] for q in t)); M = patch ** 2; s.pt = np.full((len(keep), M), -1); s.pi = np.zeros((len(keep), M * f, M * f))
            for p, t in enumerate(keep):
                s.pt[p, :len(t)] = t; A = s.dense(t); m = len(A); L = sl.cho_factor(A + 1e-15 * np.eye(m), lower=True); q = sl.cho_solve(L, np.eye(m)); s.pi[p, :m, :m] = (q + q.T) / 2

    def dense(s, t):
        f = s.f; A = np.zeros((len(t) * f,) * 2)
        for a, p in enumerate(t):
            for b, q in enumerate(t):
                w = np.flatnonzero(s.nb[p] == q)
                if len(w): A[a * f:a * f + f, b * f:b * f + f] = s.K[p, w[0]]
        return A

    def full(s):
        N = s.n * s.f; A = np.zeros((N + s.nc,) * 2)
        for p in range(s.n):
            for k, q in enumerate(s.nb[p]):
                if q >= 0: A[p * s.f:(p + 1) * s.f, q * s.f:(q + 1) * s.f] = s.K[p, k]
        A[:N, N:] = s.C.reshape(N, -1); A[N:, :N] = A[:N, N:].T; A[N:, N:] = s.Kc; return (A + A.T) / 2


@njit(cache=True)
def amul(K, nb, x, y):
    n, m, f, _ = K.shape
    for p in range(n):
        y[p] = 0
        for k in range(m):
            q = nb[p, k]
            if q >= 0: y[p] += K[p, k] @ x[q]


@njit(cache=True)
def sweep(K, nb, pt, pi, b, x, back):
    n, m, f, _ = K.shape; M = pt.shape[1]; r = np.zeros(M * f)
    for pp in range(len(pt)):
        p = len(pt) - 1 - pp if back else pp; r[:] = 0
        for a in range(M):
            i = pt[p, a]
            if i < 0: continue
            v = b[i].copy()
            for k in range(m):
                q = nb[i, k]
                if q >= 0: v -= K[i, k] @ x[q]
            r[a * f:a * f + f] = v
        d = pi[p] @ r
        for a in range(M):
            i = pt[p, a]
            if i >= 0: x[i] += d[a * f:a * f + f]


class Cycle:
    def __init__(s, sp, boxes, nl, ridge=1e-10, patch=2, e1=1e-16):
        s.sp = sp; s.L = []; s.P = []
        for l in range(nl):
            last = l == nl - 1; A = Level(sp, boxes, l, ridge, e1, 0 if last else patch); s.L.append(A)
            if last: break
            G = {}; par = {c: sp.parents(c, l) for c in A.ids}
            for nd, R in boxes:
                key = tuple(sorted({p for c in nd for p, _ in par[c]})); m = len(nd) * sp.nf; X = np.zeros((len(R), len(key) * sp.nf + R.shape[1] - m)); X[:, len(key) * sp.nf:] = R[:, m:]
                for a, c in enumerate(nd):
                    for p, Q in par[c]: k = key.index(p) * sp.nf; X[:, k:k + sp.nf] += R[:, a * sp.nf:(a + 1) * sp.nf] @ Q
                G.setdefault(key, []).append(X)
            boxes = []
            for key, X in G.items(): X = np.vstack(X); boxes.append((list(key), np.linalg.qr(X, 'r') if len(X) > X.shape[1] else X))
            s.P.append(par)
        for l, par in enumerate(s.P):                        # transfer between the independent functions of two levels
            A, B = s.L[l], s.L[l + 1]; m = max(len(v) for v in par.values()); to = np.full((A.n, m), -1); Q = np.zeros((A.n, m, A.f, A.f))
            for c, v in par.items():
                for k, (p, q) in enumerate(v): i = A.id[c]; to[i, k] = B.id[p]; Q[i, k] = A.Ti[i] @ q @ B.T[B.id[p]]
            s.P[l] = (to, Q)
        A = s.L[-1].full(); s.d0 = 1 / np.sqrt(np.diag(A)); s.fac = sl.cho_factor(s.d0[:, None] * A * s.d0 + 1e-15 * np.eye(len(A)), lower=True)

    def mat(s, l, x, c):
        A = s.L[l]; y = np.empty_like(x); amul(A.K, A.nb, x, y); return y + A.C @ c, np.einsum('kfc,kf->c', A.C, x) + A.Kc @ c

    def vc(s, l, b, bc):
        A = s.L[l]
        if l == len(s.L) - 1:
            z = s.d0 * sl.cho_solve(s.fac, s.d0 * np.concatenate([b.ravel(), bc]), check_finite=False); return z[:A.n * A.f].reshape(A.n, A.f), z[A.n * A.f:]
        x = np.zeros_like(b); sweep(A.K, A.nb, A.pt, A.pi, b, x, False); c = np.zeros(A.nc); y, yc = s.mat(l, x, c); to, Q = s.P[l]; r = np.zeros((s.L[l + 1].n, A.f)); e = np.einsum('nkab,na->nkb', Q, b - y)
        for k in range(to.shape[1]): m = to[:, k] >= 0; np.add.at(r, to[m, k], e[m, k])
        z, c = s.vc(l + 1, r, bc - yc)
        for k in range(to.shape[1]): m = to[:, k] >= 0; x[m] += np.einsum('nab,nb->na', Q[m, k], z[to[m, k]])
        sweep(A.K, A.nb, A.pt, A.pi, b - A.C @ c, x, True); return x, c

    def resid(s, x, c, q):
        """residual through the box triangles."""
        A = s.L[0]; r = -A.ridge * x; rc = np.zeros(A.nc)
        for k in range(A.n): r[k] -= A.e1 * (A.T[k].T @ (A.T[k] @ x[k]))
        for k, W, Rc, Rq in A.W: v = W @ x[k].ravel() + Rc @ c + Rq @ q; np.add.at(r, k, -(W.T @ v).reshape(-1, A.f)); rc -= Rc.T @ v
        return r, rc

    def energy(s, X, Y):
        """matrix of energies of the whole fields; each column a field: x, c, q."""
        E = 0
        for k, W, Rc, Rq in s.L[0].W: V = np.stack([W @ x[k].ravel() + Rc @ c + Rq @ q for x, c, q in X], 1); E = E + V.T @ V
        return E

    def pcg(s, q, steps=60, tol=0., x0=None, keep=True, prec=None):
        A = s.L[0]; x, c = (np.zeros((A.n, A.f)), np.zeros(A.nc)) if x0 is None else (x0[0].copy(), x0[1].copy()); r, rc = s.resid(x, c, q); H = [(x.copy(), c.copy())]; prec = prec or (lambda a, b: s.vc(0, a, b)); z, zc = prec(r, rc); p, pc = z.copy(), zc.copy(); g = (r * z).sum() + rc @ zc; s.res = [np.sqrt(abs(g))]
        for _ in range(steps):
            y, yc = s.mat(0, p, pc); de = (p * y).sum() + pc @ yc
            if not de > 0 or not g > 0: break
            a = g / de; x = x + a * p; c = c + a * pc; r = r - a * y; rc = rc - a * yc; z, zc = prec(r, rc); g1 = (r * z).sum() + rc @ zc; s.res.append(np.sqrt(abs(g1)))
            if keep: H.append((x, c))
            if s.res[-1] <= tol * s.res[0]: break
            p = z + g1 / g * p; pc = zc + g1 / g * pc; g = g1
        return H if keep else [(x, c)]

    def norm(s, x, c):
        """energy norm of a difference, through the triangles."""
        A = s.L[0]; e = A.ridge * (x * x).sum() + A.e1 * (np.einsum('kab,kb->ka', A.T, x) ** 2).sum()
        for k, W, Rc, Rq in A.W: v = W @ x[k].ravel() + Rc @ c; e += v @ v
        return np.sqrt(e)

    def exact(s, q, sweeps=6):
        """dense factor with refinement when small, else the cycle run on with restarts."""
        A = s.L[0]; N = A.n * A.f
        if N < 7000:
            if not hasattr(s, 'fd'):
                M = A.full(); s.dd = 1 / np.sqrt(np.diag(M)); M = s.dd[:, None] * M * s.dd; rr = 1e-15
                while True:
                    try: s.fd = sl.cho_factor(M + rr * np.eye(len(M)), lower=True, check_finite=False); break
                    except sl.LinAlgError: rr *= 10
            x, c = np.zeros((A.n, A.f)), np.zeros(A.nc); s.last = []
            for _ in range(sweeps):
                r, rc = s.resid(x, c, q); z = s.dd * sl.cho_solve(s.fd, s.dd * np.concatenate([r.ravel(), rc])); u, v = z[:N].reshape(x.shape), z[N:]; x = x + u; c = c + v; s.last.append(s.norm(u, v))
            return x, c
        x0 = None; s.last = []
        for _ in range(3): y = s.pcg(q, 60, 1e-12, x0, keep=False)[-1]; s.last.append(s.norm(y[0] - (x0[0] if x0 else 0), y[1] - (x0[1] if x0 else 0))); x0 = y
        return x0
