"""Weighted vector-potential sets in a box room (2-D section or 3-D): own small model of solver steps."""
import numpy as np, itertools, sys, json, time
import scipy.sparse as sp

# ---------- jets: value, gradient, Hessian on N points in d dimensions ----------
def J(v, g, H): return (v, g, H)
def jmul(a, b):
    v = a[0] * b[0]; g = a[0][:, None] * b[1] + b[0][:, None] * a[1]
    c = a[1][:, :, None] * b[1][:, None, :]
    return v, g, a[0][:, None, None] * b[2] + b[0][:, None, None] * a[2] + c + c.transpose(0, 2, 1)
def jfun(a, f0, f1, f2):
    return f0, f1[:, None] * a[1], f1[:, None, None] * a[2] + f2[:, None, None] * a[1][:, :, None] * a[1][:, None, :]
def jinv(a): v = 1 / a[0]; return jfun(a, v, -v**2, 2 * v**3)
def jadd(*L): return tuple(sum(t[i] for t in L) for i in range(3))
def coord(X, k, s=1., c=0.):
    N, d = X.shape; g = np.zeros((N, d)); g[:, k] = s; return s * X[:, k] + c, g, np.zeros((N, d, d))

def bump(t):  # flat to 1/4, quintic fall to 3/4; value, slope, second slope
    s = np.sign(t); q = np.clip((abs(t) - .25) * 2, 0, 1)
    return 1 - q**3 * (10 - 15 * q + 6 * q * q), -30 * q**2 * (1 - q)**2 * 2 * s, -(60 * q - 180 * q**2 + 120 * q**3) * 4

def bsp(t, p):  # centred uniform spline of degree p at t (its support is p + 1 wide): value, slope, second slope
    from math import comb, factorial
    out = []
    for der in range(3):
        v = np.zeros_like(t)
        if der <= p:
            for j in range(p + 2):
                y = t + (p + 1) / 2 - j; e = p - der
                v += (-1)**j * comb(p + 1, j) * np.where(y > 0, np.maximum(y, 0)**e if e else 1., 0) / factorial(e)
        out.append(v)
    return out

class Room:
    """box room [o, o + n]^d in cells; plate = None or (lo, hi) in cells from the room's corner; wall = harmonic, product"""
    def __init__(s, d, n, o=.137, plate=None, wall='harm', ang=0.):
        s.ang = np.deg2rad(ang)  # the room turned against the lattice about its centre, in the first two directions
        s.d, s.n, s.o, s.wall = d, n, np.full(d, o) if np.isscalar(o) else np.array(o), wall
        s.plate = None if plate is None else (np.array(plate[0]) + s.o, np.array(plate[1]) + s.o)
    def dist(s, X):
        d = s.d; D = []
        if s.ang:
            c, q = np.cos(s.ang), np.sin(s.ang); Y = X[:, :2] - s.o[:2] - s.n / 2
            for ax in ((c, q), (-q, c)):
                for sg in (1., -1.):
                    g = np.zeros((len(X), d)); g[:, 0] = sg * ax[0]; g[:, 1] = sg * ax[1]; D.append((s.n / 2 + sg * (Y @ np.array(ax)), g, np.zeros((len(X), d, d))))
        for k in range(2 if s.ang else 0, d): D += [coord(X, k, 1., -s.o[k]), coord(X, k, -1., s.o[k] + s.n)]
        B = None
        if s.plate is not None:  # distance outside a box
            lo, hi = s.plate; c = X.mean(0); parts = []
            for k in range(d):
                if c[k] < lo[k]: parts.append(coord(X, k, -1., lo[k]))
                elif c[k] > hi[k]: parts.append(coord(X, k, 1., -hi[k]))
            if len(parts) == 1: B = parts[0]
            else:
                q = jadd(*[jmul(p, p) for p in parts]); r = np.sqrt(q[0]); B = jfun(q, r, .5 / r, -.25 / r**3)
        return D, B
    def W(s, X):
        D, B = s.dist(X)
        if s.wall == 'none': N, d = X.shape; return (np.ones(N), np.zeros((N, d)), np.zeros((N, d, d)))
        if s.wall == 'prod' and B is None:
            w = None
            for a, b in zip(D[::2], D[1::2]):
                q = jinv(jadd(jinv(a), jinv(b))); w = q if w is None else jmul(w, q)
            return jfun(w, w[0] / s.n**(s.d - 1), w[0] * 0 + 1 / s.n**(s.d - 1), 0 * w[0])
        return jinv(jadd(*[jinv(q) for q in D + ([B] if B is not None else [])]))
    def H(s, X):  # 1 on the plate, 0 on the outer wall, slope zero on both
        D, B = s.dist(X); t = jinv(B); u = jadd(*[jinv(q) for q in D]); h = jmul(t, jinv(jadd(t, u))); v = h[0]
        return jfun(h, v * v * (3 - 2 * v), 6 * v * (1 - v), 6 - 12 * v)

def boxes(R, half, m):
    """boxes on which every function is smooth, with Gauss points"""
    if R.ang: yield from turned(R, half, m); return
    G, wg = np.polynomial.legendre.leggauss(m); G = (G + 1) / 2; wg = wg / 2; ax = []
    for k in range(R.d):
        a, b = R.o[k], R.o[k] + R.n; br = np.arange(np.floor(a) - 1, np.ceil(b) + 2)
        br = np.r_[br - .25, br + .25] if half == 'F' else (np.r_[br, br + .5] if half == 'B' else br)
        ext = [a, b] + ([] if R.plate is None else [R.plate[0][k], R.plate[1][k]])
        br = np.unique(np.r_[br[(br > a) & (br < b)], ext]); br = br[np.r_[True, np.diff(br) > 1e-9]]; ax.append(br)
    for I in itertools.product(*[range(len(b) - 1) for b in ax]):
        lo = np.array([ax[k][i] for k, i in enumerate(I)]); hi = np.array([ax[k][i + 1] for k, i in enumerate(I)]); c = (lo + hi) / 2
        if R.plate is not None and np.all((c > R.plate[0]) & (c < R.plate[1])): continue
        X = np.stack(np.meshgrid(*[lo[k] + (hi[k] - lo[k]) * G for k in range(R.d)], indexing='ij'), -1).reshape(-1, R.d)
        w = wg
        for _ in range(R.d - 1): w = np.multiply.outer(w, wg)
        yield X, w.ravel() * np.prod(hi - lo), c

def turned(R, half, m):
    """pieces of lattice cells inside the turned room: polygons cut in triangles, times intervals in 3-D"""
    G, wg = np.polynomial.legendre.leggauss(m); G = (G + 1) / 2; wg = wg / 2; U, V = np.meshgrid(G, G, indexing='ij'); W = np.outer(wg, wg) * (1 - U)
    c, q = np.cos(R.ang), np.sin(R.ang); mid = R.o[:2] + R.n / 2; r = R.n * .75 + 2; hp = [(np.array(a) * sg, sg * (np.array(a) @ mid) + R.n / 2) for a in ((c, q), (-q, c)) for sg in (1, -1)]
    def br(a, b): z = np.arange(np.floor(a) - 1, np.ceil(b) + 2); return np.unique(np.r_[z - .25, z + .25] if half == 'F' else z)
    zs = [(np.zeros((1, 0)), np.ones(1), np.zeros(0))]
    if R.d == 3:
        a, b = R.o[2], R.o[2] + R.n; z = br(a, b); z = np.unique(np.r_[a, z[(z > a) & (z < b)], b]); zs = [((l + (h - l) * G)[:, None], (h - l) * wg, np.array([(l + h) / 2])) for l, h in zip(z[:-1], z[1:]) if h - l > 1e-9]
    bx = br(mid[0] - r, mid[0] + r); by = br(mid[1] - r, mid[1] + r)
    for x0, x1 in zip(bx[:-1], bx[1:]):
        for y0, y1 in zip(by[:-1], by[1:]):
            P = [np.array(t) for t in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            for a, b in hp:
                Q = []
                for i in range(len(P)):
                    p, t = P[i - 1], P[i]; dp, dt = b - a @ p, b - a @ t
                    if (dp >= 0) != (dt >= 0): Q.append(p + (t - p) * dp / (dp - dt))
                    if dt >= 0: Q.append(t)
                P = Q
                if not P: break
            if len(P) < 3: continue
            X = []; w = []
            for i in range(1, len(P) - 1):
                e, f = P[i] - P[0], P[i + 1] - P[0]; det = e[0] * f[1] - e[1] * f[0]
                if det < 1e-13: continue
                X.append(P[0] + U.ravel()[:, None] * e + ((1 - U) * V).ravel()[:, None] * f); w.append(W.ravel() * det)
            if not X: continue
            X = np.concatenate(X); w = np.concatenate(w); cc = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            for zz, wz, cz in zs:
                if R.d == 2: yield X, w, cc
                else: yield np.c_[np.repeat(X, len(wz), 0), np.tile(zz, (len(X), 1))], np.outer(w, wz).ravel(), np.r_[cc, cz]

def polys(d, p): return [e for e in itertools.product(range(p + 1), repeat=d) if sum(e) <= p]

def scal(X, c, kind, p, d):
    """scalar functions alive on a box: list of (cell, exponent, one-direction tables)"""
    if kind == 'F':
        cs = [[i for i in range(int(np.floor(c[k] - .75)), int(np.ceil(c[k] + .75)) + 1) if abs(c[k] - i) < .75] for k in range(d)]
        tab = {}
        for k in range(d):
            for i in cs[k]:
                t = X[:, k] - i; b = bump(t)
                for a in range(p + 1):
                    q0 = t**a; q1 = a * t**max(a - 1, 0); q2 = a * (a - 1) * t**max(a - 2, 0)
                    tab[k, i, a] = (b[0] * q0, b[1] * q0 + b[0] * q1, b[2] * q0 + 2 * b[1] * q1 + b[0] * q2)
        for C in itertools.product(*cs):
            for e in polys(d, p): yield C, e, [tab[k, C[k], e[k]] for k in range(d)]
    else:  # splines of degree p, one a cell
        cs = [[i for i in range(int(np.floor(c[k] - p)), int(np.ceil(c[k] + p)) + 1) if abs(c[k] - i) < (p + 1) / 2] for k in range(d)]
        tab = {(k, i): bsp(X[:, k] - i, p) for k in range(d) for i in cs[k]}
        for C in itertools.product(*cs): yield C, (0,) * d, [tab[k, C[k]] for k in range(d)]

def tens(T):
    d = len(T); N = len(T[0][0]); v = np.ones(N); g = np.ones((N, d)); H = np.ones((N, d, d))
    for k in range(d):
        v = v * T[k][0]
        for i in range(d):
            g[:, i] *= T[k][int(i == k)]
            for j in range(d): H[:, i, j] *= T[k][int(i == k) + int(j == k)]
    return v, g, H

def rowsA(f, k, d):
    """curl of the flow of the potential f e_k (d = 3), or gradient of the axial flow (d = 2); and the flow"""
    v, g, H = f
    if d == 2:
        q = 1 - k; s = -1. if k == 0 else 1.
        return s * H[:, q, :], s * g[:, q:q + 1]
    r = H[:, k, :].copy(); r[:, k] -= np.trace(H, axis1=1, axis2=2)
    u = np.zeros_like(g); a, b = (k + 1) % 3, (k + 2) % 3; u[:, a] = g[:, b]; u[:, b] = -g[:, a]
    return r, u

class Set:
    def __init__(s): s.ix = {}
    def __call__(s, key): return s.ix.setdefault(key, len(s.ix))

def loads(d, n, o):
    """five smooth forces, none constant (a constant force makes no flow in a closed room)"""
    rng = np.random.default_rng(5); out = []
    for q in range(5):
        a = rng.normal(size=(1 if d == 2 else 3, d)); ph = rng.uniform(0, 6, 1 if d == 2 else 3); s = [1., 2., 3., 4., 6.][q]
        out.append(lambda X, a=a, ph=ph, s=s: np.stack([np.sin(s * (X - o) @ a[c] / n * 1.5 + ph[c]) for c in range(len(ph))], 1))
    return out

def build(R, kind='F', p=2, m=5, film=False, q_scal=None, sc=None):
    """per box: function numbers and rows (compressed); loads; with sc: moments for copies of scalar gradients"""
    S = Set(); B = []; d = R.d; Fl = loads(d, R.n, R.o); rhs = {}; SQ = Set(); Mm = {}; Mt = {}
    for X, w, c in boxes(R, kind, m):
        sw = np.sqrt(w)[:, None]; W = R.W(X); W2 = jmul(W, W); ids = []; cols = []; ux = []; lv = []
        for C, e, T in scal(X, c, kind, p, d):
            b = tens(T); f = jmul(W2, b); lv.append((C, e, b))
            for k in range(d):
                r, u = rowsA(f, k, d); ids.append(S((k, C, e))); cols.append((r * sw).ravel()); ux.append(u)
        if film and R.plate is not None:
            H = R.H(X)
            for C, e, T in scal(X[:, :d - 1], c[:d - 1], kind, p + 1, d - 1):
                b = tens(T); N = len(X); g = np.zeros((N, d)); g[:, :-1] = b[1]; HH = np.zeros((N, d, d)); HH[:, :-1, :-1] = b[2]
                r, u = grad_rows((b[0], g, HH), H, d); ids.append(S(('p', C, e))); cols.append((r * sw).ravel()); ux.append(u)
        A = np.array(cols).T; ids = np.array(ids); ux = np.array(ux)
        F = np.stack([(w[:, None] * fl(X)) for fl in Fl]); L = np.einsum('inc,lnc->il', ux, F)
        for i, l in zip(ids, L): rhs[i] = rhs.get(i, 0) + l
        if A.shape[0] > A.shape[1]: A = np.linalg.qr(A, 'r')
        B.append((ids, A))
        if sc is not None:  # best cell-wise copy of grad(W^3 q)/W^2 = 3 q grad W + W grad q
            cellsT = {}
            for C, e, b in lv: cellsT.setdefault(C, []).append((e, b))
            Q = [(SQ((C, e)), tens(T)) for C, e, T in scal(X, c, kind, sc, d)]
            G = np.stack([(3 * q[0][:, None] * W[1] + W[0][:, None] * q[1]) for _, q in Q])  # nq, N, d
            for C, L_ in cellsT.items():
                P = np.stack([np.prod((X - np.array(C))**np.array(e), 1) for e, _ in L_])
                Mm[C] = Mm.get(C, 0) + (P * w) @ P.T
                mt = np.einsum('aN,N,qNk->qak', P, w, G); t = Mt.setdefault(C, {})
                for (i, _), z in zip(Q, mt): t[i] = t.get(i, 0) + z
    n = len(S.ix); f = np.array([rhs[i] for i in range(n)])
    out = dict(S=S, B=B, n=n, f=f, R=R, kind=kind, p=p)
    if sc is not None:
        I, Jc, V = [], [], []; P = polys(d, p)
        for C, t in Mt.items():
            Mi = np.linalg.pinv(Mm[C], rcond=1e-11)
            for i, z in t.items():
                co = Mi @ z
                for a, e in enumerate(P):
                    for k in range(d): I.append(S.ix[(k, C, e)]); Jc.append(i); V.append(co[a, k])
        out['T'] = sp.csr_matrix((V, (I, Jc)), shape=(n, len(SQ.ix))); out['SQ'] = SQ
    return out

def grad_rows(b, H, d):
    """rows of the potential -b grad H (its flow is grad H x grad b)"""
    if d == 2:  # flow = -(b_x H_y - b_y H_x)
        u = -(b[1][:, 0] * H[1][:, 1] - b[1][:, 1] * H[1][:, 0]); r = np.zeros((len(u), 2))
        for i in range(2): r[:, i] = -(b[2][:, 0, i] * H[1][:, 1] + b[1][:, 0] * H[2][:, 1, i] - b[2][:, 1, i] * H[1][:, 0] - b[1][:, 1] * H[2][:, 0, i])
        return r, u[:, None]
    u = np.cross(H[1], b[1]); th, tb = np.trace(H[2], axis1=1, axis2=2), np.trace(b[2], axis1=1, axis2=2)
    r = H[1] * tb[:, None] - b[1] * th[:, None] + np.einsum('nij,nj->ni', H[2], b[1]) - np.einsum('nij,nj->ni', b[2], H[1])  # curl(H' x b')
    return r, u

def rowmat(M):
    I, Jc, V = [], [], []; k = 0
    for ids, A in M['B']:
        r, c = np.indices(A.shape); I.append((r + k).ravel()); Jc.append(ids[c].ravel()); V.append(A.ravel()); k += A.shape[0]
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(Jc))), shape=(k, M['n']))

def factor(A, cut=1e-7):
    """F with F F' = pseudo-inverse of A'A"""
    s = np.linalg.norm(A, axis=0); s[s == 0] = 1; Q = A / s
    if Q.shape[0] > Q.shape[1]: Q = np.linalg.qr(Q, 'r')
    U, e, V = np.linalg.svd(Q, full_matrices=False); r = e > cut * e[0]; return V[r].T / s[:, None] / e[r]
