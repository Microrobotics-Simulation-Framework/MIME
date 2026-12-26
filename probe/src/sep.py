"""Multilevel solve of a weighted curl problem on a layered box (periodic in x and y). Numbers only."""
import sys, json, time
import numpy as np, scipy.sparse as sp
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss

def bs(p, i, x, d=0):                    # cardinal B-spline of degree p, support [i, i+p+1]
    if p < d: return 0 * x
    b = BSpline.basis_element(np.arange(p + 2.) , extrapolate=False)
    f = b.derivative(d) if d else b
    return np.nan_to_num(f(x - i))

class Zdir:                              # z functions: spline(degree) * profile, on a lattice shifted by rho cells
    def __init__(s, n, rho, kind, p, D):
        h = 1. / n; s.h = h; lo = -rho * h
        ks = np.unique(np.concatenate([lo + h * np.arange(0, n + 2), [0., 1., D*h, 1 - D*h, .5]]))
        ks = ks[(ks >= 0) & (ks <= 1)]
        g, w = leggauss(p + 6); a, b = ks[:-1], ks[1:]
        s.z = (((a + b) / 2)[:, None] + ((b - a) / 2)[:, None] * g).ravel(); s.w = (((b - a) / 2)[:, None] * w).ravel()
        s.x = (s.z - lo) / h; s.n = n; s.kind = kind; s.D = D * h
        z = s.z; t0 = z / s.D; t1 = (1 - z) / s.D
        def prof(f, tail):
            out = []
            for d in range(4):
                c0 = np.polynomial.Polynomial(f).deriv(d) if d else np.polynomial.Polynomial(f)
                v = np.full_like(z, tail if d == 0 else 0.)
                v = np.where(t0 < 1, c0(t0) / s.D**d, v); v = np.where(t1 < 1, (-1)**d * c0(t1) / s.D**d, v)
                out.append(v)
            return out
        if kind == 'sharp': s.P = {'c': prof([0, 0, 3, -2], 1.), 'g': prof([0, 0, 1, -2, 1], 0.)}
        if kind == 'sharp':              # chi times (1 - share of the wall normal), a quotient of polynomials in t
            Po = np.polynomial.Polynomial; N = Po([0, 0, 0, 0, 1]) * Po([3, -2])**3; Q = 36 * Po([1, -1])**2 + (Po([0, 1]) * Po([3, -2]))**2
            n1 = N.deriv() * Q - N * Q.deriv(); n2 = n1.deriv() * Q - 2 * n1 * Q.deriv(); out = []
            for d, (a, b) in enumerate(((N, Q), (n1, Q**2), (n2, Q**3))):
                f = lambda t: a(t) / b(t); v = np.full_like(z, 1. if d == 0 else 0.)
                v = np.where(t0 < 1, f(t0) / s.D**d, v); out.append(np.where(t1 < 1, (-1)**d * f(t1) / s.D**d, v))
            s.P['n'] = out + [0 * z]
        if kind == 'smooth':
            q = np.polynomial.Polynomial([0, 4, -4])**2
            s.P = {'c': [(q.deriv(d) if d else q)(z) for d in range(4)]}
        if kind == 'none': s.P = {'c': [np.ones_like(z)] + [0 * z] * 3}
    def fun(s, deg, prf, m, d, idx):     # d-th z derivative of spline(deg) * (m-th derivative of profile)
        P = s.P[prf]; o = 0; c = [1, d, d*(d-1)//2]
        for j in range(d + 1):
            sj = np.array([bs(deg, i, s.x, j) for i in idx]) / s.h**j
            o = o + c[j] * sj * P[m + d - j]
        return o

def per(n, d1, a, d2, b):                # periodic 1-D Gram: int D^a B_d1,i  D^b B_d2,j
    g, w = leggauss(6); x = (np.arange(n)[:, None] + (g + 1) / 2).ravel(); w = np.tile(w / 2, n) / n
    def T(dg, k):
        M = np.zeros((n, len(x)))
        for i in range(n):
            for sft in range(-2 * n, 2 * n + 1, n): M[i] += bs(dg, i + sft, x, k) * n**k
        return M
    A = T(d1, a) * w; B = T(d2, b); M = A @ B.T; M[abs(M) < 1e-13 * abs(M).max()] = 0
    return sp.csr_matrix(M)

class Space:
    mxy = 2; mz = 2
    """blocks: (component, degx, degy, degz, profile, profile derivative m)"""
    def __init__(s, n, rho, arm, p, D):
        s.n = n; s.arm = arm; s.p = p
        kind = {'S': 'smooth', 'Sq': 'smooth', 'L': 'none'}.get(arm, 'sharp')
        if arm == 'L': rho = 0.
        s.Z = Zdir(n, rho, kind, p, D); m = p - 1
        ed = [(0, m, p, p), (1, p, m, p), (2, p, p, m)] if arm != 'U' else [(0, p, p, p), (1, p, p, p), (2, p, p, p)]
        s.B = [e + ('c', 0) for e in ed]
        if arm in ('P', 'Pq'): s.B[2] = s.B[2][:4] + ('n', 0)
        if arm in ('E', 'E2', 'Sq', 'Pq'): s.B.append((2, p, p, p, 'c', 1))
        if arm == 'E2': s.B += [e + ('g', 0) for e in ed] + [(2, p, p, p, 'g', 1)]
        s.idx = []
        for (c, dx, dy, dz, pr, mm) in s.B:
            if arm == 'L': idx = np.arange(2 if dz == p else 1, n - dz - (2 if dz == p else 1) + 0) if False else np.arange(0, n - dz)
            else: idx = np.arange(-dz, n + 2)
            v = s.Z.fun(dz, pr, mm, 0, idx); keep = (v**2 @ s.Z.w) > 1e-26
            s.idx.append(idx[keep])
        s.size = [n * n * len(i) for i in s.idx]; s.off = np.concatenate([[0], np.cumsum(s.size)])
    # curl component i of a block living in component c:  sign * d_axis
    def matrix(s):
        n = s.n; N = len(s.B); cache = {}; zc = {}
        def G(d1, a, d2, b):
            k = (d1, a, d2, b)
            if k not in cache: cache[k] = per(n, *k)
            return cache[k]
        def F(bi, d):
            if (bi, d) not in zc:
                b = s.B[bi]; zc[bi, d] = s.Z.fun(b[3], b[4], b[5], d, s.idx[bi])
            return zc[bi, d]
        rows = [[None] * N for _ in range(N)]
        def curl(c): return [((c + 1) % 3, 1, (c + 2) % 3), ((c + 2) % 3, -1, (c + 1) % 3)]   # (u comp, sign, derivative axis)
        for i in range(N):
            for j in range(i, N):
                M = 0; bi, bj = s.B[i], s.B[j]
                for (ui, si, ai) in curl(bi[0]):
                    for (uj, sj, aj) in curl(bj[0]):
                        if ui != uj: continue
                        for k in range(3):
                            di = [0, 0, 0]; di[ai] += 1; di[k] += 1
                            dj = [0, 0, 0]; dj[aj] += 1; dj[k] += 1
                            Zm = (F(i, di[2]) * s.Z.w) @ F(j, dj[2]).T
                            M = M + si * sj * sp.kron(G(bi[1], di[0], bj[1], dj[0]), sp.kron(G(bi[2], di[1], bj[2], dj[1]), sp.csr_matrix(Zm)))
                rows[i][j] = sp.csr_matrix(M); rows[j][i] = rows[i][j].T.tocsr()
        return sp.bmat(rows).tocsr()
    def patches(s):
        """for each lattice node: the functions of every block within a 2x2x2 node window (edge functions touching it included)"""
        n = s.n; p = s.p; out = []; zr = np.arange(-p - 1, n + 2)
        for k in zr:
            loc = []
            for b, (c, dx, dy, dz, pr, m) in enumerate(s.B):
                w = lambda d, m=s.mxy: np.arange(0, m) if d == p else np.arange(0, m + 1)   # derivative of node spline i uses edges i, i+1
                iz = np.nonzero(np.isin(s.idx[b], k + w(dz, s.mz)))[0]
                if len(iz): loc.append((b, w(dx), w(dy), iz))
            if not loc: continue
            i0, j0 = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); i0 = i0.ravel(); j0 = j0.ravel(); cols = []
            for b, wx, wy, iz in loc:
                for a in np.unique(wx % n):
                    for e in np.unique(wy % n):
                        for q in iz: cols.append(s.off[b] + (((i0 + a) % n) * n + (j0 + e) % n) * len(s.idx[b]) + q)
            out.append(np.array(cols).T)
        return out

def two(p):                               # B_p(x) = sum_k c_k B_p(2x - k)
    from math import comb
    return np.array([comb(p + 1, k) for k in range(p + 2)]) / 2.**p

def transfer(F, C):                       # splines nested; the FINE weight is kept, only the coefficients are coarse
    n = F.n; N = C.n; mats = []
    def T1(dg):
        M = sp.lil_matrix((n, N)); c = two(dg)
        for i in range(N):
            for k, v in enumerate(c): M[(2 * i + k) % n, i] += v
        return M.tocsr()
    for b, B in enumerate(F.B):
        fi = {v: k for k, v in enumerate(F.idx[b])}; ci = C.zidx[b]; c = two(B[3]); M = sp.lil_matrix((len(fi), len(ci)))
        for j, i in enumerate(ci):
            for k, v in enumerate(c):
                if 2 * i + k in fi: M[fi[2 * i + k], j] += v
        mats.append(sp.kron(T1(B[1]), sp.kron(T1(B[2]), M.tocsr())))
    return sp.block_diag(mats).tocsr()

class Coarse(Space):
    def __init__(s, F):
        s.n = F.n // 2; s.p = F.p; s.B = F.B; s.arm = F.arm; s.zidx = []
        for b, B in enumerate(F.B):
            fs = set(F.idx[b]); lo, hi = min(fs), max(fs); d = B[3]
            c = [i for i in range((lo - d - 1) // 2 - 1, hi // 2 + 2) if any(2 * i + k in fs for k in range(d + 2))]
            if F.arm == 'L': c = [i for i in c if all(2 * i + k in fs for k in range(d + 2))]
            s.zidx.append(np.array(c, int))
        s.idx = s.zidx; s.size = [s.n**2 * len(i) for i in s.idx]; s.off = np.concatenate([[0], np.cumsum(s.size)])

class Smooth:
    def __init__(s, K, pats, cut=1e-9):
        s.g = []; dg = K.diagonal(); s.nz = 0
        for P in pats:
            m = P.shape[1]
            # x,y translation invariance: one block serves the whole layer
            A = K[P[0]][:, P[0]].toarray(); d = np.sqrt(np.maximum(np.diag(A), 1e-300)); A = A / np.outer(d, d)
            w, V = np.linalg.eigh(A); k = w > cut * w[-1]; I = (V[:, k] / w[k]) @ V[:, k].T / np.outer(d, d)
            s.g.append((P, I)); s.nz += m * m * len(P)
        s.N = K.shape[0]
    def __call__(s, r):
        o = np.zeros(s.N)
        for P, I in s.g: np.add.at(o, P.ravel(), (r[P] @ I).ravel())
        return o

class Along(Space):                      # test of the cause: coarse ALONG the wall only, every function across the layer kept
    def __init__(s, F, fac, rho, D):
        s.n = F.n // fac; s.p = F.p; s.B = F.B; s.arm = F.arm; s.sel = []; s.idx = []
        for b, B in enumerate(F.B):
            i = F.idx[b]; k = (i < rho + D) | (i + B[3] + 1 > rho + F.n - D); s.sel.append(np.nonzero(k)[0]); s.idx.append(i[k])
        s.size = [s.n**2 * len(i) for i in s.idx]; s.off = np.concatenate([[0], np.cumsum(s.size)]); m = []
        for b, B in enumerate(F.B):
            def T1(dg):
                T = sp.identity(F.n, format='csr'); n = F.n; c = two(dg)
                while n > s.n:
                    M = sp.lil_matrix((n, n // 2))
                    for i in range(n // 2):
                        for k, v in enumerate(c): M[(2 * i + k) % n, i] += v
                    T = T @ M.tocsr(); n //= 2
                return T
            I = sp.csr_matrix((np.ones(len(s.sel[b])), (s.sel[b], np.arange(len(s.sel[b])))), shape=(len(F.idx[b]), len(s.sel[b])))
            m.append(sp.kron(T1(B[1]), sp.kron(T1(B[2]), I)))
        s.T = sp.block_diag(m).tocsr()

def run(n, rho, arm, p=3, D=2, levels=True, seed=0, tol=1e-8, semi=0, ret=0):
    t = time.time(); F = Space(n, rho, arm, p, D); K = F.matrix(); L = [(K, None, Smooth(K, F.patches()))]; S = F
    d = K.diagonal(); assert d.min() > 0
    while levels and S.n % 2 == 0 and S.n > 2:
        C = Coarse(S)
        if min(C.size) == 0: break
        T = transfer(S, C); Kc = (T.T @ L[-1][0] @ T).tocsr(); ok = Kc.diagonal() > 1e-14 * Kc.diagonal().max()
        q = sp.diags(ok.astype(float)); Kc = (q @ Kc @ q + sp.diags((~ok).astype(float))).tocsr(); T = T @ q
        L.append((Kc, T, Smooth(Kc, C.patches()))); S = C
    X = []; f = 2
    while semi and n // f >= 2:
        A = Along(F, f, rho, D); Kc = (A.T.T @ K @ A.T).tocsr(); X.append((A.T, Smooth(Kc, A.patches()))); f *= 2
    def M(r):
        rs = [r]
        for (_, T, _) in L[1:]: rs.append(T.T @ rs[-1])
        z = L[-1][2](rs[-1])
        for l in range(len(L) - 2, -1, -1): z = L[l + 1][1] @ z + L[l][2](rs[l])
        for T, P in X: z = z + T @ P(T.T @ r)
        return z
    rng = np.random.default_rng(seed); steps = 0; ev = []
    b = K @ (rng.standard_normal(K.shape[0]) / np.sqrt(d))
    x = 0 * b; r = b.copy(); z = M(r); q = z.copy(); rz = r @ z; r0 = rz; al = []; be = []; Zs = [z / np.sqrt(rz)]
    for it in range(1, 401):
        Kq = K @ q; a = rz / (q @ Kq); x += a * q; r -= a * Kq; z = M(r); rn = r @ z; al.append(a); be.append(rn / rz)
        q = z + rn / rz * q; rz = rn
        if ret: Zs.append(z / np.sqrt(rz))
        if rz < tol**2 * r0: break
    T = np.diag([1 / al[0]] + [1 / al[i] + be[i - 1] / al[i - 1] for i in range(1, len(al))])
    for i in range(len(al) - 1): T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
    e = np.linalg.eigvalsh(T)
    if ret:
        w, V = np.linalg.eigh(T); m = len(al); return F, K, w[:ret], [sum((-1)**j * V[j, q] * Zs[j] for j in range(m)) for q in range(ret)]
    return dict(arm=arm, n=n, rho=rho, p=p, D=D, steps=it, lo=e[0], hi=e[-1], cond=e[-1] / e[0], under=int((e < .02 * e[-1]).sum()),
                unknowns=K.shape[0], nnz=int(K.nnz), patch=int(L[0][2].nz), levels=len(L), sec=round(time.time() - t, 1))

if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[2:]); out = []
    Space.mxy = int(kw.get('mxy', 2)); Space.mz = int(kw.get('mz', 2)); NPER = 0
    for arm in kw.get('arm', 'E').split(','):
        for n in map(int, kw.get('n', '4,8').split(',')):
            for rho in map(float, kw.get('rho', '.4').split(',')):
                o = run(n, rho, arm, int(kw.get('p', 3)), float(kw.get('D', 2)), semi=int(kw.get('semi', 0))); o = {k: (float('%.3g' % v) if isinstance(v, float) else v) for k, v in o.items()}; o['semi'] = kw.get('semi', '0'); o['win'] = [Space.mxy, Space.mz]; out.append(o); print(*o.values(), flush=True); json.dump(out, open(sys.argv[1], 'w'))
