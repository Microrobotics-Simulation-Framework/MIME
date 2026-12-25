"""2-D model of an in-rows patch cycle on a strip with a thin row of cut cells along a wall.

Strip periodic in x (n cells of width 1).  Rows of cells in y; row r has the fluid interval
[lo_r, lo_r + l_r].  The first row may be thin (height e) and the last one too.
Velocity = w(y) * (Q2 in x) * (P2 in y), w = 1 / (1 + 1/s0 + 1/s1), s0, s1 the wall distances.
P2 in y is written in Bernstein form on each row's own fluid interval; traces are shared.
Energy: strain.  Rows: three a cell (test functions 1, x, y) of the divergence.
All unknowns are scaled to unit energy diagonal; all rows to unit length.
"""
import numpy as np, scipy.linalg as sla, scipy.sparse as sp

def gauss(k):
    x, w = np.polynomial.legendre.leggauss(k); return (x + 1) / 2, w / 2

def lag(t):
    return np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]), np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1])

def ber(t):
    return np.array([(1 - t) ** 2, 2 * t * (1 - t), t * t]), np.array([-2 * (1 - t), 2 - 4 * t, 2 * t])

class Strip:
    def __init__(s, n, lens, sigma=0.0):
        """lens: fluid heights of the rows, bottom first.  The walls are the ends of the stack."""
        s.n, s.lens, s.R = n, list(lens), len(lens)
        s.ny = 2 * s.R + 1; s.nx = 2 * n; s.N = s.nx * s.ny * 2
        s.d0 = [sum(lens[:r]) for r in range(s.R)]            # distance of the row's low end to the low wall
        s.d1 = [sum(lens[r + 1:]) for r in range(s.R)]        # distance of its high end to the high wall
        s.sigma = sigma; s.W = None; s.assemble()

    def idx(s, ix, gy, c): return ((ix % s.nx) * s.ny + gy) * 2 + c

    def elem(s, r):
        l = s.lens[r]; xq, wxq = gauss(4); tq, wtq = gauss(16)
        D = []; Bm = np.zeros((3, 18)); M = np.zeros((18, 18))
        for t, wt in zip(tq, wtq):
            s0 = s.d0[r] + l * t; s1 = s.d1[r] + l * (1 - t)
            den = s0 * s1 + s0 + s1
            w = s0 * s1 / den; wy = (s1 / den) ** 2 - (s0 / den) ** 2
            Y, Yt = ber(t); f = w * Y; fy = wy * Y + w * Yt / l
            for x, wx in zip(xq, wxq):
                X, Xx = lag(x); wq = wx * wt * l
                ph = np.outer(X, f).ravel(); px = np.outer(Xx, f).ravel(); py = np.outer(X, fy).ravel()
                r1 = np.zeros(18); r2 = np.zeros(18); r3 = np.zeros(18)
                r1[0::2] = np.sqrt(2) * px; r2[1::2] = np.sqrt(2) * py; r3[0::2] = py; r3[1::2] = px
                D += [np.sqrt(wq) * r1, np.sqrt(wq) * r2, np.sqrt(wq) * r3]
                dv = np.zeros(18); dv[0::2] = px; dv[1::2] = py
                Bm[0] += wq * dv; Bm[1] += wq * (x - 0.5) * dv; Bm[2] += wq * (t - 0.5) * dv
                v1 = np.zeros(18); v1[0::2] = ph; v2 = np.zeros(18); v2[1::2] = ph
                M += wq * (np.outer(v1, v1) + np.outer(v2, v2))
        D = np.array(D); return D.T @ D + s.sigma * M, Bm

    def dofs(s, r, i):
        return np.array([s.idx(2 * i + a, 2 * r + b, c) for a in range(3) for b in range(3) for c in range(2)])

    def assemble(s):
        K = np.zeros((s.N, s.N)); B = np.zeros((3 * s.n * s.R, s.N)); s.cellrows = {}
        k = 0; s.Ke = []
        for r in range(s.R):
            Ke, Be = s.elem(r); s.Ke.append(Ke)
            for i in range(s.n):
                d = s.dofs(r, i); K[np.ix_(d, d)] += Ke; B[k:k + 3, d] += Be; s.cellrows[(r, i)] = [k, k + 1, k + 2]; k += 3
        s.S = 1 / np.sqrt(np.diag(K)); K = K * s.S[:, None] * s.S[None, :]; B = B * s.S[None, :]
        s.rho = 1 / np.linalg.norm(B, axis=1); B = B * s.rho[:, None]
        s.K, s.B = K, B; s.Ks = sp.csr_matrix(K)

    def kernel(s):
        U, sv, Vt = np.linalg.svd(s.B); rk = s.B.shape[0] - 1
        s.sv = sv; s.Z = Vt[rk:].T; return s.Z

    def yfun_inside(s, rows):
        """global y-functions whose support lies inside the consecutive rows given"""
        g = set()
        for r in rows:
            g.add(2 * r + 1)
            if r - 1 in rows: g.add(2 * r)
        if rows[0] == 0: g.add(0)
        if rows[-1] == s.R - 1: g.add(2 * s.R)
        return sorted(g)

    def local(s, xnodes, rows, cols):
        C = np.array([s.idx(ix, gy, c) for ix in xnodes for gy in s.yfun_inside(rows) for c in range(2)])
        Rw = np.array([k for r in rows for i in cols for k in s.cellrows[(r, i % s.n)]])
        return C, Rw

    def kern_local(s, C, Rw):
        """K-orthonormal basis of the functions of C that meet all rows Rw (rank by count: one closing sum)."""
        Bl = s.B[np.ix_(Rw, C)]; Kl = s.K[np.ix_(C, C)]
        U, sv, Vt = np.linalg.svd(Bl); rk = len(Rw) - 1
        Y = Vt[rk:].T; L = np.linalg.cholesky(Y.T @ Kl @ Y); Y = sla.solve_triangular(L, Y.T, lower=True).T
        return Y, sv

    def patches(s, skip=None, wide=1):
        """vertex-star patches; wide = cells each side of the vertex in x (1 = the star)"""
        s.pat = []; s.patkey = []
        for r in range(1, s.R):
            for i in range(s.n):
                if skip is not None and (r, i) == skip: continue
                C, Rw = s.local(list(range(2 * i - 2 * wide + 1, 2 * i + 2 * wide)), [r - 1, r], list(range(i - wide, i + wide)))
                Y, sv = s.kern_local(C, Rw); s.pat.append((C, Y)); s.patkey.append((r, i))

    def linepatches(s, where='end'):
        """one patch for each pair of neighbouring rows of cells, all along the strip (the 2-D stand-in of a tube)"""
        new = []
        for r in range(1, s.R):
            C, Rw = s.local(list(range(s.nx)), [r - 1, r], list(range(s.n)))
            Y, sv = s.kern_local(C, Rw); new.append((C, Y))
        s.pat = s.pat + new; s.patkey += [(-1, -1)] * len(new)

    def coarse(s, groups, emin=False, smooth=None, pre=None):
        """one merge 2 x 2: groups = lists of consecutive rows.  Coarse functions: w * coarse Q2 written on the
        group's fluid interval, corrected inside each merged cell in least energy for all rows but the closing sum.
        emin: also made least-energy inside the merged cell (one more local projection)."""
        n = s.n; nc = n // 2; G = len(groups); nyc = 2 * G + 1
        Ey = np.zeros((s.ny, nyc))
        for g, rows in enumerate(groups):
            Lg = sum(s.lens[r] for r in rows); off = 0.0
            for r in rows:
                a = off / Lg; b = s.lens[r] / Lg; off += s.lens[r]
                v0, vm, v1 = ber(a)[0], ber(a + b / 2)[0], ber(a + b)[0]
                Ey[2 * r + 0, 2 * g:2 * g + 3] = v0; Ey[2 * r + 2, 2 * g:2 * g + 3] = v1
                Ey[2 * r + 1, 2 * g:2 * g + 3] = 2 * vm - (v0 + v1) / 2
        Ex = np.zeros((s.nx, n))
        for j in range(nc):
            for q in range(5):
                Ex[(4 * j + q) % s.nx, [(2 * j) % n, (2 * j + 1) % n, (2 * j + 2) % n]] = lag(q / 4)[0]
        E = np.kron(Ex, np.kron(Ey, np.eye(2))) / s.S[:, None]
        P = E.copy(); Gc = []; s.msv = []
        def restore(grp, xoff, record):
            for g, rows in enumerate(grp):
                for j in range(nc):
                    C, Rw = s.local([4 * j + 1 + 2 * xoff, 4 * j + 2 + 2 * xoff, 4 * j + 3 + 2 * xoff], rows, [2 * j + xoff, 2 * j + 1 + xoff])
                    t = np.zeros(len(Rw)); t[0::3] = 1 / s.rho[Rw[0::3]]; t /= np.linalg.norm(t)
                    Q = np.linalg.svd(t[None, :])[2][1:]
                    Kl = s.K[np.ix_(C, C)]; A = Q @ s.B[np.ix_(Rw, C)]
                    Lk = np.linalg.cholesky(Kl); Mr = sla.solve_triangular(Lk, A.T, lower=True).T
                    Um, sm, Vm = np.linalg.svd(Mr, full_matrices=False)
                    T = sla.solve_triangular(Lk.T, Vm.T / sm[None, :], lower=False) @ Um.T; Sm = np.diag(sm ** 2)
                    P[C] -= T @ (Q @ (s.B[Rw] @ P))
                    if record:
                        ev = np.linalg.eigvalsh(Sm); s.msv.append((g, ev[0], ev[-1])); Gc.append((t, Rw))
                        if emin:
                            Y, _ = s.kern_local(C, Rw); P[C] -= Y @ (Y.T @ (s.K[C] @ P))
        for grp, xoff in (pre or []): restore(grp, xoff, False)
        restore(groups, 0, True)
        P = P[:, np.linalg.norm(P, axis=0) > 0]
        P = P / np.sqrt(np.einsum('ij,ij->j', P, s.K @ P))[None, :]
        if smooth is not None: P = P.copy()
        if smooth == 'full':
            for C, Y in s.pat: P[C] -= Y @ (Y.T @ (s.K[C] @ P))
        if smooth == 'own':
            # each coarse function through the fine patches whose cells lie inside its own support
            ycell = lambda gy: [g for g in ([gy // 2 - 1, gy // 2] if gy % 2 == 0 else [gy // 2]) if 0 <= g < G]
            for cx in range(n):
                cols = set()
                for j in ([cx // 2 - 1, cx // 2] if cx % 2 == 0 else [cx // 2]):
                    cols |= {(2 * j) % n, (2 * j + 1) % n}
                for gy in range(nyc):
                    rws = set(r for g in ycell(gy) for r in groups[g])
                    for c in range(2):
                        col = (cx * nyc + gy) * 2 + c
                        if col >= P.shape[1]: continue
                        for (r, i), (C, Y) in zip(s.patkey, s.pat):
                            if {r - 1, r} <= rws and {(i - 1) % n, i % n} <= cols:
                                P[C, col] -= Y @ (Y.T @ (s.K[C] @ P[:, col]))
        Kc = P.T @ s.K @ P
        Gm = np.array([t @ (s.B[Rw] @ P) for t, Rw in Gc])
        U, sv, Vt = np.linalg.svd(Gm); Zc = Vt[len(Gm) - 1:].T
        H = Zc.T @ Kc @ Zc; hv, hq = np.linalg.eigh((H + H.T) / 2); ok = hv > 1e-12 * hv[-1]
        s.cdrop = int((~ok).sum()); s.cgap = (hv[ok][0] / hv[-1], (hv[~ok].max() / hv[-1]) if s.cdrop else 0.0)
        s.W = P @ (Zc @ (hq[:, ok] / np.sqrt(hv[ok])))
        s.P = P; s.ncoarse = P.shape[1]
        return np.abs(s.B @ s.W).max()

    def cycle(s, b, use_coarse=True):
        x = np.zeros_like(b)
        for C, Y in s.pat:
            x[C] += Y @ (Y.T @ (b[C] - s.Ks[C] @ x))
        if use_coarse and s.W is not None:
            x += s.W @ (s.W.T @ (b - s.Ks @ x))
        for C, Y in reversed(s.pat):
            x[C] += Y @ (Y.T @ (b[C] - s.Ks[C] @ x))
        return x

    def spectrum(s, use_coarse=True, cyc=None):
        """eigenvalues of (cycle K) on the kernel, and the modes (as fields, unit energy)"""
        Z = s.Z; cyc = cyc or (lambda b: s.cycle(b, use_coarse))
        H = Z.T @ s.K @ Z; L = np.linalg.cholesky(H)
        V = sla.solve_triangular(L, Z.T, lower=True).T      # K-orthonormal kernel basis
        KV = s.K @ V; Mx = KV.T @ cyc(KV); Mx = (Mx + Mx.T) / 2
        ev, q = np.linalg.eigh(Mx); return ev, V @ q

    def row_energy(s, x):
        out = []
        for r in range(s.R):
            e = 0.0
            for i in range(s.n):
                d = s.dofs(r, i); v = x[d] * s.S[d]; e += v @ s.Ke[r] @ v
            out.append(e)
        out = np.array(out); return out / out.sum()

    def pcg(s, b, tol=1e-8, maxit=400, cyc=None):
        cyc = cyc or s.cycle
        x = np.zeros_like(b); r = b.copy(); z = cyc(r); p = z.copy(); rz = r @ z; rz0 = rz; k = 0
        while k < maxit and rz > tol ** 2 * rz0:
            Kp = s.Ks @ p; a = rz / (p @ Kp); x += a * p; r -= a * Kp; z = cyc(r); rz1 = r @ z; p = z + rz1 / rz * p; rz = rz1; k += 1
        return x, k
