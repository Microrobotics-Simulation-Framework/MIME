"""Conjugate-gradient steps for w^2 x quadratic lattice splines in a turned box room with plates; helper = copies of scalar gradients on all levels."""
import numpy as np, scipy.sparse as sp, numba as nb, sys, json, time, resource, itertools
from math import comb
import geo2 as geo
nj = nb.njit

def ref1(q, a, n, H):
    """splines of degree q starting at a .. a + n - 1 (unit cells): coarse ones of cell H written in them; coarse start, matrix"""
    M = sp.identity(n, format='csr'); 
    while H > 1:
        b = a + n; A = (a - q - 1) // 2; m = (b - 1) // 2 - A + 1; I, J, V = [], [], []
        for c in range(m):
            for j in range(q + 2):
                f = 2 * (A + c) + j - a
                if 0 <= f < n: I.append(f); J.append(c); V.append(2.**-q * comb(q + 1, j))
        M = M @ sp.csr_matrix((V, (I, J)), shape=(n, m)); a, n, H = A, m, H // 2
    return a, M

def vref(deg, lo, sh, H):
    """vector functions; label of a part of degree 1 = its start - 1"""
    out = []; sc = None; st = []
    for k in range(3):
        L = [ref1(1 if deg == 1 and k == j else 2, lo[j] + (1 if deg == 1 and k == j else 0), sh[j], H) for j in range(3)]; out.append(L)
    A = [min(out[k][j][0] - (1 if deg == 1 and k == j else 0) for k in range(3)) for j in range(3)]; B = [max(out[k][j][0] - (1 if deg == 1 and k == j else 0) + out[k][j][1].shape[1] for k in range(3)) for j in range(3)]; sc = [B[j] - A[j] for j in range(3)]; G = []
    for k in range(3):
        M = None
        for j in range(3):
            a, m = out[k][j]; s = a - (1 if deg == 1 and k == j else 0) - A[j]; m = sp.hstack([sp.csr_matrix((sh[j], s)), m, sp.csr_matrix((sh[j], sc[j] - s - m.shape[1]))], 'csr'); M = m if M is None else sp.kron(M, m, 'csr')
        M = M.tocoo(); G.append((M.data, 3 * M.row + k, 3 * M.col + k))
    d, r, c = (np.concatenate(z) for z in zip(*G)); return sp.csr_matrix((d, (r, c)), shape=(3 * np.prod(sh), 3 * np.prod(sc))), sc

@nj(parallel=True)
def near(Kp, Kj, Kx, Tp, Tj, Tx, sc, nth, R):
    """near blocks (neighbours up to R) of T' K T, scalars on a lattice sc"""
    n = len(Kp) - 1; nc = sc[0] * sc[1] * sc[2]; W = 2 * R + 1; S = np.zeros((nth, nc, W**3))
    for t in nb.prange(nth):
        y = np.zeros(nc); mark = np.zeros(nc, np.int64); tl = np.empty(nc, np.int64)
        for i in range(t, n, nth):
            if Tp[i] == Tp[i + 1] or Kp[i] == Kp[i + 1]: continue
            m = 0
            for a in range(Kp[i], Kp[i + 1]):
                r = Kj[a]; v = Kx[a]
                for b in range(Tp[r], Tp[r + 1]):
                    c = Tj[b]
                    if not mark[c]: mark[c] = 1; tl[m] = c; m += 1
                    y[c] += v * Tx[b]
            for b in range(Tp[i], Tp[i + 1]):
                c = Tj[b]; v = Tx[b]; c2 = c % sc[2]; c1 = (c // sc[2]) % sc[1]; c0 = c // sc[2] // sc[1]
                for q in range(W**3):
                    e0 = c0 + q // W**2 - R; e1 = c1 + (q // W) % W - R; e2 = c2 + q % W - R
                    if 0 <= e0 < sc[0] and 0 <= e1 < sc[1] and 0 <= e2 < sc[2]: S[t, c, q] += v * y[(e0 * sc[1] + e1) * sc[2] + e2]
            for a in range(m): y[tl[a]] = 0; mark[tl[a]] = 0
    for t in range(1, nth): S[0] += S[t]
    return S[0]

def near_csr(S, sc, R):
    n = len(S); c = np.stack(np.unravel_index(np.arange(n), sc)); I, J, V = [], [], []
    for q, o in enumerate(itertools.product(range(-R, R + 1), repeat=3)):
        e = c + np.array(o)[:, None]; ok = np.all((e >= 0) & (e < np.array(sc)[:, None]), 0) & (S[:, q] != 0); I.append(np.nonzero(ok)[0]); J.append(np.ravel_multi_index(e[:, ok], sc)); V.append(S[ok, q])
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n))

@nj(parallel=True)
def patches(Ap, Aj, Ax, U, dg, sc, nc, w, cut, whole):
    """scaled pseudo-inverses of all w^3 blocks of A - U U'"""
    if whole: N = 1; m = sc[0] * sc[1] * sc[2] * nc; s = np.zeros(3, np.int64); ww = np.array([sc[0], sc[1], sc[2]])
    else: s = np.array([sc[0] + w - 1, sc[1] + w - 1, sc[2] + w - 1]); N = s[0] * s[1] * s[2]; m = w**3 * nc; ww = np.array([w, w, w])
    n = len(dg); idx = np.full((N, m), n); keep = np.zeros(N, np.int64); inv = np.zeros((N, m, m))
    for p in nb.prange(N):
        o0 = o1 = o2 = 0
        if not whole: o0 = p // s[2] // s[1] - w + 1; o1 = (p // s[2]) % s[1] - w + 1; o2 = p % s[2] - w + 1
        L = np.empty(m, np.int64); k = 0
        for a in range(ww[0]):
            for b in range(ww[1]):
                for c in range(ww[2]):
                    e0 = o0 + a; e1 = o1 + b; e2 = o2 + c
                    if 0 <= e0 < sc[0] and 0 <= e1 < sc[1] and 0 <= e2 < sc[2]:
                        for d in range(nc):
                            f = ((e0 * sc[1] + e1) * sc[2] + e2) * nc + d
                            if dg[f] > 0: L[k] = f; k += 1
        if k == 0: continue
        L = np.sort(L[:k]); B = np.zeros((k, k)); r = np.empty(k)
        for i in range(k):
            r[i] = 1 / np.sqrt(dg[L[i]]); j = 0
            for a in range(Ap[L[i]], Ap[L[i] + 1]):
                while j < k and L[j] < Aj[a]: j += 1
                if j == k: break
                if L[j] == Aj[a]: B[i, j] = Ax[a]
        if U.shape[1]:
            V = np.empty((k, U.shape[1]))
            for i in range(k): V[i] = U[L[i]]
            B -= V @ V.T
        for i in range(k):
            for j in range(k): B[i, j] *= r[i] * r[j]
        B = (B + B.T) / 2; e, V = np.linalg.eigh(B); q = 0
        while q < k and e[q] <= cut * e[-1]: q += 1
        if q == k: continue
        V = V[:, q:].copy(); Y = V / np.sqrt(e[q:])
        for i in range(k): Y[i] *= r[i]
        idx[p, :k] = L; inv[p, :k, :k] = Y @ Y.T; keep[p] = k
    return idx, inv, keep

class Level:
    def __init__(s, A, G, U, sc, nc, w=2, whole=False, cut=1e-12):
        s.G = G; A = A.tocsr(); A.sort_indices(); s.n = A.shape[0]; Ug = U if G is None else G.T @ U
        s.idx, s.inv, kp = patches(A.indptr.astype(np.int64), A.indices.astype(np.int64), A.data, np.ascontiguousarray(Ug), A.diagonal(), np.array(sc), nc, w, cut, whole)
        ok = kp > 0; s.idx = s.idx[ok]; s.inv = s.inv[ok]; s.work = int((kp**2).sum()); s.fl = s.idx.ravel(); s.GT = None if G is None else G.T.tocsr(); s.sum = sp.csr_matrix((np.ones(len(s.fl)), (s.fl, np.arange(len(s.fl)))), shape=(s.n + 1, len(s.fl)))
    def __call__(s, r):
        g = r if s.G is None else s.GT @ r; g = np.vstack([g, np.zeros((1, g.shape[1]))]); z = s.sum @ (s.inv @ g[s.idx]).reshape(-1, r.shape[1]); z = z[:-1]
        return z if s.G is None else s.G @ z

def spinv(A, cut=1e-12):
    d = np.diag(A); r = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0); e, V = np.linalg.eigh(A * r[:, None] * r); k = e > cut * e[-1]; return r[:, None] * V[:, k] / np.sqrt(e[k])

def cg(A, f, M, mx=500):
    """all loads side by side. steps to 1e-8 of the energy, and to 1e-8 in its root; extreme values"""
    nl = f.shape[1]; x = 0 * f; r = f.copy(); z = M(r); p = z.copy(); rz = (r * z).sum(0); dr = []; al = []; be = []; low = 0
    for it in range(mx):
        q = A(p); pq = (p * q).sum(0); ok = (pq > 0) & (rz > 0); a = np.where(ok, rz / np.where(ok, pq, 1), 0); x += a * p; r -= a * q; z = M(r); rn = (r * z).sum(0); dr.append(a * rz); ok &= rn > 0; b = np.where(ok, rn / np.where(ok, rz, 1), 0); al.append(a); be.append(b); p = z + b * p; rz = rn
        if np.all(dr[-1] < 1e-19 * sum(dr)) : low += 1
        else: low = 0
        if low > 2: break
    dr = np.array(dr); al = np.array(al); be = np.array(be); st = []; lo = []; hi = []
    for j in range(nl):
        d = dr[:, j]; k = len(d); tail = np.r_[np.cumsum(d[::-1])[::-1][1:], 0]; T = d.sum(); st.append([int(np.nonzero(tail <= t * T)[0][0]) + 1 for t in (1e-8, 1e-16)])
        a, b = al[:, j], be[:, j]; m = int(np.nonzero(tail <= 1e-15 * T)[0][0]) + 1; m = min([m] + list(np.nonzero((a <= 0) | (b <= 0))[0][:1])) or 1; a = a[:m]; b = b[:m]; D = 1 / a; D[1:] += b[:-1] / a[:-1]; e = np.linalg.eigvalsh(np.diag(D) + np.diag(np.sqrt(b[:-1]) / a[:-1], 1) + np.diag(np.sqrt(b[:-1]) / a[:-1], -1)); lo.append(e[0]); hi.append(e[-1])
    return x, st, min(lo), max(hi), len(dr), dr.sum(0)

def run(n=8, ang=0., axis=(0, 0, 1), o=.137, wall='harm', D=2., deg=2, ds=2, plate=None, cell=1., mode=0, film='none', arms='n,s', w=2, ws=2, mass=0., m=4, mt=3, mx=500, tag='', gap=0., kinds=0, prof=0):
    """n cells a side; plate: list of (lo, hi) in cells, body frame; film: none, elim, elimT, joint"""
    t0 = time.time(); Q = geo.rot(axis, ang) if ang else np.eye(3); off = np.full(3, n / 2) + o - Q @ np.full(3, n / 2) if ang else np.full(3, o) + 0.
    pl = np.array(plate, float).reshape(-1, 2, 3) if plate else np.zeros((0, 2, 3)); films = film.split(',')
    nphi = 0; lat = 0
    if films != ['none']:
        if mode == 0: nphi = 14
        elif mode == 4: nphi = int(np.prod(np.ceil(pl[0, 1] - pl[0, 0] - 1e-9).astype(int) + 5))
        elif mode in (1, 3): nphi = (int(np.ceil(pl[0, 1, 0] - pl[0, 0, 0] - 1e-9)) + (3 if mode == 3 else 2)) * (int(np.ceil(pl[0, 1, 1] - pl[0, 0, 1] - 1e-9)) + (3 if mode == 3 else 2))
        else: lat = int(n + o + 3); nphi = lat**2
    br = [np.unique(np.r_[0, n, pl[:, :, k].ravel()]) for k in range(3)]; A, B = [], []
    for I in itertools.product(*[range(len(b) - 1) for b in br]):
        lo = np.array([br[k][I[k]] for k in range(3)]); hi = np.array([br[k][I[k] + 1] for k in range(3)]); c = (lo + hi) / 2
        if any(np.all((c > p[0]) & (c < p[1])) for p in pl): continue
        a = np.concatenate([Q.T, -Q.T]); b = np.r_[hi, -lo] + a @ off; A.append(a); B.append(b)  # body x = Q'(y - off)
    A = np.array(A); B = np.array(B); cor = np.array([Q @ np.array(c) + off for c in itertools.product((0, n), repeat=3)]); a, b = np.floor(cor.min(0) - 1e-9).astype(int), np.ceil(cor.max(0) + 1e-9).astype(int)
    cells = np.array(list(itertools.product(*[range(a[k], b[k]) for k in range(3)]))); lo = a - 2; sh = b - a + 2; N = int(np.prod(sh)); dd = max(ds, 1); los = lo - dd; shs = sh + dd + 2
    rng = np.random.default_rng(7); frc = np.zeros((5, 3, 4))
    for l in range(5): frc[l, :, :3] = rng.normal(size=(3, 3)) * [1, 2, 3, 4, 6][l] / n * 1.5; frc[l, :, 3] = rng.uniform(0, 6, 3)
    nk = 1 + (len(pl) + 1 if kinds & 1 else 0) + (kinds >> 1 & 1) + 3 * (kinds >> 2 & 1) + (kinds >> 3 & 1); nc = 3 * nk; KS = np.zeros((N, 125, nc, nc)); G, wg, T, wt = geo.rules(m, mt); rl = len(pl) > 0
    MS = np.zeros((N if prof else 1, 125, 2))
    C, E, F, Fe, TS, TW, TB, vol = geo.assemble(cells, A, B, Q, off, n, pl, wall == 'cut', D, deg, mode, nphi, lat, lo, sh, ds, los, shs, frc, rl, G, wg, T, wt, float(mass), KS, kinds, MS)
    ne = E.shape[0]; per = nphi + (6 if rl else 0); ph = [b * per + j for b in range(len(pl)) for j in range(nphi)]; li = [b * per + nphi + j for b in range(len(pl)) for j in range(6 if rl else 0)]
    # sparse matrix
    c = np.stack(np.unravel_index(np.arange(N), sh)); I, J, V = [], [], []
    for q, s in enumerate(itertools.product(range(-2, 3), repeat=3)):
        e = c + np.array(s)[:, None]; ok = np.nonzero(np.all((e >= 0) & (e < sh[:, None]), 0) & (abs(KS[:, q]).max((1, 2)) > 0))[0]
        if not len(ok): continue
        j = np.ravel_multi_index(e[:, ok], sh)
        k, k2 = np.meshgrid(np.arange(nc), np.arange(nc), indexing='ij'); v = KS[ok, q]; nz = np.abs(v) > 0
        I.append((nc * ok[:, None, None] + k)[nz].astype(np.int32)); J.append((nc * j[:, None, None] + k2)[nz].astype(np.int32)); V.append(v[nz])
    KS = None; K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(nc * N, nc * N)); I = J = V = None; K.eliminate_zeros(); K.sort_indices(); dg = K.diagonal(); C = C.reshape(nc * N, ne); F = F.reshape(nc * N, 5); ch = (nc * np.arange(N)[:, None] + np.arange(3)).ravel(); up = sp.csr_matrix((np.ones(3 * N), (ch, np.arange(3 * N))), shape=(nc * N, 3 * N)); Kc = K if nk == 1 else K[ch][:, ch].tocsr(); Kc.sort_indices(); wet = int((dg > 0).sum())
    fL = np.c_[-C[:, li], F]; fE = np.c_[-E[np.ix_(ph, li)], Fe[ph]]
    if rl: fL = np.c_[-C[:, li], F[:, 1:3]]; fE = np.c_[-E[np.ix_(ph, li)], Fe[ph][:, 1:3]]
    ta = time.time() - t0; H = [1]
    while n / H[-1] > 2.01: H.append(2 * H[-1])
    vl = []
    for h in H:
        if h == 1: vl.append((K, None, sh))
        else:
            Gv, sc = vref(deg, lo, sh, h)
            if nk > 1: Gv = Gv.tocoo(); r_, c_ = Gv.row, Gv.col; Gv = sp.csr_matrix((np.tile(Gv.data, nk), (np.concatenate([nc * (r_ // 3) + 3 * i + r_ % 3 for i in range(nk)]), np.concatenate([nc * (c_ // 3) + 3 * i + c_ % 3 for i in range(nk)]))), shape=(nc * N, nc * int(np.prod(sc))))
            if prof:  # coarse functions also times sigma and sigma^2: the wall's profiles are kept
                ncc = int(np.prod(sc)); X = [Gv.tocoo()]
                if h == 2:
                    Ms = []; tw_ = np.where(TW[:, 0] > 0, 1 / np.where(TW[:, 0] > 0, TW[:, 0], 1), 0)
                    for jp in range(2):
                        I, J, V = [], [], []
                        for q_, s_ in enumerate(itertools.product(range(-2, 3), repeat=3)):
                            e = c + np.array(s_)[:, None]; ok = np.nonzero(np.all((e >= 0) & (e < sh[:, None]), 0) & (MS[:, q_, jp] != 0))[0]; I.append(ok); J.append(np.ravel_multi_index(e[:, ok], sh)); V.append(MS[ok, q_, jp] * tw_[ok])
                        Ms.append(sp.kron(sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(N, N)), sp.identity(nc), 'csr'))
                X += [(M_ @ Gv).tocoo() for M_ in Ms]; Gv = sp.csr_matrix((np.concatenate([x.data for x in X]), (np.concatenate([x.row for x in X]), np.concatenate([3 * nc * (x.col // nc) + nc * i + x.col % nc for i, x in enumerate(X)]))), shape=(nc * N, 3 * nc * ncc))
            vl.append(((Gv.T @ K @ Gv).tocsr(), Gv, sc))
    sl = []; nT = 0
    if ds > 0 and ('s' in arms or 'c' in arms):
        tw = np.where(TW > 0, 1 / np.where(TW > 0, TW, 1), 0); TS = TS * tw[:, :, None]; I, J, V = [], [], []
        for q, s in enumerate(itertools.product(range(ds + 3), repeat=3)):
            j = np.ravel_multi_index(c + np.array(s)[:, None], shs)  # start = lo + c - ds + s = los + c + s
            for k in range(3): ok = np.nonzero(TS[:, k, q])[0]; I.append(3 * ok + k); J.append(j[ok]); V.append(TS[ok, k, q])
        Ts = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(3 * N, int(np.prod(shs)))); I = J = V = None; nT = Ts.nnz
        for h in H:
            P = None; sc = []
            for k in range(3): a_, M_ = ref1(ds, los[k], shs[k], h); sc.append(M_.shape[1]); P = M_ if P is None else sp.kron(P, M_, 'csr')
            Tl = (Ts @ P).tocsr(); Tl.sum_duplicates(); S = near(Kc.indptr.astype(np.int64), Kc.indices.astype(np.int64), Kc.data, Tl.indptr.astype(np.int64), Tl.indices.astype(np.int64), Tl.data, np.array(sc), nb.get_num_threads(), ws - 1); sl.append((near_csr(S, sc, ws - 1) if h != H[-1] else (Tl.T @ (Kc @ Tl)).tocsr(), up @ Tl, sc))
    TS = None; TB = (TB * np.where(TW > 0, 1 / np.where(TW > 0, TW, 1), 0)[:, :, None]).reshape(3 * N, -1); TB = up @ TB; out = []
    ts = time.time() - t0
    for fm in films:
        U0 = np.zeros((nc * N, 0)); U = U0; f = fL; e0 = 0.; nph = len(ph)
        if fm.startswith('elim'): R = spinv(E[np.ix_(ph, ph)]); U = C[:, ph] @ R; f = fL - U @ (R.T @ fE); e0 = ((R.T @ fE)**2).sum(0)
        joint = fm == 'joint'; Lv = []; Ls = []; Cp = C[:, ph]; Ep = E[np.ix_(ph, ph)]
        for i, (Al, Gl, sc) in enumerate(vl): Lv.append(Level(Al, Gl, U, sc, nc * (3 if prof and i else 1), 3 if w == 3 and not (prof and i) and Al.shape[0] > 1500 * nk else 2, i == len(vl) - 1 and Al.shape[0] < 1600 * nk * (3 if prof else 1)))
        for arm in arms.split(','):
            L = list(Lv); wk = K.nnz + sum(l.work + (0 if l.G is None else 2 * 27 * l.n) for l in Lv) + 2 * int((U != 0).sum()); st = K.nnz // 2 + sum(l.work for l in Lv) // 2 + int((U != 0).sum())
            if arm[0] in 'sc':
                if not Ls:
                    for i, (Sl, Tl, sc) in enumerate(sl): Ls.append(Level(Sl, Tl, U, sc, 1, ws, i == len(sl) - 1))
                th = float(arm[1:] or 1); L += [(lambda r, l=l: th * l(r)) for l in Ls]; ref = sum(2 * (ds + 2)**3 * l.n for l in Ls[1:]); wk += 2 * nT + ref + sum(l.work for l in Ls); st += nT + sum(l.work for l in Ls) // 2
            if fm == 'elimT' or (fm == 'none' and rl) or fm == 'elim':  # copy for the body as a whole; with T also one for each own function
                k = list(range(TB.shape[1])) if fm == 'elimT' else [b * (nphi + 1) for b in range(len(pl))]; Y = TB[:, k]; X_ = Y.T @ (K @ Y) - (U.T @ Y).T @ (U.T @ Y); R1 = spinv(X_, 1e-10); Z1 = Y @ R1; L.append(lambda r, Z1=Z1: Z1 @ (Z1.T @ r)); wk += 2 * int((Z1 != 0).sum()); st += int((Z1 != 0).sum())
            if joint:
                Pp = []
                for h in (H if mode == 2 else []):
                    a_, M_ = ref1(2, -2, lat, h); M2 = sp.kron(M_, M_, 'csr').toarray(); Eh = M2.T @ Ep @ M2; s1 = M_.shape[1]; pp = [np.arange(s1 * s1)] if h == H[-1] else [np.array([(a + x) * s1 + b + y for x in range(2) for y in range(2)]) for a in range(s1 - 1) for b in range(s1 - 1)]; Bp = np.zeros((s1 * s1,) * 2)
                    for q in pp:
                        z_ = Eh[np.ix_(q, q)]
                        if np.diag(z_).max() > 0: R = spinv(z_); Bp[np.ix_(q, q)] += R @ R.T
                    Pp.append(M2 @ Bp @ M2.T)
                if mode != 2: R = spinv(Ep); Pp = [R @ R.T]  # own block solved whole, beside the lattice part
                Bp = sum(Pp); n3 = nc * N; ff = np.r_[f, fE]
                def Aop(x): return np.r_[K @ x[:n3] + Cp @ x[n3:], Cp.T @ x[:n3] + Ep @ x[n3:]]
                def Mop(r): return np.r_[sum(l(r[:n3]) for l in L), Bp @ r[n3:]]
            else:
                ff = f
                def Aop(x): return K @ x - (U @ (U.T @ x) if U.shape[1] else 0)
                Mop = lambda r: sum(l(r) for l in L)
                if arm[0] == 'c':  # finest patches, the rest added, finest patches again
                    v = np.random.default_rng(3).normal(size=(nc * N, 1)) * (dg > 0)[:, None]
                    for _ in range(20): v = L[0](Aop(v)); lam = np.linalg.norm(v); v /= lam
                    om = 1.3 / lam; wk += 2 * K.nnz + 4 * int((U != 0).sum()) + Lv[0].work
                    def cyc(r):
                        z = om * L[0](r); q = r - Aop(z); z = z + sum(l(q) for l in L[1:]); return z + om * L[0](r - Aop(z))
                    Mop = cyc
            x, sts, l0, h0, its, en = cg(Aop, ff, Mop, mx); pts = int((dg[ch] > 0).sum()) / 3; s8 = max(s[0] for s in sts); en = en + e0
            r = dict(tag=tag, kinds=kinds, nk=nk, prof=prof, gap=gap, n=n, ang=ang, axis=list(axis), o=o, wall=wall, deg=deg, ds=ds if arm != 'n' else 0, arm=arm, w=w, ws=ws, mass=mass, film=fm, mode=mode if fm != 'none' else -1, nphi=nph if fm != 'none' else 0, steps=s8, root=max(s[1] for s in sts), each=[s[0] for s in sts], lo=float('%.3g' % l0), hi=round(float(h0), 1), its=its, step_k=round(wk / pts / 1e3, 2), solve_k=round(wk * s8 / pts / 1e3), store_k=round(st / pts / 1e3, 2), wet=wet, vol=round(vol, 6), E=[float('%.8g' % v) for v in en], L=[float('%.8g' % E[i, i]) for i in li], ta=round(ta), ts=round(ts), t=round(time.time() - t0), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
            out.append(r); print(json.dumps(r), flush=True)
            with open('out/qs.jsonl', 'a') as fo: fo.write(json.dumps(r) + '\n')
    return out

def small(h, gap=.1, side=4., place=(.37, .21, .13), two=0):
    """level plate 1 x 1 x .5 over the floor of a room of the given side; lengths in cells of size h"""
    a = (side - 1) / 2; P = [[[a, a, gap], [a + 1, a + 1, gap + .5]]]
    if two: P.append([[a, a, 2 * gap + .5], [a + 1, a + 1, 2 * gap + 1.]])
    return (np.array(P) / h).tolist()

if __name__ == '__main__':
    import os; os.makedirs('out', exist_ok=True)
    kw = {}
    for s in sys.argv[1:]:
        k, v = s.split('=', 1)
        try: kw[k] = json.loads(v)
        except Exception: kw[k] = v
    kw_ = {k: kw.pop(k) for k in ('phys', 'side') if k in kw}; ns = str(kw.pop('n', '8')).split(','); sm = kw.pop('small', None)
    for q in ns:
        q = int(q)
        if 'phys' in kw_: kw['plate'] = (np.array(kw_['phys']) * q / kw_.get('side', 8)).tolist()
        if sm: kw['plate'] = small(4 / q, sm.get('gap', .1), two=sm.get('two', 0))
        run(n=q, **kw)
