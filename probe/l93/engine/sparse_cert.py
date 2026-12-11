"""sparse_cert (fro, wave 84): the contract's deflated factor and its definiteness certificate without a dense Schur complement.

The dense route (contract.Deflated on S = B_l K^-1 B_l^T + H_l, formed column block by column block) stays as the control. This
route never forms S. It sees the same operator through three sparse objects:
1. **The Jacobi frame.** d = diag(S): diag(B_l K^-1 B_l^T) read block by block from the same factor, the same products in the
   same order as the dense route (`schur_diag`, arm 'solve': bit-identical to the dense S's diagonal), then H_l's diagonal. Arm
   'fwd' (PARDISO's forward and diagonal phases only: half the flops; each entry within 1.2e-14 of 'solve's, measured at three
   micro poses) is held_solve's default when K's factor perturbed no pivot (PARDISO's solve then refines, its phases cannot).
2. **The deflated operator by a low-rank border.** The dense route factors S_a = S + D^1/2 Q_y Q_y^T D^1/2 (Jacobi frame
   Sh + Q_y Q_y^T). Here W = D^1/2 Q_y (n x k, k the declared nulls) borders the held saddle:
       Z_delta = [[K, B_l^T, 0], [B_l, -H_l + delta D, W], [0, W^T, I_k]],
   whose Schur complement on its last two blocks is -(S_a - delta D). One sparse symmetric-indefinite LDL^T of Z_delta at
   delta_c (below) is the route's only factor: S_a p = r is solved with it, refined on Z (delta 0) while the componentwise
   backward error stands above 64 u. PARDISO pivots 1 x 1 here (iparm 21 = 0, ZPARM): its default Bunch-Kaufman with matching
   returned the wrong inertia and a diverging solve on the held micro saddle (work/PROFILE_FRO.md); 1 x 1 gave the exact count and
   no perturbed pivot at every pose measured.
3. **The certificate.** By Haynsworth and Sylvester, In(Z_delta) = In(K) + (k, 0, 0) + In(-(S_a - delta D)): its count says
   whether every eigenvalue of the Jacobi-frame S_a lies above delta. delta_c is the floor's a-priori part (rho_N + rho_sym + the
   declared factor term), so the count (n negative pivots, n_u + k positive, none perturbed) certifies more than the dense route's
   Cholesky does (no eigenvalue below 0). The least eigenvalue (the record, and the rows of an undeclared null) is shift-invert
   Lanczos about delta_c (ARPACK, the dense route's start vector and tol 0), each product one solve with the same factor.
The floor: the dense route's own terms where they exist here (rho_N, the computed operator's error at its declared nulls, now
measured by k products; the dense Cholesky's a-priori gamma_{n+1} trace(S_a), kept as the declared factor term), plus two terms
the dense route has no need of: rho_sym, the applied operator's measured asymmetry on random pairs (in place of the dense S's
s_err), and rho_res, the eigenpair's a-posteriori residual bound through the factor (some eigenvalue lies within it of lambda).
definite = certified and lambda > floor. K's factor is freed once d and the k products are read (held_solve's step goes through
Z_delta alone). Float64 only: a float32 step stays on the dense route (contract.held_solve says so in its record)."""
import numpy as np
import scipy.sparse as sp
from .core import m

BLOCK = 256          # columns a block (contract._schur's own, so 'solve' reads the same products)
FWD_BLOCK = 64       # columns a block on the 'fwd' arm (its own products: a smaller block, less transient memory)
REF_TOL = 64         # refine a bordered solve when its componentwise backward error exceeds REF_TOL u
REF_MAX = 8          # at most this many refinement steps a solve (stops earlier on stagnation)
NCV = 20             # Lanczos basis: ARPACK's default, the dense route's (48 took 73 products at micro against 61)
ZPARM = {21: 0}      # PARDISO iparm overrides for the bordered saddle (1-based; set by fro's measurement, work/PROFILE_FRO.md)
ZSCALE = 'frame'     # int7 (lead93, F0's brief W84_INT7 item 4): when the first factor of Z_delta_c has a perturbed pivot, Z_delta_c is
                     # factored again as diag(s) Z_delta_c diag(s), s = (diag(K_f)^-1/2, D^-1/2, 1): the route's own Jacobi frame (the p
                     # block becomes -(Sh - delta_c I), W becomes Q_y). A congruence by a positive diagonal keeps the inertia exactly
                     # (Sylvester), so the count certifies Z_delta_c as before; the solves map back (x = s y). wt2's six false refusals
                     # (n 3, U1 / U2, g 0.3-0.05) had the exact count with 1-82 perturbed pivots: the unscaled film rows put pivots under
                     # PARDISO's 1e-8 ||Z|| though lambda_min stood 1e7-1e8 above the floor. None: the first factor alone (the control)
ZSCALE_FORCE = [False]  # int7: a suite's switch that takes the frame's factor whatever the first factor's pivots (its plants must stop)


class Solver:
    """a PARDISO factor's solves (phase 33) with the matrix's 1-based indices made once: pypardiso's solve re-checks the whole
    matrix against its kept copy and converts its indices on every call (O(nnz) each, a copy of the matrix kept), which dominated
    the route's many single-vector solves. The same library call with the same arguments: the same values bit for bit. The kept copy
    is released (pypardiso's own solve would then re-factor: every solve of the route goes through here)."""

    def __init__(self, ps, Ku):
        import ctypes
        self.ps, self.Ku, self.ct = ps, Ku, ctypes
        self.ia = Ku.indptr.astype(np.int32) + 1; self.ja = Ku.indices.astype(np.int32) + 1
        ps.factorized_A = sp.csr_matrix((0, 0))

    def solve(self, b, phase=33):
        ct, ps = self.ct, self.ps; b = np.asfortranarray(np.asarray(b, dtype=np.float64)); x = np.zeros_like(b); err = ct.c_int32(0)
        i32, f64 = ct.POINTER(ct.c_int32), ct.POINTER(ct.c_double)
        ps._mkl_pardiso(ps.pt.ctypes.data_as(ct.POINTER(ps._pt_type[0])), ct.byref(ct.c_int32(1)), ct.byref(ct.c_int32(1)),
                        ct.byref(ct.c_int32(ps.mtype)), ct.byref(ct.c_int32(phase)), ct.byref(ct.c_int32(self.Ku.shape[0])),
                        self.Ku.data.ctypes.data_as(f64), self.ia.ctypes.data_as(i32), self.ja.ctypes.data_as(i32), ps.perm.ctypes.data_as(i32),
                        ct.byref(ct.c_int32(1 if b.ndim == 1 else b.shape[1])), ps.iparm.ctypes.data_as(i32), ct.byref(ct.c_int32(ps.msglvl)),
                        b.ctypes.data_as(f64), x.ctypes.data_as(f64), ct.byref(err))
        if err.value != 0:
            raise RuntimeError('PARDISO error %d (phase %d)' % (err.value, phase))
        return np.ascontiguousarray(x)

    def free(self):
        self.ps.free_memory(everything=True)


class _Scaled:
    """int7 (lead93): the solves of a factor of diag(s) Z diag(s): Z^-1 b = s (diag(s) Z diag(s))^-1 (s b)"""

    def __init__(self, sv, s):
        self.sv, self.s = sv, np.asarray(s, float)

    def solve(self, b, phase=33):
        s = self.s if np.ndim(b) == 1 else self.s[:, None]
        return s * self.sv.solve(s * np.asarray(b, float), phase)

    def free(self):
        self.sv.free()


def schur_diag(ps, Ku, Bl, arm='solve', block=None, sv=None):
    """diag(B_l K^-1 B_l^T) from an existing PARDISO factor (ps, Ku), without forming S. 'solve' (the build): per block of rows,
    diag(B_l[rows] @ K^-1 B_l[rows]^T), the dense route's products bit for bit. 'fwd': y = L^-1 P^T b (phase 331), then
    b^T K^-1 b = y . D^-1 y (phase 332); half the flops; to rounding."""
    n = Bl.shape[0]; d = np.zeros(n); Bl = Bl.tocsr(); BT = Bl.T.tocsc(); block = block or (BLOCK if arm == 'solve' else FWD_BLOCK)
    for i0 in range(0, n, block):
        i1 = min(i0 + block, n); R = np.asarray(BT[:, i0:i1].todense())
        if arm == 'solve':
            X = ps.solve(Ku, R); d[i0:i1] = np.diagonal(Bl[i0:i1] @ X)
        elif arm == 'fwd':
            sv = sv or Solver(ps, Ku); Y = sv.solve(R, 331); del R; W = sv.solve(Y, 332)
            d[i0:i1] = np.einsum('ij,ij->j', Y, W); del Y, W
        else:
            raise ValueError(arm)
    return d


class SparseDeflated:
    """contract.Deflated's interface (rec, solve, R) on the sparse route. op: dict(Kf (free velocity operator, symmetric CSR),
    ps, Ku (its PARDISO factor), Bl (kept rows x free columns), Hl (kept x kept, or None)); d: diag(S) on the kept rows (S
    including H_l). decl, lv, yarm, stop as Deflated. s_err: ignored (the dense route's asymmetry of a formed S; here rho_sym).
    One LDL^T of the bordered saddle, at delta_c = the floor's a-priori part (rho_N + rho_sym + the declared factor term): its
    count is the certificate, and it is the factor every solve and the Lanczos use (refined on Z at delta 0)."""

    def __init__(self, op, d, decl, lv, yarm='mass', dtype=np.float64, s_err=None, stop=True):
        from .contract import IndefiniteFactor, gam, unit
        if np.dtype(dtype) != np.float64:
            raise NotImplementedError('the sparse certificate is float64 only; a float32 step takes the dense route')
        Kf, Bl = op['Kf'], op['Bl'].tocsr(); Hl = op.get('Hl'); n = Bl.shape[0]; nu = Kf.shape[0]
        self.sk = op.get('sv') or Solver(op['ps'], op['Ku']); self.Kf, self.Bl, self.Hl, self.n, self.nu = Kf, Bl, Hl, n, nu
        self.ps = None
        d = np.asarray(d, float).copy()
        if np.any(d <= 0):
            k = int(np.argmin(d)); raise IndefiniteFactor('live row %d has Schur diagonal %.3e <= 0' % (k, d[k]), dict(row=k))
        self.sq = np.sqrt(d); self.dtype = dtype
        N = np.stack([nl['vec'][lv] for nl in decl['nulls']], 1) if decl['nulls'] else np.zeros((n, 0))
        Y = []
        for j, nl in enumerate(decl['nulls']):
            if nl['kind'] == 'conservation' and yarm == 'mass':
                Y.append(nl['mass'][lv])
            elif nl['kind'] == 'conservation' and yarm == 'euclid':
                Y.append(N[:, j])
            else:
                Y.append(d * N[:, j])
        Y = np.stack(Y, 1) if Y else np.zeros((n, 0))
        Nh = N * self.sq[:, None]; Yh = Y / self.sq[:, None]; k = N.shape[1]
        rec = dict(n=n, k=k, yarm=yarm, dtype=np.dtype(dtype).name, names=[nl['name'] for nl in decl['nulls']], tr_factored=float(d.sum()),
                   route='sparse', zparm={str(a): b for a, b in ZPARM.items()}, ncv=NCV)
        if k:
            No, _ = np.linalg.qr(Nh); Qy, _ = np.linalg.qr(Yh)
            rec['cos_Y_N'] = [float(x) for x in np.linalg.svd(Qy.T @ No, compute_uv=False)]
            rho_N = float(np.linalg.norm(self._sh(No)))                  # ||Sh N_o||_F by k products (the dense route's: on its formed S)
        else:
            Qy = np.zeros((n, 0)); rec['cos_Y_N'] = []; rho_N = 0.0
        self.Qy = Qy; self.W = self.sq[:, None] * Qy; self.k = k
        tr = float(n + (Qy ** 2).sum())                                  # trace(Sh + Qy Qy^T): Sh's unit diagonal and Qy's columns
        uf = unit(dtype); rho_chol = float(gam(n + 1, dtype) * tr)
        rho_sym = self._asym()
        if op.get('free_K'):                                             # K's factor is done with: every later solve goes through Z
            self.sk.free(); self.sk = None
        dc = rho_N + rho_sym + rho_chol                                  # the floor's a-priori part: the certificate's shift
        Z = self._border(dc, d); self.aZ = abs(Z); self.dsh = dc * d; self.dc = dc; self.nref = 0; self.omega = 0.0; self.nz = Z.shape[0]
        ps, Zu, fi = m.factor_pardiso(Z, True, over=ZPARM); sv = Solver(ps, Zu)   # Z_delta_c, the one factor (products by blocks)
        first = None
        if (int(fi['perturbed']) > 0 or ZSCALE_FORCE[0]) and ZSCALE == 'frame':             # int7 (lead93): a perturbed pivot: the factor again, in the frame
            first = dict(npos=int(fi['npos']), nneg=int(fi['nneg']), perturbed=int(fi['perturbed']), t_fact=fi['t_fact'])
            kd = np.abs(np.asarray(Kf.diagonal(), float)); sZ = np.r_[1.0 / np.sqrt(np.where(kd > 0, kd, 1.0)), 1.0 / self.sq, np.ones(k)]
            sv.free(); del sv, ps, Zu
            ps, Zu, fi = m.factor_pardiso(Z, True, over=ZPARM, scale=sZ); sv = _Scaled(Solver(ps, Zu), sZ)
        del Z; self.ps = sv
        cert = dict(delta=float(dc), npos=int(fi['npos']), nneg=int(fi['nneg']), perturbed=int(fi['perturbed']), expect_nneg=int(n),
                    expect_npos=int(nu + k), t_fact=fi['t_fact'])
        if first is not None:                                            # int7: recorded only when the frame's factor was taken
            cert.update(scale='frame', first_factor=first)
        cert['certified'] = bool(cert['perturbed'] == 0 and cert['nneg'] == n and cert['npos'] == nu + k)
        rec['factor_Z'] = dict(n=int(nu + n + k), npos=int(fi['npos']), nneg=int(fi['nneg']), perturbed=int(fi['perturbed']),
                               nnz_fact=int(fi['nnz_fact']), peak_kb=int(fi['peak_kb']), t_fact=fi['t_fact'], delta=float(dc))
        if first is not None:
            rec['factor_Z']['scale'] = 'frame'
        rec['certificate'] = cert
        lam, vec, it = self._lam_min(cert['certified'])
        rho_res = self._residual(lam, vec)
        floor = dc + rho_res
        rec.update(rho_N=rho_N, rho_sym=rho_sym, rho_res=rho_res, rho_chol_apriori=rho_chol, rho_rep=0.0, u=uf, lam_min=lam, lam_iter=it,
                   floor=floor, floor_apriori=floor, lam_over_floor=lam / floor, lam_over_floor_apriori=lam / floor, min_pivot=None)
        definite = bool(cert['certified'] and lam > floor)
        rec['definite'] = definite; rec['solve_refine'] = dict(n_ref=self.nref, omega_max=self.omega)
        if not definite:
            a = np.abs(vec); o = np.argsort(-a); cs = np.cumsum(a[o] ** 2) / (a ** 2).sum(); nk = int(np.searchsorted(cs, 0.99) + 1)
            rec['rows'] = [int(i) for i in o[:min(nk, 24)]]; rec['rows_share'] = [float(a[i] ** 2 / (a ** 2).sum()) for i in o[:min(nk, 24)]]
            rec['n_rows_99'] = nk; self.rec = rec
            if stop:
                self.free()
                raise IndefiniteFactor('the deflated Schur operator is not definite at its floor: least eigenvalue %.3e, floor %.3e, certificate %s; '
                                       'an undeclared null on %d live rows (largest: %s)' % (lam, floor, cert['certified'], nk, rec['rows'][:8]), rec)
        self.R = True; self.rec = rec

    # -- the operator, matrix-free --------------------------------------------------------------------------------------------
    def _s(self, X):
        """S X = B_l K^-1 B_l^T X + H_l X (physical frame), X (n x c)"""
        Y = self.Bl @ self.sk.solve(np.asarray(self.Bl.T @ X)); return Y + (self.Hl @ X if self.Hl is not None else 0.0)

    def _sh(self, X):
        """Sh X = D^-1/2 S D^-1/2 X"""
        X = np.asarray(X, float); X2 = X if X.ndim == 2 else X[:, None]
        Y = self._s(X2 / self.sq[:, None]) / self.sq[:, None]; return Y if X.ndim == 2 else Y[:, 0]

    def _sa(self, x):
        """Sa x = (Sh + Qy Qy^T) x (Jacobi frame), one vector"""
        return self._sh(x) + self.Qy @ (self.Qy.T @ x)

    def _border(self, delta, d=None):
        """Z (delta = 0) or Z_delta: the (2,2) block -H_l + delta D (d the physical diagonal)"""
        n, nu, k = self.n, self.nu, self.k
        C = -self.Hl if self.Hl is not None else sp.csr_matrix((n, n))
        if delta:
            C = C + sp.diags(delta * d)
        Wb = sp.csr_matrix(self.W) if k else None
        blocks = [[self.Kf, self.Bl.T, None], [self.Bl, C, Wb], [None, Wb.T if k else None, sp.eye(k) if k else None]]
        if not k:
            blocks = [r[:2] for r in blocks[:2]]
        return sp.bmat(blocks, format='csr')

    def _zmul(self, x, shifted):
        """Z_delta_c x (shifted) or Z x (delta 0: the p block's diagonal less delta_c D)"""
        nu, n = self.nu, self.n; xu, xp, xy = x[:nu], x[nu:nu + n], x[nu + n:]
        yu = self.Kf @ xu + self.Bl.T @ xp
        yp = self.Bl @ xu + (-(self.Hl @ xp) if self.Hl is not None else 0.0) + (self.W @ xy if self.k else 0.0)
        if shifted:
            yp = yp + (self.dsh * xp.T).T
        parts = [yu, yp] + ([self.W.T @ xp + xy] if self.k else [])
        return np.concatenate(parts, axis=0)

    def _solve_z(self, rhs, shifted=False):
        """Z x = rhs (shifted: Z_delta_c x = rhs) with the factor of Z_delta_c, refined on that matrix while the componentwise
        backward error stands above REF_TOL u (stops on stagnation). On Z at delta 0 the shift's own error contracts by about
        delta_c / lambda_min a step"""
        u = np.finfo(float).eps / 2; x = self.ps.solve(rhs); om_prev = np.inf
        for it in range(REF_MAX + 1):
            r = rhs - self._zmul(x, shifted); den = self.aZ @ np.abs(x) + np.abs(rhs); om = float((np.abs(r) / np.maximum(den, 1e-300)).max())
            if it == 0:
                self.omega = max(self.omega, om)                         # the factor's own backward error, before refinement
            if om <= REF_TOL * u or om > 0.5 * om_prev or it == REF_MAX:
                break
            x = x + self.ps.solve(r); self.nref += 1; om_prev = om
        return x

    def _sa_inv(self, x, shifted=True):
        """(Sa - delta_c)^-1 x (shifted) or Sa^-1 x (Jacobi frame): D^1/2 (S_a - delta_c D)^-1 D^1/2 x, the p block of
        Z_delta_c^-1 [0; -D^1/2 x; 0]"""
        x = np.asarray(x, float).ravel(); rhs = np.zeros(self.nz); rhs[self.nu:self.nu + self.n] = -(self.sq * x)
        return self.sq * self._solve_z(rhs, shifted)[self.nu:self.nu + self.n]

    def _lam_min(self, certified):
        """the least eigenvalue of Sa and its eigenvector by shift-invert Lanczos about delta_c (ARPACK, the dense route's start
        vector and tol 0, a basis of NCV): mu the largest algebraic of (Sa - delta_c)^-1 when certified (every eigenvalue above the shift), the
        largest magnitude otherwise (the eigenpair nearest the shift, as the dense route's eigh names its rows); lam = delta_c + 1/mu"""
        from scipy.sparse.linalg import LinearOperator, eigsh
        n = self.n; cnt = [0]

        def inv(x):
            cnt[0] += 1; return self._sa_inv(x)
        if n <= 2:
            A = np.stack([self._sa(e) for e in np.eye(n)], 1); w, V = np.linalg.eigh(0.5 * (A + A.T)); return float(w[0]), V[:, 0], 0
        v0 = np.random.default_rng(5).standard_normal(n)
        mu, V = eigsh(LinearOperator((n, n), matvec=inv, dtype=float), k=1, which='LA' if certified else 'LM', v0=v0, tol=0.0,
                      ncv=min(n - 1, NCV))
        return float(self.dc + 1.0 / mu[0]), V[:, 0], cnt[0]

    def _residual(self, lam, v):
        """the eigenpair's a-posteriori bound, through Z (K's factor may be gone): with w = (Sa - delta_c)^-1 v and mu = 1 / (lam -
        delta_c), r = ||w - mu v|| puts an eigenvalue of the inverse within r of mu, so one of Sa within r / (mu (mu - r)) of lam
        (infinite when r >= |mu|)"""
        v = v / np.linalg.norm(v); mu = 1.0 / (lam - self.dc); w = self._sa_inv(v)
        r = float(np.linalg.norm(w - mu * v)); am = abs(mu)
        return float(r / (am * (am - r))) if r < am else float('inf')

    def _asym(self, pairs=2):
        """the applied operator's asymmetry: max |x^T Sh y - y^T Sh x| / (|x| |y|) over fixed random pairs"""
        rg = np.random.default_rng(840); X = rg.standard_normal((self.n, 2 * pairs)); SX = self._sh(X); out = 0.0
        for j in range(pairs):
            x, y = X[:, 2 * j], X[:, 2 * j + 1]
            out = max(out, abs(x @ SX[:, 2 * j + 1] - y @ SX[:, 2 * j]) / (np.linalg.norm(x) * np.linalg.norm(y)))
        return float(out)

    def solve_saddle(self, rf, rc):
        """the held saddle's step through Z alone: K u + B_l^T p = rf, B_l u - H_l p = rc on the deflated operator, i.e. p = S_a^-1
        (B_l K^-1 rf - rc), u = K^-1 (rf - B_l^T p) (contract.held_solve's one(), without K's factor); rf (n_u, ...), rc (n, ...)"""
        rf = np.asarray(rf, float); rc = np.asarray(rc, float); one = rf.ndim == 1
        R2 = rf[:, None] if one else rf; C2 = rc[:, None] if one else rc
        rhs = np.zeros((self.nz, R2.shape[1])); rhs[:self.nu] = R2; rhs[self.nu:self.nu + self.n] = C2
        x = self._solve_z(rhs); u, p = x[:self.nu], x[self.nu:self.nu + self.n]
        return (u[:, 0], p[:, 0]) if one else (u, p)

    def solve(self, r):
        """p = S_a^-1 r (physical frame; r: kept rows, one or more columns)"""
        r = np.asarray(r, float); r2 = r if r.ndim == 2 else r[:, None]
        rhs = np.zeros((self.nz, r2.shape[1])); rhs[self.nu:self.nu + self.n] = -r2
        p = self._solve_z(rhs)[self.nu:self.nu + self.n]; return p if r.ndim == 2 else p[:, 0]

    def free(self):
        if self.ps is not None:
            self.ps.free(); self.ps = None
