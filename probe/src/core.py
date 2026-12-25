"""core.py: spectral selection of a coarse space for A_r = K + r B'B given as leaf pieces, block interiors eliminated (form S) or not (form V).
Generic in the dimension: a leaf is (unknowns, its own K piece, its own rows); a block is a set of leaves. The functions below the class are
unchanged copies of the 2-D file's."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl

def edges(lo, hi, H):
    k = max(1, round((hi - lo) / H)); return [lo + round(i * (hi - lo) / k) for i in range(k + 1)]
def nsteps(lo, hi, tol=1e-8):
    c = hi / lo; return int(np.ceil(np.arccosh(1 / tol) / np.arccosh((c + 1) / (c - 1)))) if c > 1 + 1e-12 else 1

class Pieces:
    def __init__(s, n, leaf, key, Kg, Bn):
        """leaf: list of (unknowns, K piece, rows piece); key: block label of each leaf; Kg, Bn: the assembled K and rows (for the reference)"""
        s.n = n; s.leaf = leaf; s.Bn = Bn; s.K = Kg; grp = {}
        for c, k in enumerate(key): grp.setdefault(k, []).append(c)
        s.blocks = []; s.mult = np.zeros(n, int)
        for k, cs in sorted(grp.items()):
            S = np.unique(np.concatenate([leaf[c][0] for c in cs])); s.mult[S] += 1; s.blocks.append(dict(ab=k, leaves=cs, S=S))
        assert s.mult.min() >= 1
        s.G = np.flatnonzero(s.mult > 1); s.gid = np.full(n, -1); s.gid[s.G] = np.arange(len(s.G))
    def colours(s):
        """greedy colouring of the patches of form S: two patches may share a colour if no block touches both"""
        nb = len(s.blocks); T = sp.lil_matrix((nb, s.n))
        for i, bl in enumerate(s.blocks): T[i, bl['S'][s.mult[bl['S']] > 1]] = 1
        T = T.tocsr(); C = ((T @ T.T) > 0).astype(int); Adj = ((C @ C.T) > 0).tolil(); col = -np.ones(nb, int)
        for i in np.argsort(-np.asarray(Adj.sum(1)).ravel()):
            used = {col[j] for j in Adj.rows[i] if j != i}; k = 0
            while k in used: k += 1
            col[i] = k
        return int(col.max() + 1), int(np.asarray(C.sum(1)).max())
    def build(s, r, dense=False):
        """A_r as a sum of leaf pieces; every block's own matrix, its interior factor, its Schur complement on the shared unknowns"""
        n = s.n; R, C, V = [], [], []; loc = np.full(n, -1)
        for bl in s.blocks:
            S = bl['S']; loc[S] = np.arange(len(S)); N = np.zeros((len(S), len(S)))
            for c in bl['leaves']:
                d, Ke, Bc = s.leaf[c]; E = Ke + r * (Bc.T @ Bc); N[np.ix_(loc[d], loc[d])] += E
            N = (N + N.T) / 2; bl['N'] = N; i, j = np.nonzero(N); R.append(S[i]); C.append(S[j]); V.append(N[i, j])
            I = np.flatnonzero(s.mult[S] == 1); g = np.flatnonzero(s.mult[S] > 1); bl['I'] = I; bl['g'] = g
            if len(I): cf = sl.cho_factor(N[np.ix_(I, I)]); X = sl.cho_solve(cf, N[np.ix_(I, g)]); Sc = N[np.ix_(g, g)] - N[np.ix_(g, I)] @ X
            else: cf = None; X = np.zeros((0, len(g))); Sc = N[np.ix_(g, g)]
            bl.update(cf=cf, X=X, Sc=(Sc + Sc.T) / 2)
        s.A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (n, n)); s.Ad = s.A.toarray() if dense else None
        m = len(s.G); s.Sg = np.zeros((m, m))
        for bl in s.blocks: k = s.gid[bl['S'][bl['g']]]; s.Sg[np.ix_(k, k)] += bl['Sc']
    def patches(s, form):
        out = []
        for bl in s.blocks:
            if form == 'V': S = bl['S']; D = 1. / s.mult[S]; Ai = s.A[S][:, S].toarray(); N = bl['N']; idx = S
            else:
                if not len(bl['g']): continue
                S = bl['S'][bl['g']]; idx = s.gid[S]; D = 1. / s.mult[S]; Ai = s.Sg[np.ix_(idx, idx)]; N = bl['Sc']
            Ai = (Ai + Ai.T) / 2; DAD = D[:, None] * Ai * D; p = dict(idx=idx, D=D, Ai=Ai, N=N, DAD=DAD, ab=bl['ab'])
            try: th, W = sl.eigh(DAD, N + DAD); p.update(th=th, W=W, fail=None)
            except Exception as E: p.update(th=np.zeros(0), W=np.zeros((len(idx), 0)), fail=repr(E)[:80])
            out.append(p)
        return out

def pick(P, m, tau, mode='tau', plant=1.):
    """coarse columns; and each patch's own re-check: the largest lam on the complement of what it kept"""
    cols = []; info = []
    for p in P:
        th = p['th']; lam = th / np.maximum(1 - th, 1e-300) * plant; kp = np.flatnonzero(lam > tau) if mode != 'none' else np.zeros(0, int)
        C = np.zeros((m, len(kp))); C[p['idx']] = p['D'][:, None] * p['W'][:, kp]; cols.append(C); chk = None
        if p['fail'] is None and len(p['idx']) > len(kp):
            Bm = p['N'] + p['DAD']; Y = sl.null_space((Bm @ p['W'][:, kp]).T) if len(kp) else np.eye(len(p['idx']))
            t2 = sl.eigh(Y.T @ p['DAD'] @ Y, Y.T @ Bm @ Y, eigvals_only=True)[-1]; chk = float(t2 / max(1 - t2, 1e-300))
        info.append(dict(n=len(p['idx']), kept=len(kp), inf=int((th > 1 - 1e-9).sum()), big=int((lam > 1e3 * tau).sum()), recheck=chk, fail=p['fail']))
    return (np.concatenate(cols, 1) if cols else np.zeros((m, 0))), info

def precond(A, P, C, nn=False):
    """Q + (1 - QA) M1 (1 - AQ): exact coarse solve, exact patch solves (nn: weighted pseudo-inverses of the pieces instead)"""
    m = len(A); M1 = np.zeros((m, m)); bad = 0
    for p in P:
        k = p['idx']
        if nn: w, U = np.linalg.eigh(p['N']); ok = w > 1e-10 * w[-1]; Xi = (U[:, ok] / w[ok]) @ U[:, ok].T; Xi = p['D'][:, None] * Xi * p['D']
        else:
            try: Xi = sl.cho_solve(sl.cho_factor(p['Ai']), np.eye(len(k)))
            except Exception: bad += 1; Xi = np.linalg.pinv(p['Ai'], hermitian=True)
        M1[np.ix_(k, k)] += Xi
    if not C.shape[1]: return M1, 0, bad
    Qc, Rc = np.linalg.qr(C); dg = abs(np.diag(Rc)); rk = int((dg > 1e-10 * dg.max()).sum()); E = Qc.T @ A @ Qc; Ei = np.linalg.pinv((E + E.T) / 2, hermitian=True, rcond=1e-13)
    Pm = np.eye(m) - Qc @ (Ei @ (A @ Qc).T); return Qc @ Ei @ Qc.T + Pm @ M1 @ Pm.T, rk, bad

def spectrum(A, M):
    try: L = np.linalg.cholesky(A); return np.linalg.eigvalsh(L.T @ ((M + M.T) / 2) @ L), 'chol'
    except np.linalg.LinAlgError: ev = np.linalg.eigvals(M @ A); return np.sort(ev.real), 'general, imag %.1e' % abs(ev.imag).max()
def cg(A, M, tol=1e-8, seed=1, kmax=2000):
    rng = np.random.default_rng(seed); xs = rng.standard_normal(len(A)); b = A @ xs; x = np.zeros(len(A)); r = b.copy(); z = M @ r; p = z.copy(); e0 = xs @ b; rz = r @ z
    for k in range(1, kmax + 1):
        Ap = A @ p; al = rz / (p @ Ap); x += al * p; r -= al * Ap; e = x - xs
        if e @ (A @ e) <= tol ** 2 * e0: return k
        z = M @ r; rz, old = r @ z, rz; p = z + rz / old * p
    return -1
def cheb(A, M, b, lo, hi, N):
    """N steps of the fixed polynomial for A x = b on [lo, hi], zero start"""
    th = (hi + lo) / 2; de = (hi - lo) / 2; s1 = th / de; rho = 1 / s1; x = np.zeros(len(b)); r = b.copy(); d = M @ r / th
    for k in range(N):
        x += d; r -= A @ d; rn = 1 / (2 * s1 - rho); d = rn * rho * d + 2 * rn / de * (M @ r); rho = rn
    return x

def chain(s, r, M, lo, hi, ref, tol=1e-8):
    """the multiplier loop with the count fixed beforehand: outer loops from r mu, inner steps of the fixed polynomial on the shared unknowns"""
    f, us, mu, ef = ref; n = s.n; Bn = s.Bn; rho = 1 / (1 + r * mu); nout = max(1, int(np.ceil(np.log(2 / tol) / np.log1p(r * mu)))); G = s.G; K = s.K
    def inner(res, N):
        """A_r d = res: interiors eliminated block by block, N fixed steps on the shared unknowns (N < 0: dense direct solve there)"""
        g = res[G].copy(); y = np.zeros(n)
        for bl in s.blocks:
            if bl['cf'] is None: continue
            I = bl['S'][bl['I']]; y[I] = sl.cho_solve(bl['cf'], res[I]); g[s.gid[bl['S'][bl['g']]]] -= bl['X'].T @ res[I]
        xg = cheb(s.Sg, M, g, lo, hi, N) if N >= 0 else np.linalg.solve(s.Sg, g); d = np.zeros(n); d[G] = xg
        for bl in s.blocks:
            if bl['cf'] is None: continue
            I = bl['S'][bl['I']]; d[I] = y[I] - bl['X'] @ xg[s.gid[bl['S'][bl['g']]]]
        return d
    out = {}
    for name in ('exact', 'fixed'):
        u = np.zeros(n); lam = np.zeros(Bn.shape[0]); errs = []; rows = []; Ns = []
        for k in range(nout + 2):
            N = -1 if name == 'exact' else nsteps(lo, hi, min(.5, tol / 4 if k == 0 else tol / 4 / rho ** (k - .5)))
            if k >= nout and name == 'fixed': N = nsteps(lo, hi, .5)
            u = u + inner(f - Bn.T @ lam - s.A @ u, N); lam = lam + r * (Bn @ u); e = u - us; errs.append(float(np.sqrt(e @ (K @ e)) / ef)); rows.append(float(np.linalg.norm(Bn @ u))); Ns.append(N)
        out[name] = dict(err=errs, rows=rows, N=Ns)
    out.update(nout=nout, rho=rho, total=int(sum(out['fixed']['N'][:nout])), err_at_nout=out['fixed']['err'][nout - 1], exact_at_nout=out['exact']['err'][nout - 1], bound_ok=bool(all(out['exact']['err'][k] <= rho ** (k + 1) * (1 + 1e-6) + 1e-11 for k in range(nout))))
    return out

def reference(s, seed=7):
    """direct solve of K u + B'l = f, B u = 0 for a random load; mu = least non-zero value of B K^-1 B'"""
    K = s.K.toarray(); cf = sl.cho_factor(K); Bd = s.Bn.toarray(); KB = sl.cho_solve(cf, Bd.T); Sb = Bd @ KB; Sb = (Sb + Sb.T) / 2; w, U = np.linalg.eigh(Sb); ok = w > 1e-9 * w[-1]
    f = np.random.default_rng(seed).standard_normal(s.n); uf = sl.cho_solve(cf, f); l = (U[:, ok] / w[ok]) @ (U[:, ok].T @ (Bd @ uf)); us = uf - KB @ l
    return (f, us, float(w[ok][0]), float(np.sqrt(f @ uf))), dict(mu=float(w[ok][0]), mu_top=float(w[-1]), nullB=int((~ok).sum()), mu5=w[ok][:5].tolist(), ref_rows=float(np.linalg.norm(Bd @ us)), ustar=float(np.sqrt(us @ (s.K @ us)) / np.sqrt(f @ uf)))

