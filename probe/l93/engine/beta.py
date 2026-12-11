"""beta (lead85, wave 84 E8): the inf-sup read beta_sum of the held Schur operator in two norms, with the read mass taken with the
hold. Ported from hold84's driver (an/h84.py: pmass_full, beta_route, run_beta), whose norm B was the plain read mass: at gate 1's
q10 that mass is not positive definite at rounding (potrf pivot 851, a dying M Q1 row with theta 1.98e-10 whose read-mass
diagonal is itself rounding-negative), so q10 could not be read in B (GATE1_W84 E8).

The read (beta_route, hold84's arithmetic): the lowest generalised eigenvalues of S p = lambda N p on the rows `keep` (one whole
outside P0 row pinned), beta = sqrt(lambda); the leading lambda / lambda_top < 1e-10 are functional nulls; beta_sum is the first
beta past them. Norms (N):
- 'A': the read mass plus the mass-scaled hold, sigma-free, Mp + H_p(Mp0) (hold84's norm A);
- 'B' (lead85, the build): the read mass with the hold, Mp + sigma H_p(Mp0): the constraint hold's own rows and weights at the
  operator's sigma, scaled by the uncut pressure-mass diagonal Mp0 in place of the uncut Schur diagonal. A dying row then carries
  the same sigma-share in S and in N, so no row is judged by the plain operator or the plain mass alone. No row is eliminated;
- 'B_plain' (the control, hold84's norm B): the plain read mass, its zero rows eliminated from S by their Schur complement.
A mass that is not positive definite is a recorded verdict (readable False, potrf's info and the DG row), never a crash."""
import time
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import scipy.sparse.linalg as spl
from scipy.linalg import lapack

KB = 30


def read_mass(G, Q):
    """the read pressure mass in the DG layout, every row (dead rows zero): M's Q1 + P0 on the outside parts, R's local DG mass
    (hold84's pmass_full, unchanged)"""
    from .adjoint import Gp
    o2 = Q['o2']; Gm = Gp(G)[:o2][:, :o2]; D = Q['D']
    ph = np.concatenate([np.ones(D['xq'].shape[:2] + (1,)), np.einsum('eij,eqj->eqi', D['W'], D['xq'] - D['c'][:, None])], 2) / np.sqrt(D['V'])[:, None, None]
    Gl = np.einsum('eq,eqi,eqj->eij', D['w0'], ph, ph)
    return sp.block_diag([Gm, sp.block_diag(list(Gl))]).tocsr()


def potrf_verdict(N):
    """an unpivoted Cholesky of a dense SPD candidate: info (0, or the failing leading minor, 1-based) and the failing pivot; and,
    when it completes, the least pivot U_kk^2 against the rounding floor n u d_max (a pivot at or under it is a null at rounding,
    whatever its sign: gate 1's q10 row was -4.8e-26 of d_max, and the same row in another summation order is as likely +).
    definite iff potrf completes and every pivot stands above the floor"""
    n = N.shape[0]; d_max = float(np.diag(N).max()); N0 = np.diag(N).copy()
    c_, info = lapack.dpotrf(N, lower=0, clean=0); rec = dict(potrf_info=int(info), d_max=d_max, floor_rel=float(n * np.finfo(float).eps / 2))
    if info > 0:
        k = info - 1; Uk = np.triu(c_[:k, :k]); y = sla.solve_triangular(Uk, N[:k, k], trans='T', check_finite=False)
        rec.update(failing_index=k, failing_pivot=float(N[k, k] - y @ y), failing_diag=float(N0[k]), definite=False, why='potrf stopped')
        return rec
    piv = np.diag(c_) ** 2; k = int(np.argmin(piv)); rec.update(min_pivot_rel=float(piv[k] / d_max), min_pivot_index=k, min_pivot_diag=float(N0[k]))
    rec['definite'] = bool(piv[k] > rec['floor_rel'] * d_max)
    if not rec['definite']:
        rec.update(failing_index=k, failing_pivot=float(piv[k]), failing_diag=float(N0[k]), why='a pivot at the rounding floor')
    return rec


def beta_route(St, Nm, keep, elim, cls, dup=None):
    """hold84's beta_route on rows keep; elim: rows whose norm diagonal is zero are eliminated from S by its Schur complement (the
    plain read mass). dup: index into keep of a row planted as a duplicate (the control). A norm that does not factor returns
    readable False with potrf's verdict (the row, mapped back to the DG layout)"""
    S = St[np.ix_(keep, keep)]; N = Nm[keep][:, keep].toarray(); c_ = {k: v[keep] for k, v in cls.items()}; rows = np.asarray(keep)
    n_elim = 0
    if elim:
        z = np.diag(N) == 0; l_ = ~z; n_elim = int(z.sum())
        if z.any():
            Szz = S[np.ix_(z, z)]; Slz = S[np.ix_(l_, z)]; S = S[np.ix_(l_, l_)] - Slz @ np.linalg.pinv(Szz, rcond=1e-14, hermitian=True) @ Slz.T
            N = N[np.ix_(l_, l_)]; c_ = {k: v[l_] for k, v in c_.items()}; rows = rows[l_]
            if dup is not None:
                dup = int(np.nonzero(np.nonzero(l_)[0] == dup)[0][0])
    if dup is not None:
        n = S.shape[0]; j = dup; Sd = np.empty((n + 1, n + 1)); Sd[:n, :n] = S; Sd[:n, n] = S[:, j]; Sd[n, :n] = S[j]; Sd[n, n] = S[j, j]
        Nd = np.zeros((n + 1, n + 1)); Nd[:n, :n] = N; Nd[n, n] = N[j, j]; S, N = Sd, Nd; c_ = {k: np.r_[v, v[j]] for k, v in c_.items()}
        rows = np.r_[rows, rows[j]]
    n = S.shape[0]; S = 0.5 * (S + S.T)
    pv = potrf_verdict(N.copy())
    if not pv['definite']:
        k = pv['failing_index']; pv['failing_row'] = int(rows[k]); pv['failing_cls'] = [nm for nm, x in c_.items() if x[k]]
        return dict(n=int(n), n_elim=n_elim, readable=False, mass=pv)
    Nc = sla.cho_factor(N, check_finite=False)
    Minv = spl.LinearOperator((n, n), matvec=lambda v: sla.cho_solve(Nc, v, check_finite=False), dtype=float)
    from .selfhold import dlmax
    ltop = dlmax(S, M=N, Minv=Minv); dl = 1e-12 * ltop; C = sla.cho_factor(S + dl * N, check_finite=False)
    op = spl.LinearOperator((n, n), matvec=lambda v: sla.cho_solve(C, v, check_finite=False), dtype=float)
    lam, V = spl.eigsh(S, k=KB, M=N, sigma=-dl, which='LM', OPinv=op, tol=1e-12); o = np.argsort(lam); lam, V = lam[o], V[:, o]
    nf = int((lam / ltop < 1e-10).sum()); beta = np.sqrt(np.clip(lam, 0, None)); v = V[:, nf] if nf < KB else V[:, -1]
    sh = {k: round(float((v[x] ** 2).sum() / (v ** 2).sum()), 4) for k, x in c_.items()}
    return dict(n=int(n), n_elim=n_elim, readable=True, mass=pv, n_fun_null=nf, beta_least=[float(x) for x in beta],
                beta_sum=float(beta[nf]) if nf < KB else None, beta_top=float(np.sqrt(ltop)), ln_shares=sh)


def norms(G, Q, b, mco, bco, sigma, which=('A', 'B', 'B_plain')):
    """the read's norms: name -> (N, elim). 'A' sigma-free; 'B' the held read mass at sigma (the build); 'B_plain' the control"""
    from .selfhold import shold_p, gtab
    Mp = read_mass(G, Q); Mp0 = gtab(G.M, b, mco, bco)[1]; HpM, _ = shold_p(G, Q, Mp0); out = {}
    for nm in which:
        if nm == 'A':
            out[nm] = ((Mp + HpM).tocsr(), False)
        elif nm == 'B':
            out[nm] = ((Mp + float(sigma) * HpM).tocsr(), False)
        elif nm == 'B_plain':
            out[nm] = (Mp, True)
        else:
            raise ValueError('norm %r: A, B or B_plain' % (nm,))
    return out


def pin_row(G, Q):
    """one P0 row of a whole outside M cell (hold84's pin: removes M's constant)"""
    return Q['o1'] + int(np.nonzero(G.status == 0)[0][0])


def held_schur(A, h, Q, sig):
    """S0 = B K^-1 B^T on the rows of B (dense), K = A['K'] + sigma H_u (the velocity hold), on the free dofs with a nonzero
    diagonal (hold84's run_beta); with the factor's inertia"""
    from .adjoint import schur
    from .hold import hmat, sym
    fr = ~A['dir']; B = Q['B']; K = (A['K'] + hmat(h, h['wK'], sig)).tocsr(); f_ = fr & (np.abs(K.diagonal()) > 0)
    t0 = time.time(); S0, inf = schur(sym(K, f_), B[:, f_].tocsr()); inf['t'] = round(time.time() - t0, 1)
    return S0, inf
