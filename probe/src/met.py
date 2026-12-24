"""met.py (S3F): row metrics (what the iteration divides the rows by) and block arrangements. None changes a row or the solution; each is a fixed linear SPD map on the rows.
 alive : S3E's (lf.metric_alive): per leaf (B Z B')^-1, Z the inverse of H on the unknowns alive on the leaf. The CONTROL of every device here.
 nb    : the same with Z the inverse of H on the unknowns alive on the leaf and on every leaf that shares an unknown with it.
 bfd   : r I + (B diag(K)^-1 B')^+ : the exact Schur complement of the system whose velocity block is diag(K) + r B'B.
 bfp   : r I + (B Kh B')^+, Kh = sum over leaves of W Z_K W, Z_K the inverse of K on the unknowns alive on the leaf, W = 1 / sqrt(number of leaves the unknown is alive on).
 The row solve with Lam = B Kh B' is done exactly here (dense for small cases, CG to 1e-12 otherwise): a diagnosis of the metric, not of its solver."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, time
import fd, lf

def blockmp(S, Rb): return lambda p: S.proj(np.einsum('cij,cj->ci', Rb, S.proj(p).reshape(-1, 4)).ravel())

def alive_sets(S, Lf):
    Kr = Lf.D[:Lf.nk].tocsr(); return [np.unique(Kr.indices[Kr.indptr[81 * e]:Kr.indptr[81 * e + 81]]).astype(np.int64) for e in range(S.nrow // 4)]

def metric_nb(S, Lf):
    al = alive_sets(S, Lf); ne = len(al); Bc = Lf.B.tocsr(); own = [[] for _ in range(Lf.n)]; Rb = np.zeros((ne, 4, 4)); nmax = 0; tot = 0
    for e, q in enumerate(al):
        for u in q: own[u].append(e)
    for e in range(ne):
        if len(al[e]) == 0: continue
        nbr = sorted(set(l for u in al[e] for l in own[u])); q = np.unique(np.concatenate([al[l] for l in nbr])); nmax = max(nmax, len(q)); tot += len(q); B4 = Bc[4 * e:4 * e + 4]
        W = fd.patch_T(Lf.D, q)[0].T @ B4[:, q].toarray().T; nz = np.flatnonzero((W**2).sum(0) > 0); Rw = np.linalg.qr(W[:, nz], mode='r'); Ti = sla.solve_triangular(Rw, np.eye(len(nz)), check_finite=False); Rb[e][np.ix_(nz, nz)] = Ti @ Ti.T
    return Rb, dict(nmax=int(nmax), nmean=tot / ne)

def lam(S, Lf, kind):
    """the sparse row matrix Lam = B Kh B'"""
    B = Lf.B.tocsr(); nrow = B.shape[0]
    if kind == 'diag': return (B @ sp.diags(1 / Lf.kdiag) @ B.T).tocsr(), {}
    al = alive_sets(S, Lf); cnt = np.zeros(Lf.n)
    if kind == 'node':                                                    # bfn: the leaves' own patches AND S3E's node patches at the regions' surfaces (lf.node_patches), each distinct set once
        seen = set(tuple(q.tolist()) for q in al); extra = [q for q in lf.node_patches(S, Lf) if tuple(q.tolist()) not in seen]; al = al + extra
    for q in al: cnt[q] += 1
    w = 1 / np.sqrt(np.maximum(cnt, 1)); Kc = Lf.D[:Lf.nk].tocsc(); Kc.sort_indices(); Bcsc = B.tocsc(); L = sp.csr_matrix((nrow, nrow)); R, C, V = [], [], []; n = 0; pmin = 1.
    for e, q in enumerate(al):
        if len(q) == 0: continue
        T, pm = fd.patch_T(Kc, q); pmin = min(pmin, pm); Bq = Bcsc[:, q].tocsr(); rr = np.flatnonzero(np.diff(Bq.indptr)); G = T.T @ (w[q][:, None] * Bq[rr].toarray().T); blk = G.T @ G
        R.append(np.repeat(rr, len(rr))); C.append(np.tile(rr, len(rr))); V.append(blk.ravel()); n += len(rr)**2
        if n > 2e7: L = L + sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (nrow, nrow)); R, C, V = [], [], []; n = 0
    if n: L = L + sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (nrow, nrow))
    return L.tocsr(), dict(patch_pivot_min=float(pmin), npatch=len(al), patch_max=int(max(len(q) for q in al)))

def metric_bf(S, Lf, r, kind, dense_max=12000, tol=1e-12, local=False):
    t = time.time(); L, info = lam(S, Lf, kind)
    if local: L = L.multiply(sp.kron(sp.identity(L.shape[0] // 4), np.ones((4, 4)))).tocsr()             # the CONTROL bfb: each leaf's own 4 x 4 block of Lam only, no coupling between leaves
    L = L.tocsr(); nrow = L.shape[0]; d = L.diagonal(); act = np.flatnonzero(d > 0); mask = np.zeros(nrow); mask[act] = 1; sc = np.zeros(nrow); sc[act] = 1 / np.sqrt(d[act])
    info.update(nrow=nrow, nact=len(act), nnz=int(L.nnz), diag_min=float(d[act].min()), diag_max=float(d.max()), null=float(np.linalg.norm(L @ S.one) / np.linalg.norm(d * S.one)), t_lam=time.time() - t); cnt = [0, 0]
    if len(act) <= dense_max:
        Ls = (sp.diags(sc) @ L @ sp.diags(sc))[act][:, act].toarray(); Ls = (Ls + Ls.T) / 2; o = S.one[act] / sc[act]; o = o / np.linalg.norm(o); cf = sla.cho_factor(Ls + np.outer(o, o)); info['dense'] = 1
        def solve(y):
            x = np.zeros(nrow); x[act] = sc[act] * sla.cho_solve(cf, sc[act] * y[act]); return x
    else:
        Ls = (sp.diags(sc) @ L @ sp.diags(sc)).tocsr(); info['dense'] = 0
        on = np.zeros(nrow); on[act] = S.one[act] / sc[act]; on /= np.linalg.norm(on)                      # the (near) null vector in scaled coordinates
        def solve(y):
            b = sc * y; b = b - on * (on @ b); x = np.zeros(nrow); rr = b.copy(); z = rr.copy(); p = z.copy(); rz = rr @ z; nb = np.linalg.norm(b)
            for k in range(5000):
                q = Ls @ p; al_ = rz / (p @ q); x += al_ * p; rr -= al_ * q
                if np.linalg.norm(rr) < tol * nb: break
                rn = rr @ rr; p = rr + (rn / rz) * p; rz = rn
            cnt[0] += k + 1; cnt[1] += 1; return sc * x
    info['cg'] = cnt
    return (lambda p: S.proj(r * mask * S.proj(p) + S.proj(solve(mask * S.proj(p))))), info

def make(name, S, Lf, r):
    if name == 'alive':
        Rb, nmax = lf.metric_alive(S, Lf); return blockmp(S, Rb), dict(nmax=int(nmax))
    if name == 'nb':
        Rb, info = metric_nb(S, Lf); return blockmp(S, Rb), info
    if name == 'bfd': return metric_bf(S, Lf, r, 'diag')
    if name == 'bfp': return metric_bf(S, Lf, r, 'patch')
    if name == 'bfn': return metric_bf(S, Lf, r, 'node')
    if name == 'bfb': return metric_bf(S, Lf, r, 'patch', local=True)
    if name.startswith('bfp:'): return metric_bf(S, Lf, r, 'patch', dense_max=0, tol=float(name[4:]))        # the row solve by diagonally scaled CG to this tolerance: NOT a fixed linear map (flexible GMRES only)
    raise ValueError(name)

def tri(kind, Lf, S, cyc, mp):
    """the inverse of a block arrangement for the saddle system [H B'; B 0], C^ = the inverse of the row metric, H^ = the inverse of the cycle:
    diag: [H^ 0; 0 C^] (MINRES's); upper: [H^ B'; 0 -C^]; lower: [H^ 0; B -C^] (one cycle each); sym: [I 0; B H^-1 I][H^ 0; 0 -C^][I H^-1 B'; 0 I] (two cycles)."""
    Bt = lambda p: Lf.Bt @ S.proj(p); B = lambda u: S.proj(Lf.B @ u)
    if kind == 'diag': return lambda v: [cyc(v[0]), mp(v[1])]
    if kind == 'upper':
        def f(v): p = -mp(v[1]); return [cyc(v[0] - Bt(p)), p]
        return f
    if kind == 'lower':
        def f(v): u = cyc(v[0]); return [u, mp(B(u) - v[1])]
        return f
    if kind == 'sym':
        def f(v): u = cyc(v[0]); p = mp(B(u) - v[1]); return [u - cyc(Bt(p)), p]
        return f
    raise ValueError(kind)
