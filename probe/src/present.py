"""cut-cell velocity form: resistance matrix of all rigid motions (and of the swelling pair), unchanged discretisation, on a given tree; optional counts"""
import time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sla
import model as M, space as SP, run as RUN
from scenes import scene, corners, radii, tree_cells, strip
from solve import System, rowdiag
from front import cell_elements, cell_centres

OPT = {**M.OPT, 'K_max': 0, 'levels': 0, 'r0': 4., 'place': 0, 'count': 0, 'strip': 0., 'ends': 0.}


def swell_columns(sc, s, X, F, T, dT):
    """one more fixed motion: surface of body 0 moves out at speed 1, that of body 1 in, the volume kept in total"""
    a, b = sc['swell']; t, d = np.zeros((len(X), 2, 1)), np.zeros((len(X), 2, 2, 1)); R = [q[2] for q in sc['bodies']]
    for i, v in ((a, 1.), (b, -R[a] / R[b])):
        r = (X - s.body[i]['c']) * v / R[i]; t[:, :, 0] += F[2][:, i:i + 1] * r; d[:, :, :, 0] += r[:, :, None] * F[3][:, i][:, None]
        for k in (0, 1): d[:, k, k, 0] += F[2][:, i] * v / R[i]
    return np.concatenate([T, t], 2), np.concatenate([dT, d], 3)


def solve(name, pose, plant=1., **kw):
    opt = {**OPT, **kw}; t0 = time.time(); SP.WAY, SP.ARM, SP.ZERO, SP.FILMQ, SP.HOOK, SP.SEE = (4, 3, 1), 'B0', 1, 0, None, None
    sc = scene(name, plant); s = M.Scene(sc['case'], pose, opt); g = s.geom(); P, _ = corners(sc, s.f); h = opt['h']
    C = s.cells(ext=(s.lo - 1, s.hi + 1)) if opt['place'] else tree_cells(s, h, P, radii(opt['r0'], h, opt['levels']) if len(P) else (), strip(sc, s.f, opt))
    tr = SP.Tree(C, h); X, W, leaf, mat, F = SP.quadrature(tr, g, opt['qtol'], int(opt['ng'])); o = s.ops(tr, g, X, W, leaf, mat, F); X, W = o.X, o.W
    B, m, pb = M.o_rows(s, tr, g, o, np.zeros(len(W), int))
    if sc['swell']:                                                      # the rows of the added motion, by its divergence over every piece
        o.T, o.dT = swell_columns(sc, s, X, o.F, o.T, o.dT); o.nU = o.T.shape[2]; q, i, r, k = o.r; dv = o.dT[q, 0, 0, -1] + o.dT[q, 1, 1, -1]
        b = np.stack([np.bincount(i, W[q] * r[a] * dv, k) for a in range(3)], 1); ar = np.bincount(i, W[q], k); defect = float(b[:, 0].sum()); b[:, 0] -= defect * ar / ar.sum(); b[:, 0] -= b[:, 0].sum() / k      # net volume zero to rounding (integration error spread by area)
        B = sp.hstack([B, sp.csr_matrix(b.reshape(-1, 1))], format='csr')
    n2, nU = 2 * tr.n, o.nU; mu = M.dev(np.full(len(W), opt['mu']))
    el = cell_elements(o, 0 * W, mu); fr = np.ones(n2 + nU, bool); fr[n2:] = False; d = rowdiag(el[0], n2 + nU); A = o.matrix(0 * W, mu).tocsr() if opt['count'] else None
    Tm, m, rl = M.o_metric(B, m, d, fr); B = (Tm @ B).tocsr(); S = System(None, B, m, free=fr, rows=el); S.xr = cell_centres(tr, RUN.leaf_of(o)); a0 = np.zeros((n2 + nU, nU)); a0[n2:] = np.eye(nU)
    rec = dict(points=len(W), width=int(np.diff(o.dp).max() * 2), cells=int(len(tr.lev)), leaves=int(tr.leaf.sum()), levels=int(tr.K), area=float(W.sum()))
    if A is not None: rec.update(counts(A, B, S, n2, opt))
    o.V = o.Gx = o.Gy = o.D = None
    a, p = S.spd(np.zeros((B.shape[0], nU)), a0, None, r=opt['r'], stop=opt['stop'], rows=el); K = -S.react[n2:, :nU]; K = .5 * (K + K.T); nr = s.nr
    Q = np.eye(nU); 
    for i in range(nr): Q[3 * i:3 * i + 2, 3 * i:3 * i + 2] = s.f.Q
    K = Q @ K @ Q.T; keep = [i for i in range(nU) if i != 3 * nr]                       # the wall's own motion is not used
    rec.update(R={'a': K[np.ix_(keep, keep)].tolist()}, unknowns=int(len(S.i)), rows=int(len(S.k)), steps=int(S.iters), stop=bool(S.ok), pivot=float(S.least), wall=round(time.time() - t0, 1)); return rec


def film(name, pose, plant=1., **kw):
    """the same form with the film functions as free functions and film rows (arm d), and without (arm a), from one factorisation"""
    sc = scene(name, plant); t0 = time.time(); R, r = RUN.solve(sc['case'], pose, quint=0, off=0, **kw)
    return dict(R={k: np.asarray(R[k]).tolist() for k in ('a', 'd', 'b')}, unknowns=r['unknowns'], rows=r['rows'], points=r['points'], cells=r['cells'], levels=r['levels'], steps=r['steps_a'], steps_d=r['steps_all'], stop=r['stop_all'], pivot=r['pivot'], extra=8 * len(sc['bodies']), wall=round(time.time() - t0, 1))


def steps(Z, r, method, tols=(1e-6, 1e-8), most=30000):
    """steps of a Krylov iteration until the true residual is under the two tolerances (relative); None if not reached"""
    n, o, q = [0], [None] * len(tols), np.linalg.norm(r)
    def cb(x):
        n[0] += 1; e = np.linalg.norm(Z @ x - r) / q
        for k, t in enumerate(tols):
            if o[k] is None and e < t: o[k] = n[0]
        if o[-1] is not None: raise StopIteration
    try: method(Z, r, rtol=1e-15, maxiter=most, callback=cb)
    except StopIteration: pass
    return o


def counts(A, B, S, n2, opt):
    """numbers touched: entries of the matrices, fill of one factorisation, steps of the plainest iteration (diagonal scaling), condition numbers"""
    D = sp.diags(S.sc); K = (D @ A[S.i][:, S.i] @ D).tocsc(); G = (sp.diags(S.sr) @ B)[S.k][:, S.i] @ D; g = 1 / np.sqrt(np.asarray(G.multiply(G).sum(1)).ravel()); G = (sp.diags(g) @ G).tocsr(); n, m = K.shape[0], G.shape[0]
    Z = sp.bmat([[K, G.T], [G, None]]).tocsr(); r = np.r_[-(D @ (A[S.i][:, n2 + 1])).toarray().ravel(), -g * (S.sr * np.asarray(B[:, n2 + 1].todense()).ravel())[S.k]]
    out = dict(zip(('it6', 'it8'), steps(Z, r, spl.minres)), nnz=int(Z.nnz))
    if n + m < 60000:
        lu = spl.splu((Z + sp.diags(np.r_[np.full(n, 1e-12), np.full(m, -1e-12)])).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); out['fill'] = int(lu.L.nnz)
    if n < 5000:
        w = sla.eigvalsh(K.toarray()); L = sla.cholesky(K.toarray() + 1e-14 * np.eye(n), lower=True); Y = sla.solve_triangular(L, G.toarray().T, lower=True); e = np.linalg.svd(Y, compute_uv=False) ** 2; e0 = e[e > 1e-10 * e[0]]
        out.update(cond_velocity=float(w[-1] / w[0]), cond_rows=float(e0[0] / e0[-1]), row_null=int(m - len(e0)))
    return out
