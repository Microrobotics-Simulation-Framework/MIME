"""filmx copy of block3/an/bk3.py (changes marked filmx: a hard-min end, the engine's lattice or mesh from a dump,
a plant on the reference, wt3's cell-width w beside block3's node spacing).
block3 (wave 84): arm III' in R alone. A sphere (radius 1, centre 0) normal to a plane wall z = 1 + eps, R's element
(Q2 velocity on column hexes, DG P1 physical pressure whitened per cell, 2 mu eps(u):eps(v), mu = 1). Columns run from the skin
to the plane, or to an outer sphere R_out (soft-min), along the lattice's directions; every end node carries Brenner's exact
velocity (an/brenner.py), the skin moves with (0, 0, -1). Force: the variational reaction on the skin dofs.
Lattice: equiangular cubed sphere, m cells a face edge, a face centred on the contact normal +z (a node at the contact);
grading: the conformal dilation tan(Theta/2) = k tan(theta/2) about +z (k = 1 uniform); phi0 turns the lattice about the normal
before grading; delta tilts the graded lattice about x (the pole off the contact). Geometry 'iso' (isoparametric Q2, the
engine's skin) or 'exact' (n = normalised interpolated direction, r = 1 + Phi(zeta)(t_end(n) - 1): the skin exactly spherical).
usage: python -I -B an/bk3.py <jobs.json> <out.jsonl>   (jobs: a list of dicts, keys as run() takes)"""
import json, math, os, sys, time
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brenner

GL = np.array([-1.0, 0.0, 1.0])


def L1(s):
    return np.stack([s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2], -1)


def dL1(s):
    return np.stack([s - 0.5, -2 * s, s + 0.5], -1)


def shape(xi):
    """Q2 on [-1,1]^3, node 9a + 3b + c: N (Q, 27), dN (Q, 27, 3)"""
    A, dA = L1(xi[:, 0]), dL1(xi[:, 0]); B, dB = L1(xi[:, 1]), dL1(xi[:, 1]); C, dC = L1(xi[:, 2]), dL1(xi[:, 2])
    N = np.einsum('qa,qb,qc->qabc', A, B, C).reshape(-1, 27)
    dN = np.stack([np.einsum('qa,qb,qc->qabc', dA, B, C).reshape(-1, 27), np.einsum('qa,qb,qc->qabc', A, dB, C).reshape(-1, 27),
                   np.einsum('qa,qb,qc->qabc', A, B, dC).reshape(-1, 27)], -1)
    return N, dN


def gauss3(ng):
    x, w = np.polynomial.legendre.leggauss(ng)
    X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3); Wt = np.einsum('a,b,c->abc', w, w, w).ravel()
    return X, Wt


def cubed_sphere(m):
    """directions D (nbn, 3) and Q2 base quads (nq, 9), local 3a + b, oriented so that (d/da x d/db) points outward"""
    u = -math.pi / 4 + np.arange(2 * m + 1) * (math.pi / (4 * m)); T = np.tan(u)
    faces = []
    for ax in range(3):
        for sg in (1.0, -1.0):
            P = np.zeros((2 * m + 1, 2 * m + 1, 3)); o = [k for k in range(3) if k != ax]
            P[..., ax] = sg; P[..., o[0]] = T[:, None]; P[..., o[1]] = T[None, :]
            faces.append(P / np.linalg.norm(P, axis=-1, keepdims=True))
    allp = np.concatenate([f.reshape(-1, 3) for f in faces]); key = np.round(allp * 1e9).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    D = allp[first]; quads = []; off = 0
    for f in faces:
        idx = inv[off: off + (2 * m + 1) ** 2].reshape(2 * m + 1, 2 * m + 1); off += (2 * m + 1) ** 2
        for i in range(m):
            for j in range(m):
                quads.append(idx[2 * i: 2 * i + 3, 2 * j: 2 * j + 3].reshape(-1))
    Q = np.array(quads)
    ta = D[Q[:, 7]] - D[Q[:, 1]]; tb = D[Q[:, 5]] - D[Q[:, 3]]
    flip = np.einsum('qk,qk->q', np.cross(ta, tb), D[Q[:, 4]]) < 0
    Q[flip] = Q[flip].reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9)
    return D, Q


def rot(axis, ang):
    c, s = math.cos(ang), math.sin(ang); R = np.eye(3); i, j = [k for k in range(3) if k != axis]
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def lattice(m, k=1.0, phi0=0.0, delta=0.0, tt=None):
    D, Q = cubed_sphere(m)
    D = D @ rot(2, phi0).T
    if k != 1.0:
        th = np.arccos(np.clip(D[:, 2], -1, 1)); ph = np.arctan2(D[:, 1], D[:, 0])
        if tt is None:                                          # conformal: tan(Theta/2) = k tan(theta/2); back pole 1/k coarser
            Th = 2 * np.arctan2(k * np.sin(th / 2), np.cos(th / 2))
        else:                                                   # 'sat': Theta' = c - (c - k) exp(-(theta/tt)^2), Theta(pi) = pi
            g = tt * math.sqrt(math.pi) / 2 * math.erf(math.pi / tt); c = (math.pi - k * g) / (math.pi - g)
            Th = c * th - (c - k) * tt * math.sqrt(math.pi) / 2 * np.array([math.erf(t / tt) for t in th])
        D = np.stack([np.sin(Th) * np.cos(ph), np.sin(Th) * np.sin(ph), np.cos(Th)], 1)
    if delta:
        D = D @ rot(0, delta).T
    return D, Q


SOFT = [0.1]                                                    # filmx: the soft-min width (0: a hard min, the engine's end)


def t_end(D, eps, Ro, s=None):
    s = SOFT[0] if s is None else s
    if eps is None:
        return np.full(len(D), Ro)
    dz = D[:, 2]
    tp = np.where(dz > 1e-12, (1.0 + eps) / np.where(dz > 1e-12, dz, 1.0), np.inf)
    mn = np.minimum(tp, Ro)
    return mn if s == 0 else mn - s * np.log1p(np.exp(-np.abs(tp - Ro) / s))


def radial(K, q):
    """node fractions (2K + 1): cell edges geometric with ratio q, mid nodes at the cells' middles"""
    h = q ** np.arange(K); e = np.r_[0.0, np.cumsum(h)] / h.sum()
    f = np.zeros(2 * K + 1); f[0::2] = e; f[1::2] = 0.5 * (e[:-1] + e[1:])
    return f


ROT = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])           # filmx: (x, y, z) -> (z, y, -x): the engine's wall side -x to +z


class EMesh:
    """filmx: the engine's R block as dumped by an_e/wt3x.py (nodes relative to c, R-local cells in 9a + 3b + c order)"""
    def __init__(self, Z):
        self.X = Z['X'] @ ROT.T; self.vn = Z['cells']; self.nn = len(self.X); self.ne = len(self.vn)
        self.skin = np.nonzero(Z['skin'])[0]; self.end = np.nonzero(Z['rim'])[0]


class Mesh:
    def __init__(self, D, Q, te, K, q):
        self.D, self.Q, self.te, self.K = D, Q, te, K; nb = len(D); nl = 2 * K + 1; self.nl = nl
        self.phi = phi = radial(K, q)
        r = 1.0 + phi[None, :] * (te[:, None] - 1.0)
        self.X = (r[:, :, None] * D[:, None, :]).reshape(-1, 3); self.nn = nb * nl
        gb = np.arange(nb * nl).reshape(nb, nl); self.gb = gb
        els, lay = [], []
        for e in range(K):
            els.append(np.stack([gb[Q, 2 * e + c] for c in range(3)], -1).reshape(len(Q), 27)); lay.append(np.full(len(Q), e))
        self.vn = np.concatenate(els); self.cell_l = np.concatenate(lay); self.ne = len(self.vn)
        self.qid = np.tile(np.arange(len(Q)), K)
        self.skin = gb[:, 0]; self.end = gb[:, -1]


def geom(M, e_idx, xi, N, dN, arm, eps, Ro):
    """x (E, Q, 3), J (E, Q, 3, 3) with J[.., i, j] = dx_i / dxi_j"""
    Xe = M.X[M.vn[e_idx]]
    if arm == 'iso':
        return np.einsum('qn,enk->eqk', N, Xe), np.einsum('qnj,enk->eqkj', dN, Xe)
    Dq = M.D[M.Q[M.qid[e_idx]]]; lay = M.cell_l[e_idx]; ph = M.phi[2 * lay[:, None] + np.arange(3)[None]]

    def mp(Z):
        Lab = np.einsum('qa,qb->qab', L1(Z[:, 0]), L1(Z[:, 1])).reshape(-1, 9); n = np.einsum('qi,eik->eqk', Lab, Dq)
        n /= np.linalg.norm(n, axis=-1, keepdims=True); Phi = np.einsum('qc,ec->eq', L1(Z[:, 2]), ph)
        te = t_end(n.reshape(-1, 3), eps, Ro).reshape(n.shape[:2])
        return (1.0 + Phi * (te - 1.0))[..., None] * n
    x = mp(xi); h = 1e-6; J = np.zeros(x.shape + (3,))
    for j in range(3):
        dz = np.zeros(3); dz[j] = h; J[..., j] = (mp(xi + dz) - mp(xi - dz)) / (2 * h)
    return x, J


def assemble(M, arm, eps, Ro, ng=4, chunk=192):
    xi, Wq = gauss3(ng); N, dN = shape(xi); nd = 3 * M.nn; npr = 4 * M.ne
    Ki, Kj, Kv, Bi, Bj, Bv = [], [], [], [], [], []; detmin = np.inf; detrel = np.inf; nneg = 0; vol = 0.0; y = np.zeros(npr)
    for i0 in range(0, M.ne, chunk):
        ei = np.arange(i0, min(i0 + chunk, M.ne)); x, J = geom(M, ei, xi, N, dN, arm, eps, Ro)
        det = np.linalg.det(J); nneg += int((det <= 0).sum()); detmin = min(detmin, float(det.min()))
        detrel = min(detrel, float((det / np.abs(det).mean(1, keepdims=True)).min()))
        Ji = np.linalg.inv(J); g = np.einsum('qnj,eqjk->eqnk', dN, Ji); w = Wq[None] * np.abs(det); vol += float(w.sum())
        G = np.einsum('eq,eqak,eqbk->eab', w, g, g)
        Ke = np.einsum('eab,ij->eaibj', G, np.eye(3)) + np.einsum('eq,eqaj,eqbi->eaibj', w, g, g)
        dof = (3 * M.vn[ei][:, :, None] + np.arange(3)[None, None]).reshape(len(ei), 81)
        Ki.append(np.repeat(dof, 81, 1).ravel()); Kj.append(np.tile(dof, (1, 81)).ravel()); Kv.append(Ke.reshape(len(ei), -1).ravel())
        xc = np.einsum('eq,eqk->ek', w, x) / w.sum(1)[:, None]
        phi = np.concatenate([np.ones(x.shape[:2] + (1,)), x - xc[:, None]], -1)
        Me = np.einsum('eq,eqa,eqb->eab', w, phi, phi); Lc = np.linalg.cholesky(Me); Li = np.linalg.inv(Lc)
        pt = np.einsum('eab,eqb->eqa', Li, phi)                              # whitened: int pt pt^T = I
        Be = -np.einsum('eq,eqk,eqai->ekai', w, pt, g).reshape(len(ei), 4, 81)
        prow = 4 * ei[:, None] + np.arange(4)[None]
        Bi.append(np.repeat(prow, 81, 1).ravel()); Bj.append(np.tile(dof, (1, 4)).ravel()); Bv.append(Be.ravel())
        y[4 * ei] = Lc[:, 0, 0]                                             # the constant function's coefficients
    K = sp.csr_matrix((np.concatenate(Kv), (np.concatenate(Ki), np.concatenate(Kj))), shape=(nd, nd))
    B = sp.csr_matrix((np.concatenate(Bv), (np.concatenate(Bi), np.concatenate(Bj))), shape=(npr, nd))
    return K, B, y, dict(detmin=detmin, detrel_min=detrel, nneg=nneg, vol=vol)


def solve(M, K, B, y, uD, dmask):
    import pypardiso
    nd = K.shape[0]; fr = np.nonzero(~dmask)[0]; dd = np.nonzero(dmask)[0]; npr = B.shape[0]
    Kff = K[fr][:, fr]; Kfd = K[fr][:, dd]; Bf = B[:, fr]; Bd = B[:, dd]
    yv = sp.csr_matrix(y[:, None])
    A = sp.bmat([[Kff, Bf.T, None], [Bf, None, yv], [None, yv.T, None]], format='csr')
    rhs = np.concatenate([-Kfd @ uD[dd], -Bd @ uD[dd], [0.0]])
    # robust: PARDISO symmetric indefinite with scaling + weighted matching on the upper triangle, refinement on the full A;
    # SuperLU if the residual stays above 1e-11 (the first sweep's mtype 11 solves failed on 6 of 29 rows: residuals 5e-4 to 9e8)
    T = sp.triu(A, format='coo'); n_ = A.shape[0]                    # PARDISO's symmetric types need every diagonal stored
    At = sp.csr_matrix((np.r_[T.data, np.zeros(n_)], (np.r_[T.row, np.arange(n_)], np.r_[T.col, np.arange(n_)])), shape=A.shape)
    ps = pypardiso.PyPardisoSolver(mtype=-2); ps.set_iparm(11, 1); ps.set_iparm(13, 1)
    ps.factorize(At); sol = ps.solve(At, rhs); nb = np.abs(rhs).max(); route = 'pardiso-2'
    for _ in range(12):
        r_ = rhs - A @ sol; res = float(np.abs(r_).max() / nb)
        if res < 1e-13:
            break
        sol = sol + ps.solve(At, r_)
    res = float(np.abs(A @ sol - rhs).max() / nb); ps.free_memory(everything=True)
    if res > 1e-11:
        from scipy.sparse.linalg import splu
        lu = splu(A.tocsc()); sol = lu.solve(rhs); route = 'superlu'
        for _ in range(5):
            sol = sol + lu.solve(rhs - A @ sol)
        res = float(np.abs(A @ sol - rhs).max() / nb)
    solve.route = route
    u = uD.copy(); u[fr] = sol[:len(fr)]; p = sol[len(fr): len(fr) + npr]; s = sol[-1]
    return u, p, float(s), res, Kff


def jacobi_min(Kff):
    import pypardiso
    from scipy.sparse.linalg import eigsh, LinearOperator
    d = 1 / np.sqrt(Kff.diagonal()); A = sp.diags(d) @ Kff @ sp.diags(d); A = A.tocsr()
    At = sp.triu(A, format='csr'); ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(At)          # PARDISO's mtype 2 reads the upper triangle
    op = LinearOperator(A.shape, matvec=lambda x: ps.solve(At, np.asarray(x, float).ravel()), dtype=float)
    lam = eigsh(A, k=1, sigma=0.0, OPinv=op, which='LM', return_eigenvectors=False)
    ps.free_memory(everything=True)
    return float(lam[0])


def run(job):
    t0 = time.time()
    m = int(job['m']); k = float(job.get('k', 1.0)); eps = job.get('eps'); Ro = float(job.get('Ro', 4.0)); Kr = int(job.get('K', 6))
    q = float(job.get('q', 1.4)); arm = job.get('geo', 'iso'); phi0 = float(job.get('phi0', 0.0)); delta = float(job.get('delta', 0.0))
    cavity = eps is None
    tt = job.get('tt'); tt = None if tt is None else float(tt) * math.sqrt(2 * eps)      # tt in footprint radii (batch 2: the
    # ORIGINAL angle, so the fine zone was k tt wide in physical angle, inside the footprint: a mis-specified grading)
    if job.get('ttp') is not None:                             # batch 3: the fine zone ttp footprint radii wide in physical angle
        tt = float(job['ttp']) * math.sqrt(2 * float(job.get('eps_design', eps))) / k     # the lattice is built for eps_design
    SOFT[0] = float(job.get('soft', 0.1))
    if job.get('lattice_npz'):                                  # filmx: the engine's H80 base lattice (bn, quads), -x pole to +z
        Z = np.load(job['lattice_npz']); D = Z['bn'] @ ROT.T; Q = Z['quads']
    else:
        D, Q = lattice(m, k, phi0, delta, tt)
    te = np.full(len(D), Ro) if cavity else t_end(D, eps, Ro)
    M = Mesh(D, Q, te, Kr, q)
    if job.get('mesh_npz'):                                     # filmx: the engine's own R mesh (nodes, cells, skin, ends)
        Z = np.load(job['mesh_npz']); M = EMesh(Z); arm = 'iso'
    K, B, y, gi = assemble(M, arm, None if cavity else eps, Ro, ng=int(job.get('ng', 4)))
    uD = np.zeros(3 * M.nn); dmask = np.zeros(3 * M.nn, bool)
    for nodes in (M.skin, M.end):
        dmask[(3 * nodes[:, None] + np.arange(3)).ravel()] = True
    uD[3 * M.skin + 2] = -1.0
    if cavity:
        l = 1.0 / Ro; ref = (1 - l ** 5) / (1 - 9 * l / 4 + 2.5 * l ** 3 - 9 * l ** 5 / 4 + l ** 6); F = None
    else:
        F = brenner.Field(eps); ref = brenner.lam(eps) * float(job.get('plant_ref', 1.0))
        ue = F.vel(M.X[M.end]); uD[(3 * M.end[:, None] + np.arange(3)).ravel()] = ue.ravel()
    t1 = time.time()
    u, p, s, res, Kff = solve(M, K, B, y, uD, dmask)
    r = K @ u + B.T @ p; sk = (3 * M.skin[:, None] + np.arange(3)); Fz = float(r[sk[:, 2]].sum()); Fx = float(r[sk[:, 0]].sum())
    lam_h = -Fz / (6 * math.pi)
    # the contact's column spacing w: mean angle from the node nearest the contact to its lattice neighbours
    c = np.argmax(D[:, 2]); nb = np.unique(Q[(Q == c).any(1)]); nb = nb[nb != c]
    ang = np.arccos(np.clip(D[nb] @ D[c], -1, 1)); w = float(np.sort(ang)[:4].mean())
    # filmx: wt3's w (the four skin cells around the pole, each one's mean width in its two surface directions: a CELL width)
    qc = np.nonzero((Q == c).any(1))[0]; Pq = D[Q[qc]].reshape(len(qc), 3, 3, 3)
    wi = np.linalg.norm(Pq[:, 1:, 1] - Pq[:, :-1, 1], axis=-1).sum(1); wj = np.linalg.norm(Pq[:, 1, 1:] - Pq[:, 1, :-1], axis=-1).sum(1)
    w_cell = float(np.r_[wi, wj].mean())
    rec = dict(job=job, m=m, k=k, eps=eps, geo=arm, Ro=Ro, K=Kr, q=q, phi0=phi0, delta=delta, ncol=len(D), nq=len(Q), ndof_u=3 * M.nn,
               ndof_p=4 * M.ne, w_contact=w, w_formula=k * math.pi / (4 * m), contact_off=float(math.acos(min(1.0, D[c, 2]))),
               nf=(math.sqrt(2 * eps) / w) if not cavity else None, w_cell=w_cell,
               nf_cell=(math.sqrt(2 * eps) / w_cell) if not cavity else None, soft=SOFT[0], src=job.get('mesh_npz') or job.get('lattice_npz'), lam_h=lam_h, ref=ref, err=(lam_h - ref) / ref, Fx=Fx / (6 * math.pi),
               border_s=s, solve_res=res, route=getattr(solve, 'route', None), tt=tt, **gi, t_build=round(t1 - t0, 1))
    if not cavity and job.get('field_check', True):
        ii = np.setdiff1d(np.arange(M.nn), np.r_[M.skin, M.end])[::int(job.get('fc_stride', 11))]
        ub = F.vel(M.X[ii]); uh = u.reshape(-1, 3)[ii]
        rec['field_err'] = float(np.abs(uh - ub).max() / np.abs(ub).max())
    if job.get('jacobi'):
        rec['jacobi_min'] = jacobi_min(Kff)
    rec['t'] = round(time.time() - t0, 1)
    return rec


if __name__ == '__main__':
    jobs = json.load(open(sys.argv[1])); out = sys.argv[2]
    for jb in jobs:
        try:
            rec = run(jb); rec['ok'] = True
        except Exception as ex:                                              # recorded, the next job runs
            import traceback
            rec = dict(job=jb, ok=False, error=repr(ex), tb=traceback.format_exc()[-1500:])
        with open(out, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(json.dumps({k_: rec.get(k_) for k_ in ('m', 'k', 'eps', 'geo', 'nf', 'lam_h', 'ref', 'err', 'nneg', 't', 'ok', 'error')}), flush=True)
