"""One loaded step of a solid in the lattice fluid, split form and plain form, all stiffnesses. Everything dense after the fluid is condensed.
python one.py OUT.jsonl CASE H [more]"""
import sys, json, time, numpy as np, scipy.linalg as sl, scipy.sparse as sp, scipy.sparse.linalg as spl, body, lat
EPS = [1., 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 0.]
rel = lambda a, b: float(np.abs(np.asarray(a, float) - b).max() / max(np.abs(b).max(), 1e-300))
def pcg(A, b, P, tol=1e-10, nmax=5000):
    x = np.zeros_like(b); r = b.copy(); n0 = np.linalg.norm(b)
    if n0 == 0: return x, 0
    z = P(r); p = z.copy(); rz = r @ z; best = x
    for k in range(1, nmax + 1):
        q = A(p); al = rz / (p @ q); x = x + al * p; r = r - al * q
        if not np.isfinite(r).all(): return x, -k
        if np.linalg.norm(r) <= tol * n0: return x, k
        z = P(r); r2 = r @ z; p = z + (r2 / rz) * p; rz = r2
    return x, -nmax
def cond(A):
    e = np.linalg.eigvalsh(.5 * (A + A.T)); return float(e[-1] / e[0]) if e[0] > 0 else float('inf')
def dsc(A): d = 1 / np.sqrt(np.diag(A)); return A * d[:, None] * d

class Step:
    """S: Solid; F: condensed fluid operator on (twist, face nodes); force density as node loads f"""
    def __init__(s, S, F, dt, f):
        s.S, s.F, s.dt, s.f = S, F, dt, f; R, M = S.R, S.M; fd = S.fd; s.AUU = R.T @ M @ R / dt + F[:3, :3]; s.AUs = R.T @ M / dt; s.AUs[:, fd] += F[:3, 3:]
        s.Ass = M / dt; s.Ass[np.ix_(fd, fd)] += F[3:, 3:]; s.fU = R.T @ f
    def scales(s, eps, own):
        """node factors and element factors; eps: list, one for each material"""
        S = s.S; e = np.array([eps[m] for m in S.mat], float); nd = np.full(S.N, np.inf); np.minimum.at(nd, S.T.ravel(), np.repeat(e, 3))
        if not own: nd[:] = max(eps)
        with np.errstate(all='ignore'): q = np.sqrt(nd[S.T] / e[:, None])
        q[~np.isfinite(q)] = 1.; d = np.repeat(np.sqrt(nd), 2); k = np.einsum('t,tai,ab,tbj->tij', S.A, S.B, S.D, S.B) * np.repeat(q, 2, 1)[:, :, None] * np.repeat(q, 2, 1)[:, None, :]; K = np.zeros((2 * S.N,) * 2)
        for a, z in zip(S.dof, k): K[np.ix_(a, a)] += z
        s.el = np.repeat(q, 2, 1); return d, .5 * (K + K.T), e, nd
    def gauge(s, d, nd, kind):
        S = s.S; RM = S.R.T @ S.M
        if kind == 'mass': g = RM * np.where(d > 0, d / d.max() if d.max() > 0 else 1., 0) if d.max() > 0 else RM
        elif kind == 'inv': m = np.sqrt(nd.min()); w = np.repeat(np.where(nd > nd.min(), m / np.sqrt(np.where(nd > 0, nd, 1)), 1.), 2); g = S.R.T * np.diag(S.M) * w
        elif kind == 'op': g = s.AUs * (d / d.max() if d.max() > 0 else 1.)
        return g
    elim = False
    def basis(s, g):
        """unknowns that satisfy the 3 gauge conditions: any orthonormal basis, or elimination of 3 unknowns (does not mix the others)"""
        if np.linalg.matrix_rank(g) < 3: return None
        if not s.elim: return sl.null_space(g)
        p = sl.qr(g, pivoting=True)[2]; a, b = p[:3], np.sort(p[3:]); Z = np.zeros((g.shape[1], len(b))); Z[b, np.arange(len(b))] = 1; Z[a] = -np.linalg.solve(g[:, a], g[:, b]); return Z
    def split(s, eps, own=False, kind='mass', T=np.float64, solve=True):
        eps = [eps] if np.isscalar(eps) else eps; d, K, e, nd = s.scales(eps, own); s.d, s.Kh, s.e = d, K, e
        A = np.block([[s.AUU, s.AUs * d], [(s.AUs * d).T, s.Ass * d[:, None] * d + s.dt * K]]); g = s.gauge(d, nd, kind); s.g = g
        dg = 1 / np.sqrt(np.diag(A)); As = A * dg[:, None] * dg; Z = s.basis(g * dg[3:]); s.dg, s.Z, s.A = dg, Z, A
        if Z is None: return None
        H = np.block([[As[:3, :3], As[:3, 3:] @ Z], [(As[:3, 3:] @ Z).T, Z.T @ As[3:, 3:] @ Z]]); r = np.r_[dg[:3] * s.fU, Z.T @ (dg[3:] * d * s.f)]; s.H, s.r = H, r
        if not solve: return
        H1, r1 = H.astype(T), r.astype(T)
        try: L = np.linalg.cholesky(H1)
        except np.linalg.LinAlgError:
            if T is np.float64: raise
            n = np.nan; return dict(U=np.full(3, n), b=np.full(2 * s.S.N, n), v=np.full(2 * s.S.N, n), F=np.full(3, n), sig=np.full((len(s.S.T), 3), n))
        x = sl.solve_triangular(L.T, sl.solve_triangular(L, r1, lower=True), lower=False).astype(T)
        U = dg[:3].astype(T) * x[:3]; b = dg[3:].astype(T) * (Z.astype(T) @ x[3:]); return s.out(U, b, T)
    def out(s, U, b, T):
        S = s.S; d = s.d.astype(T); w = np.r_[U, (d * b)[S.fd]].astype(T); Ff = (s.F.astype(T)[:3]) @ w
        z = np.einsum('ab,tbj,tj->ta', S.D.astype(T), S.B.astype(T), s.el.astype(T) * b[S.dof]) * T(s.dt)                   # stress x sqrt(eps of the element)
        q = np.where(s.e > 0, 1 / np.sqrt(np.where(s.e > 0, s.e, 1)), 0).astype(T); return dict(U=U, b=b, v=S.R.astype(T) @ U + d * b, F=Ff, sig=z * q[:, None])
    def rigid(s, T=np.float64): return np.linalg.solve(s.AUU.astype(T), s.fU.astype(T))
    def stress0(s):
        """stress of the rigid body from one unit-modulus solve"""
        U = s.rigid(); K = s.S.K(); r = s.f - s.AUs.T @ U; Z = sl.null_space(s.S.R.T); y = Z @ np.linalg.solve(Z.T @ K @ Z, Z.T @ r); return s.S.stress(y)
    def schur(s, eps, own=False, kind='inv', film=None, tol=1e-10, T=np.float64, load=None):
        """outer CG on the deformation, twist and fluid eliminated; preconditioner = unit-modulus stiffness + solid's own mass (+ film)"""
        if s.split(eps, own, kind, solve=False) is None and s.Z is None: return None
        H, r, Z, dg, d = s.H, s.r, s.Z, s.dg, s.d; S11 = H[3:, 3:] - H[3:, :3] @ np.linalg.solve(H[:3, :3], H[:3, 3:]); r1 = r[3:] - H[3:, :3] @ np.linalg.solve(H[:3, :3], r[:3])
        X = s.S.M / s.dt + (0 if film is None else film); XR = X @ s.S.R; X = X - XR @ np.linalg.solve(s.S.R.T @ XR, XR.T); P = s.dt * s.Kh + X * d[:, None] * d; P = Z.T @ (P * dg[3:][:, None] * dg[3:]) @ Z; c = sl.cho_factor(P.astype(T))
        S11 = .5 * (S11 + S11.T).astype(T); ev = sl.eigh(S11.astype(float), P, eigvals_only=True); x, k = pcg(lambda p: S11 @ p, r1.astype(T), lambda q: sl.cho_solve(c, q), tol)
        return dict(steps=k, lo=float(ev[0]), hi=float(ev[-1]), off=int(((ev > 1.05) | (ev < .95)).sum()))
    def diag(s, eps, own, kind, order, tol=1e-10):
        """diagonal CG on (twist, deformation), fluid condensed; order 'sg' scale then gauge, 'gs' gauge then scale"""
        s.split(eps, own, kind, solve=False)
        if order == 'sg': H, r = s.H, s.r
        else: Z = sl.null_space(s.g); A = s.A; H = np.block([[A[:3, :3], A[:3, 3:] @ Z], [(A[:3, 3:] @ Z).T, Z.T @ A[3:, 3:] @ Z]]); r = np.r_[s.fU, Z.T @ (s.d * s.f)]
        q = np.diag(H); return pcg(lambda p: H @ p, r, lambda z: z / q, tol)[1], cond(dsc(H[3:, 3:]))
    def plain(s, eps, T=np.float64, count=True):
        S = s.S; R, M = S.R, S.M; e = np.array([([eps] if np.isscalar(eps) else eps)[m] for m in S.mat], float); Pi = np.linalg.solve(R.T @ M @ R, R.T @ M); Q = np.eye(2 * S.N) - R @ Pi; W = np.r_[Pi, Q[S.fd]]
        A = M / s.dt + W.T @ s.F @ W + s.dt * S.K(1 / e); A = .5 * (A + A.T); A1 = A.astype(T); f = s.f.astype(T)
        o = {}
        try: v = np.linalg.solve(A1, f).astype(T); ok = np.linalg.eigvalsh(A1)[0] > 0
        except np.linalg.LinAlgError: v = np.full(len(f), np.nan, T); ok = False
        if count:
            q = np.diag(A1); x, k = pcg(lambda p: A1 @ p, f, lambda z: z / q, 1e-10 if T is np.float64 else 1e-5); _, k0 = pcg(lambda p: A1 @ p, f, lambda z: z, 1e-10 if T is np.float64 else 1e-5); o = dict(steps=k, steps_unprec=k0, cond=cond(dsc(A)) if T is np.float64 else None)
        U = (Pi.astype(T) @ v).astype(T); Ff = (s.F.astype(T) @ (W.astype(T) @ v))[:3]; return dict(U=U, v=v, F=Ff, sig=S.stress(v) * T(s.dt) / e.astype(T)[:, None], spd=bool(ok), **o)

def aug(fl, st, rho_dt, mu, eps, r=1e4, own=False, kind='mass', tol=1e-10):
    """the two-block form on the SPD velocity core (pressure held, volume term r): blocks (lattice, twist) and (deformation)"""
    S = st.S; i = fl.i; B = fl.B[:, i]; Dm = sp.diags(mu * r / fl.mp); Aaa = ((rho_dt * fl.Maa + mu * fl.Vaa).tocsr()[i][:, i] + B.T @ Dm @ B).tocsr(); AaL = fl.AaL[i] + B.T @ (Dm @ fl.BL); ALL = fl.ALL + fl.BL.T @ (Dm @ fl.BL)
    n = len(i); RM = S.R.T @ S.M @ S.R / st.dt; H1 = sp.bmat([[Aaa, sp.csr_matrix(AaL[:, :3])], [sp.csr_matrix(AaL[:, :3].T), sp.csr_matrix(ALL[:3, :3] + RM)]], format='csc'); q = 1 / np.sqrt(H1.diagonal()); H1 = (sp.diags(q) @ H1 @ sp.diags(q)).tocsc()
    lu = spl.splu(H1, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); out = []
    for e in eps:
        st.split(e, own, kind, solve=False); d, Z0 = st.d, st.Z; g = st.g; C = np.zeros((n + 3, 2 * S.N)); C[:n, S.fd] = AaL[:, 3:]; C[n:, S.fd] = ALL[:3, 3:]; C[n:] += S.R.T @ S.M / st.dt; D = S.M / st.dt; D[np.ix_(S.fd, S.fd)] += ALL[3:, 3:]
        D = D * d[:, None] * d + st.dt * st.Kh; dd = 1 / np.sqrt(np.diag(D)); Z = sl.null_space(g * dd); C = q[:, None] * (C * d * dd) @ Z; D = Z.T @ (D * dd[:, None] * dd) @ Z; cf = sl.cho_factor(D)
        A = lambda p: np.r_[H1 @ p[:n + 3] + C @ p[n + 3:], C.T @ p[:n + 3] + D @ p[n + 3:]]; P = lambda z: np.r_[lu.solve(z[:n + 3]), sl.cho_solve(cf, z[n + 3:])]
        b = np.r_[np.zeros(n), S.R.T @ st.f] * q; b = np.r_[b, Z.T @ (dd * d * st.f)]; x, k = pcg(A, b, P, tol, 400); th = sl.eigh(C.T @ lu.solve(C), D, eigvals_only=True)[-1]; th = min(max(th, 0), 1 - 1e-15) ** .5
        out.append(dict(eps=e, steps=k, cond=float((1 + th) / (1 - th))))
    return out

def film_op(fl, S, mu):
    """Reynolds operator on the face loop: gap = 1 / (walls' share of the face integral) at the segment middles; free of chosen numbers"""
    Z = S.X[S.bnd]; nf = len(Z); a, b = Z, np.roll(Z, -1, 0); L = np.hypot(*(b - a).T); nrm = np.stack([(b - a)[:, 1], -(b - a)[:, 0]], 1) / L[:, None]; X = .5 * (a + b) + fl.c
    m = fl.g.N[:, 1] == 1; P = fl.g.N[m].copy(); P[:, 1] = 0; g = 1 / lat.geo.phi(P, 1, X)[:, 0, 0]
    l = .5 * (L + np.roll(L, -1)); gn = .5 * (g + np.roll(g, -1)); k = gn ** 3 / (12 * mu * l); G = np.zeros((nf, nf)); i = np.arange(nf); j = (i + 1) % nf; np.add.at(G, (i, i), k); np.add.at(G, (j, j), k); np.add.at(G, (i, j), -k); np.add.at(G, (j, i), -k)   # pressure at segment middles
    N = np.zeros((nf, 2 * S.N))
    for c in (0, 1): N[i, 2 * S.bnd[i] + c] += .5 * L * nrm[:, c]; N[i, 2 * S.bnd[j] + c] += .5 * L * nrm[:, c]
    Q = sl.null_space(np.ones((1, nf))); return N.T @ Q @ np.linalg.solve(Q.T @ G @ Q, Q.T @ N), g

def film_op2(fl, S, mu, fb):
    """lift's own fluid energy on the face functions + Reynolds pressure of the volume each face segment pushes out, drag flow g u / 2 included"""
    _, g = film_op(fl, S, mu); Z = S.X[S.bnd]; nf = len(Z); i = np.arange(nf); j = (i + 1) % nf; e = Z[j] - Z; L = np.hypot(*e.T); t = e / L[:, None]; nrm = np.stack([t[:, 1], -t[:, 0]], 1); l = .5 * (L + np.roll(L, -1)); gn = .5 * (g + np.roll(g, -1)); k = gn ** 3 / (12 * mu * l)
    G = np.zeros((nf, nf)); np.add.at(G, (i, i), k); np.add.at(G, (j, j), k); np.add.at(G, (i, j), -k); np.add.at(G, (j, i), -k); N = np.zeros((nf, 2 * S.N)); gv = .5 * (g + np.roll(g, 1)); tv = t + np.roll(t, 1, 0); tv /= np.hypot(*tv.T)[:, None]
    for c in (0, 1): N[i, 2 * S.bnd[i] + c] += .5 * L * nrm[:, c] + .5 * gv * tv[:, c]; N[i, 2 * S.bnd[j] + c] += .5 * L * nrm[:, c] - .5 * gv[j] * tv[j, c]
    Q = sl.null_space(np.ones((1, nf))); R = N.T @ Q @ np.linalg.solve(Q.T @ G @ Q, Q.T @ N); R[np.ix_(S.fd, S.fd)] += fb; return R

def lite(case, h, gap=None, dt=.1, rho=2., eps=EPS, two=False, r=None, **k):
    """counts with the film preconditioner, structured gauge basis, volume-term sweep"""
    S, c = make(case, h, gap, rho=rho, **k); fl = fluid(S, c, h); F = fl.solve_setup(1 / dt, 1.).dtn(); lo = fl.ALL[3:, 3:].copy(); F3 = fl.solve_setup(1 / dt, 1., np.float32).dtn().astype(float); f = load(S); st, s3 = Step(S, F, dt, f), Step(S, F3, dt, f); f1, f2, f3 = film_op(fl, S, 1.)[0], film_op2(fl, S, 1., lo), np.zeros((2 * S.N,) * 2); f3[np.ix_(S.fd, S.fd)] = lo
    U0 = st.rigid(); out = []; kd = 'inv'
    if r: fl.solve_setup(10., 1.); fl.dtn(); return [dict(case=case, h=h, r=q, aug=aug(fl, st, 1 / dt, 1., [1., 1e-2, 1e-4, 1e-8], r=q)) for q in (1., 1e2, 1e4, 1e6)]
    for e in eps:
        E = [1., e] if two else e; q = dict(case=case, h=h, gap=gap, dt=dt, rho=rho, eps=e, two=two)
        st.elim = gap is not None and gap < .005; bad = 0
        for nm, op in (('none', None), ('lift', f3), ('film', f1), ('lift+film', f2)):
            try: z = st.schur(E, two, kd, film=op); q[nm] = [z['steps'], z['lo'], z['hi'], z['off']]
            except np.linalg.LinAlgError: q[nm] = ['x', 0, 0, 0]; bad = 1
        if st.elim: out.append(q); continue
        for el in (False, True):
            st.elim = s3.elim = el; o, o3 = st.split(E, two, kd), s3.split(E, two, kd, np.float32); n = '_elim' if el else ''; q['cond' + n] = cond(st.H[3:, 3:]); q['f32_U' + n] = rel(o3['U'], o['U']); q['f32_sig' + n] = rel(o3['sig'], o['sig']) if np.abs(o['sig']).max() > 0 else 0.
            if two: m = S.mat == 1; q['f32_sig_stiff' + n] = rel(o3['sig'][m], o['sig'][m])
        st.elim = s3.elim = False; q['dU'] = float(np.abs(o['U'] - U0).max()); out.append(q)
    return out

def make(case, h, gap=None, **k):
    """disc: far; disc with gap; bar along the wall"""
    m = int(round(1 / h)); soft = None
    if case.startswith('disc'):
        X, T, b, rr = body.disc(1., m); c = np.array([2., 2. if gap is None else 1. + gap]); soft = (rr < .5 + 1e-9).astype(int) if case == 'disc2' else None
    else:
        nx = k.get('nx', 2 * m if m >= 8 else 2 * m); X, T, b, _ = body.bar(2., .2, nx, 2 if m < 16 else 4); c = np.array([2., 2. if gap is None else .1 + gap]); soft = (X[T][:, :, 0].mean(1) > 0).astype(int) if case == 'bar2' else None
    S = body.Solid(X, T, b, rho=k.get('rho', 2.), soft=soft); return S, c + S.c0
def load(S): x, y = S.X.T; q = np.zeros(2 * S.N); q[0::2] = 1 + 2 * np.sin(2.1 * x + .3) + y; q[1::2] = -1 + 1.5 * np.cos(1.7 * x) + .8 * y * x; return S.M @ q
def fluid(S, c, h, **k): return lat.Fluid(S.X[S.bnd] + c, (0, 4, 0, 4), h, c=c, **k)

def table(case, h, gap=None, dt=.1, mu=1., eps=EPS, two=False, rho=2., aug_on=True):
    t = time.time(); S, c = make(case, h, gap, rho=rho); fl = fluid(S, c, h); F = fl.solve_setup(1 / dt, mu).dtn(); F3 = fl.solve_setup(1 / dt, mu, np.float32).dtn().astype(float); fl.solve_setup(1 / dt, mu); fl.dtn()
    f = load(S); st, s3 = Step(S, F, dt, f), Step(S, F3, dt, f); U0 = st.rigid(); fo = film_op(fl, S, mu)[0]; rows = []; sg0 = st.stress0() if not two else None; own, kind = two, ('inv' if two else 'mass')
    base = dict(case=case, h=h, gap=gap, dt=dt, rho=rho, mesh=dict(lattice_unknowns=len(fl.i), pressure=len(fl.k), points=len(fl.X), solid_nodes=S.N, face_nodes=fl.nf, sym=fl.sym, area_err=float(fl.area - 16 + S.A.sum())), U0=U0.tolist(), U0_f32=rel(s3.rigid(np.float32), U0))
    ag = {q['eps'] if np.isscalar(q['eps']) else tuple(q['eps']): q for q in aug(fl, st, 1 / dt, mu, [([1., e] if two else e) for e in eps], own=own, kind=kind)} if aug_on else {}
    for e in eps:
        E = [1., e] if two else e; o = st.split(E, own, kind); o3 = s3.split(E, own, kind, np.float32); r = dict(base, eps=e); HD = cond(st.H[3:, 3:]); th = [st.schur(E, own, kind), st.schur(E, own, kind, film=fo)]
        r.update(b0=float(np.abs(o['b']).max()) if not two else float(np.abs(o['b'][np.repeat(np.unique(S.T[S.mat == 1]), 2).reshape(-1, 2) * 2 + [0, 1]]).max()), b0_f32=float(np.abs(o3['b']).max()), dU=float(np.abs(o['U'] - U0).max()), dU_rel=rel(o['U'], U0), dv=rel(o['v'], S.R @ U0),
                 cond_def=HD, schur=th[0], schur_film=th[1], aug=ag.get(tuple(E) if two else E), diag_sg=st.diag(E, own, kind, 'sg')[0], diag_gs=st.diag(E, own, kind, 'gs')[0], f32_U=rel(o3['U'], o['U']), f32_v=rel(o3['v'], o['v']), f32_F=rel(o3['F'], o['F']), f32_sig=rel(o3['sig'], o['sig']) if np.abs(o['sig']).max() > 0 else None)
        if not two and e > 0: r['sig_vs_0'] = rel(o['sig'], sg0)
        if e > 0:
            p, p3 = st.plain(E), s3.plain(E, np.float32); r.update(pl_U=rel(p['U'], o['U']), pl_sig=rel(p['sig'], o['sig']), pl_steps=p['steps'], pl_unprec=p['steps_unprec'], pl_cond=p['cond'], pl32_U=rel(p3['U'], o['U']), pl32_F=rel(p3['F'], o['F']), pl32_sig=rel(p3['sig'], o['sig']), pl32_steps=p3['steps'], pl32_spd=p3['spd'])
        if two:
            for nm, ow, kd in (('S', False, 'mass'), ('op', True, 'op')):
                try: q = st.split(E, ow, kd) if (e > 0 or nm == 'op') else None
                except np.linalg.LinAlgError: r['cond_' + nm] = 'not positive'; continue
                if st.Z is None or q is None: r['cond_' + nm] = 'singular'; continue
                r['cond_' + nm] = cond(st.H[3:, 3:]); r['v_' + nm] = rel(q['v'], o['v']); q3 = None
                try: q3 = s3.split(E, ow, kd, np.float32); r['f32_sig_' + nm] = rel(q3['sig'], o['sig'])
                except np.linalg.LinAlgError: r['f32_sig_' + nm] = 'not positive'
        rows.append(r)
    rows[-1]['sec'] = round(time.time() - t, 1); return rows
def job(a):
    if a.startswith('lite:'):
        case, h, *kv = a[5:].split(','); k = {i: float(j) for i, j in (q.split('=') for q in kv)}
        if 'nx' in k: k['nx'] = int(k['nx'])
        return lite(case, 1 / float(h), two=case.endswith('2'), **k)
    case, h, *kv = a.split(','); k = dict(q.split('=') for q in kv); k = {i: (float(j) if i != 'eps' else [float(z) for z in j.split('/')]) for i, j in k.items()}; k['aug_on'] = bool(k.get('aug_on', 1)); return table(case, 1 / float(h), two=case.endswith('2'), **k)
if __name__ == '__main__':
    import traceback
    for a in sys.argv[2:]:
        try:
            for r in job(a): r['job'] = a; open(sys.argv[1], 'a').write(json.dumps(r) + '\n')
            print(a, 'done', flush=True)
        except Exception: print(a, traceback.format_exc()[-900:], flush=True)
