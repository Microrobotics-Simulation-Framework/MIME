"""Solver steps and forces for f3.py. python s3.py OUT key=value ..."""
import sys, json, time, numpy as np, scipy.sparse as sp, numba as nb
from f3 import assemble
from pypardiso import PyPardisoSolver
def P2(n):     # nodes of quadratics: n coarse cells to 2n
    R, C, V = [], [], []
    for c in range(n):
        for a in range(5):
            if a == 4 and c < n - 1: continue
            x = a / 4; v = ((1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1))
            for j in range(3):
                if v[j]: R.append(4 * c + a); C.append(2 * c + j); V.append(v[j])
    return sp.csr_matrix((V, (R, C)), (4 * n + 1, 2 * n + 1))
def PS(n):     # quadratic splines, n cells to 2n
    R, C, V = [], [], []
    for j in range(n + 2):          # coarse spline j covers cells j-2..j
        for q, v in enumerate((.25, .75, .75, .25)):
            i = 2 * j - 2 + q       # fine index (fine spline i covers fine cells i-2..i)
            if 0 <= i < 2 * n + 2: R.append(i); C.append(j); V.append(v)
    return sp.csr_matrix((V, (R, C)), (2 * n + 2, n + 2))
@nb.njit(cache=False)
def sweep(ip, ix, dv, pp, pd, fp, fac, x, b, rev):
    n = len(pp) - 1; r = np.empty(900); 
    for q in range(n):
        p = n - 1 - q if rev else q; a = pp[p]; m = pp[p + 1] - a
        for i in range(m):
            d = pd[a + i]; s = b[d]
            for k in range(ip[d], ip[d + 1]): s -= dv[k] * x[ix[k]]
            r[i] = s
        f = fp[p]
        for i in range(m):
            s = 0.
            for j in range(m): s += fac[f + i * m + j] * r[j]
            x[pd[a + i]] += s
def patches(K, d, lev, l, opt):
    f = 2**(lev - l); nc = d['nc'] // f; ns = d['ns'] // f; nn = 2 * nc + 1; mm = ns + 2; h = d['h'] * f
    NV = int(np.prod(nn)) * 3; dg = K.diagonal(); act = dg > 0; L = []; idx = -np.ones(K.shape[0], int)
    blocks = dict(big=[(2, 2, 2)], pair=[(2, 1, 1), (1, 2, 1), (1, 1, 2)]).get(opt, [(1, 1, 1)])
    for bl, c in ((bl, c) for bl in blocks for c in np.ndindex(*(nc - np.array(bl) + 1))):
        r = [2 * c[k] + np.arange(2 * bl[k] + 1) for k in range(3)]
        nid = ((r[0][:, None, None] * nn[1] + r[1][None, :, None]) * nn[2] + r[2][None, None, :]).ravel()
        q = (nid[:, None] * 3 + np.arange(3)).ravel()
        if d['scalar'] != 'none' and opt != 'nopatch':
            s = []
            for k in range(3):
                a = d['o'][k] + c[k] * h - d['os'][k]; hs = h / 2**d['sref']; i0 = int(np.floor(a / hs + 1e-9)); i1 = int(np.ceil((a + h * bl[k]) / hs - 1e-9)) - 1
                s.append(np.arange(max(i0, 0), min(i1 + 2, mm[k] - 1) + 1))
            s = ((s[0][:, None, None] * mm[1] + s[1][None, :, None]) * mm[2] + s[2][None, None, :]).ravel(); q = np.concatenate([q] + [NV + b * int(np.prod(mm)) + s for b in range(d.get('nb', 1))])
        q = q[act[q]]
        if len(q): L.append(q)
    if d['scalar'] != 'none' and opt == 'nopatch': L += [np.array([i]) for i in np.flatnonzero(act) if i >= NV]
    pp = np.r_[0, np.cumsum([len(q) for q in L])]; fp = np.r_[0, np.cumsum([len(q)**2 for q in L])]; fac = np.empty(fp[-1]); cut = 0
    for p, q in enumerate(L):
        idx[q] = np.arange(len(q)); A = np.zeros((len(q), len(q)))
        for i, a in enumerate(q):
            s = slice(K.indptr[a], K.indptr[a + 1]); j = idx[K.indices[s]]; o = j >= 0; A[i, j[o]] = K.data[s][o]
        idx[q] = -1; e = 1 / np.sqrt(np.diag(A)); w, Z = np.linalg.eigh(A * e[:, None] * e); ok = w > CUT * w[-1] * len(q); cut += int((~ok).sum())
        Z = Z[:, ok] * e[:, None]; fac[fp[p]:fp[p + 1]] = ((Z / w[ok]) @ Z.T).ravel()
    return pp, np.concatenate(L), fp, fac, cut
CUT = 1e-14
class MG:
    def __init__(s, d, opt=''):
        s.K = [d['K']]; s.P = []; lev = d['lev']; s.S = []
        for l in range(lev, 0, -1):
            nc = d['nc'] // 2**(lev - l + 1); ns = d['ns'] // 2**(lev - l + 1)
            a = [P2(k) for k in nc]; q = sp.kron(sp.kron(sp.kron(a[0], a[1]), a[2]), sp.identity(3)); a = [PS(k) for k in ns]
            P = sp.block_diag([q] + [sp.kron(sp.kron(a[0], a[1]), a[2])] * d.get('nb', 1)).tocsr(); act = (s.K[-1].diagonal() > 0).astype(float); P = sp.diags(act) @ P
            P.eliminate_zeros(); s.P.append(P); s.K.append((P.T @ (s.K[-1] @ P)).tocsr())
        s.num = 0; s.cut = 0
        for i in range(lev):
            r = patches(s.K[i], d, lev, lev - i, opt); s.S.append(r); s.num += len(r[3]); s.cut += r[4]
        A = s.K[-1]; s.a = np.flatnonzero(A.diagonal() > 0); A = A[s.a][:, s.a]; s.e = 1 / np.sqrt(A.diagonal())
        A = sp.diags(s.e) @ A @ sp.diags(s.e) + 1e-13 * sp.identity(len(s.a)); s.A = sp.triu(A, format='csr'); s.sol = PyPardisoSolver(mtype=2); s.sol.factorize(s.A)
    def cyc(s, b, i=0):
        if i == len(s.S):
            x = np.zeros_like(b); x[s.a] = s.e * s.sol.solve(s.A, s.e * b[s.a]).ravel(); return x
        K = s.K[i]; pp, pd, fp, fac, _ = s.S[i]; x = np.zeros_like(b)
        sweep(K.indptr, K.indices, K.data, pp, pd, fp, fac, x, b, False)
        x += s.P[i] @ s.cyc(s.P[i].T @ (b - K @ x), i + 1)
        sweep(K.indptr, K.indices, K.data, pp, pd, fp, fac, x, b, True); return x
def ghost(d):
    M, S = [], []
    for n in d['nc']:
        m = np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]]) / 30; k = np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]]) / 3; I = (2 * np.arange(n)[:, None] + np.arange(3))
        r = np.repeat(I, 3, 1).ravel(); c = np.tile(I, 3).ravel(); f = lambda a: sp.coo_matrix((np.tile(a.ravel(), n), (r, c)), (2 * n + 1,) * 2).tocsr(); M.append(f(m)); S.append(f(k))
    k3 = lambda a, b, c: sp.kron(sp.kron(a, b), c); Q = d['h'] * (k3(S[0], M[1], M[2]) + k3(M[0], S[1], M[2]) + k3(M[0], M[1], S[2]) + k3(M[0], M[1], M[2]))
    return sp.block_diag([sp.kron(Q, sp.identity(3)), sp.csr_matrix((d['K'].shape[0] - d['NV'],) * 2)]).tocsr()
class Row:
    def __init__(s, d, how):
        Bd = np.asarray(abs(d['B']).sum(1)).ravel(); s.a = np.flatnonzero(Bd > 1e-8 * d['h']**2) if d.get('er', 0) == 0 else np.flatnonzero(d['Mp'].diagonal() > 0); s.how = how   # hats whose fluid is all in the lift's own region: nothing to hold
        # how: 'diag' own size over all fluid; 'diagi' own size over the fluid where the lattice acts; 'massi' the hats' mass matrix there
        Mp = d['Mp'][s.a][:, s.a]; Mi = d['Mm'][s.a][:, s.a]; s.C = d.get('er', 0) * Mp; s.m1 = Mi @ np.ones(len(s.a)); s.v = s.m1.sum(); Mi = Mi + s.C; s.di = Mi.diagonal(); s.Mi = Mi
        s.D = Mp.diagonal() if how == 'diag' else Mi.diagonal()
        if how[:4] == 'mass':
            Q = Mi if how == 'massi' else Mp; e = 1 / np.sqrt(Q.diagonal()); s.e = e
            s.A = sp.triu(sp.diags(e) @ Q @ sp.diags(e) + 1e-12 * sp.identity(len(e)), format='csr'); s.sol = PyPardisoSolver(mtype=2); s.sol.factorize(s.A)
    def solve(s, r): return r / s.D if s.how[:4] == 'diag' else s.e * s.sol.solve(s.A, s.e * r).ravel()
    def q(s, r): return r - s.m1 * (r.sum() / s.v)      # rows: total volume taken out (exact but for integration)
    def qt(s, p): return p - (s.m1 @ p) / s.v
def forces(d, x):
    return d['E0'] - x.T @ d['b'] - d['b'].T @ x + x.T @ (d['K'] @ x)
def gmres(d, mg, R, j, maxit, tol=1e-9):
    K, B = d['K'], d['B'][R.a]; n = K.shape[0]; b = np.r_[d['b'][:, j], R.q(d['g'][R.a, j])]
    def pre(r):      # block triangle: rows first, then the stiffness
        p = -R.solve(r[n:]); p = R.qt(p); return np.r_[mg.cyc(r[:n] - B.T @ p), p]
    # inner product: energy of the flow + rows' own mass (near-dependent functions then carry no weight)
    Mi = R.Mi; ip = lambda z: np.r_[K @ z[:n], Mi @ z[n:]]
    w = pre(b); Iw = ip(w); be = np.sqrt(w @ Iw); V = [w / be]; IV = [Iw / be]; Hs = np.zeros((maxit + 1, maxit)); xs = []
    for k in range(maxit):
        w = pre(np.r_[IV[k][:n] + B.T @ R.qt(V[k][n:]), R.q(B @ V[k][:n] - R.C @ R.qt(V[k][n:]))])
        for _ in range(2):
            for i in range(k + 1): c = IV[i] @ w; Hs[i, k] += c; w = w - c * V[i]
        Iw = ip(w); Hs[k + 1, k] = t = np.sqrt(max(w @ Iw, 1e-300)); V.append(w / t); IV.append(Iw / t)
        y = np.linalg.lstsq(Hs[:k + 2, :k + 1], np.r_[be, np.zeros(k + 1)], rcond=None)[0]; xs.append(y)
        rr = np.linalg.norm(Hs[:k + 2, :k + 1] @ y - np.r_[be, np.zeros(k + 1)]) / be
        if rr < tol: break
    Vm = np.array(V[:len(xs)])[:, :n].T; x = Vm @ xs[-1]; KV = Vm.T @ np.array(IV[:len(xs)])[:, :n].T; err = []
    for y in xs: z = xs[-1].copy(); z[:len(y)] -= y; err.append(float(max(z @ KV @ z, 0)))
    return x, np.array(err), rr
if __name__ == "__main__":
    globals()['CUT'] = float(dict(a.split('=') for a in sys.argv[2:]).get('cut', 1e-14)); o = dict(a.split('=') for a in sys.argv[2:]); t0 = time.time(); T = lambda m: print("%6.0f s" % (time.time() - t0), m, flush=True)
    kw = dict(sref=int(o.get('sref', 0)), gap=float(o.get('gap', .1)), lev=int(o.get('lev', 1)), law=o.get('law', 'S'), tau=o.get('tau', '1') == '1', scalar=o.get('scalar', 'body'), n=int(o.get('n', 4)))
    if 'off' in o: kw['off'] = tuple(map(float, o['off'].split(',')))
    if 'size' in o: kw['size'] = tuple(map(float, o['size'].split(',')))
    if 'org' in o: kw['org'] = tuple(map(float, o['org'].split(',')))
    if 'L' in o: kw['L'] = float(o['L']); kw['cxy'] = (kw['L'] / 2,) * 2
    if 'bodies' in o:     # bodies=cx,cy,cz,sx,sy,sz,ay,az;...
        import f4; v = [list(map(float, b.split(','))) for b in o['bodies'].split(':')]
        d = f4.assemble(float(o.get('L', 4)), [(b[:3], b[3:6], b[6:]) for b in v], lev=kw['lev'], n=kw['n'], smin=float(o.get('smin', .05)), edge=o.get('edge', '0') == '1', org=tuple(map(float, o['org'].split(','))) if 'org' in o else None, log=lambda *a: T(a), **({'off': kw['off']} if 'off' in kw else {}))
    else: d = assemble(log=lambda *a: T(a), **kw)
    d['scalar'] = kw['scalar']; T("assembled")
    d['K0'] = d['K']; d['er'] = float(o.get('er', 0)); d['K'] = d['K'] + float(o.get('ek', 0)) * sp.diags(d['K'].diagonal())
    out = dict(o=o, cells=[int(v) for v in d['nc']], h=float(d['h']), pts=d['pts'], slv=d.get('slv'), nnz=d['K'].nnz); act = d['K'].diagonal() > 0
    out['nv'] = int(act[:d['NV']].sum()); out['ns'] = int(act[d['NV']:].sum()); R0 = Row(d, 'diag'); out['np'] = len(R0.a); x = None
    dead = np.setdiff1d(np.arange(d['NP']), R0.a); out['deadrow'] = float(np.abs(d['g'][dead]).max()) if len(dead) else 0.; out['net'] = float(np.abs(d['g'].sum(0)).max())
    if float(o.get('eg', 0)):     # small energy of the plain lattice functions over whole cells (scalars: diagonal)
        Q = ghost(d); act = sp.diags((d['K0'].diagonal() > 0).astype(float)); d['K'] = d['K'] + float(o['eg']) * (act @ Q @ act) + 1e-8 * sp.diags(d['K0'].diagonal())
    d['K'] = d['K'].tocsr(); d['K'].sort_indices(); sv = lambda: json.dump(out, open(sys.argv[1], 'w'))
    for opt in o.get('opt', 'std').split(','):
        if o.get('steps', '1') == '0': break
        mg = MG(d, opt); T(("levels ready", mg.num, "cut", mg.cut)); out['patchnum'] = mg.num; out['cut'] = mg.cut
        for how in o.get('rows', 'diag,massi').split(','):
            R = Row(d, how); X = np.zeros_like(d['b']); r = {}
            for j in range(3):
                X[:, j], e, rr = gmres(d, mg, R, j, int(o.get('max', 160)))
                E = forces(d, X)[j, j]; ex = -2 * X[:, j] @ d['b'][:, j]
                s = lambda q, den: int(np.argmax(e < q * den)) + 1 if (e < q * den).any() else -1
                r['zxr'[j]] = dict(e8=s(1e-8, E), root8=s(1e-16, E), own8=s(1e-8, X[:, j] @ (d['K'] @ X[:, j])), k=len(e), res=float(rr), e=(e / E).tolist()[::4])
                T((opt, how, 'zxr'[j], {k: v for k, v in r['zxr'[j]].items() if k != 'e'}))
            out[opt + '_' + how] = r; out['Rg_' + opt + '_' + how] = forces(d, X).tolist(); out['rowres'] = float(np.abs(d['B'][R0.a] @ X - d['g'][R0.a]).max()); T(out['Rg_' + opt + '_' + how]); sv()
    sv()
