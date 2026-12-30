"""Where does one step's matrix need doubles?  python prec.py SCENE [n=5]
The matrix of one implicit step is made twice: products of functions in doubles, and the same products in singles (added up in doubles).
Everything is scaled to unit diagonal; the helper term is h x identity. Answers = work of every load on every answer (C), held against doubles with helper 1e-12.
Rows: helper alone; entries rounded to singles; products in singles; factor in singles as a preconditioner of the double matrix (steps to 1e-10 in energy); everything in singles."""
import sys, time, json, numpy as np, scipy.linalg as la, scipy.linalg.blas as bl, scipy.sparse as sp, lay, soft3 as s3, scene3 as sc
a = dict(v.split('=', 1) for v in sys.argv[2:]); n = int(a.get('n', 5)); S = sc.get(sys.argv[1]); say = lambda **k: print(json.dumps(k), flush=True)
class Single:                                      # the products of one piece in singles
    @staticmethod
    def dsyrk(al, B, lower=1, trans=0): return bl.ssyrk(1., np.asfortranarray(B, np.float32), lower=lower, trans=trans).astype(float)
def make(single):
    s3.bl = Single if single else bl; t = time.time(); m = lay.Model(S, 1., .5, 'auto', 1., 1e6, (1,), 0., wall=False, mirror=True); m.build(n, n); i1 = m.sp[1]; p = m.ip[i1]; A = sp.csr_matrix((m.val[:p], m.idx[:p], m.ip[:i1 + 1]), (i1, i1)).toarray(); A = np.triu(A); A = A + np.triu(A, 1).T; F = m.b[:i1]; say(made='single' if single else 'double', N=int(i1), N_all=int(m.N), points=m.npt, functions=round(m.nfun / m.npt), nnz=int(p), sec=round(time.time() - t, 1), blas=m.tm['blas'], rows=m.tm['rows'], put=m.tm['put']); return A, F
A, F = make(False); d0 = np.diag(A).copy(); on = d0 > 1e-22 * d0.max(); A = A[np.ix_(on, on)]; F = F[on]; d = 1 / np.sqrt(np.diag(A)); A *= d; A *= d[:, None]; F = d[:, None] * F; F = F[:, np.abs(F).max(0) > 0]; N = len(A)
def solve(M, h, ty=np.float64):
    M = np.array(M, ty, order='F'); M[np.diag_indices(N)] += ty(h); return la.cholesky(M, lower=True, overwrite_a=True, check_finite=False)
def ans(L, b): return la.cho_solve((L, True), np.asarray(b, L.dtype), check_finite=False).astype(float)
def off(C):                                        # worst load, worst mixture in % of the reference
    g = np.sqrt(np.diag(C0)); one = 100 * np.abs(np.diag(C) / np.diag(C0) - 1).max(); v, U = np.linalg.eigh(C0 / g / g[:, None]); k = v > 1e-7 * v.max(); U = U[:, k] / np.sqrt(v[k]); w = np.linalg.eigvalsh(U.T @ (C / g / g[:, None]) @ U) - 1; return round(float(one), 5), round(float(100 * np.abs(w).max()), 5)
def steps(L, h, most=60):                          # conjugate gradients in doubles, L in singles; all loads side by side
    x = np.zeros_like(F); r = F.copy(); z = ans(L, r); p = z.copy(); rz = (r * z).sum(0); r0 = rz.copy(); o = []
    for i in range(1, most + 1):
        q = A @ p + h * p; al = rz / (p * q).sum(0); x += al * p; r -= al * q; z = ans(L, r); w = (r * z).sum(0); o.append(float((np.abs(w) / r0).max()))
        if not np.isfinite(o[-1]) or o[-1] < 1e-14: break
        p = z + w / rz * p; rz = w
    at = lambda e: next((i + 1 for i, v in enumerate(o) if v < e), None); return dict(to_1e6=at(1e-6), to_1e10=at(1e-10), last=o[-1], off=off(F.T @ x))
L = solve(A, 1e-12); x = ans(L, F)
for _ in range(3): x += ans(L, F - A @ x - 1e-12 * x)
C0 = F.T @ x; v = np.random.default_rng(0).normal(size=N); u = v.copy()
for _ in range(30): v = A @ v; v /= np.linalg.norm(v); u = ans(L, u); u /= np.linalg.norm(u)
say(N=N, greatest=float(v @ (A @ v)), least=float(u @ (A @ u)), loads=F.shape[1]); del L
if N < 13000: t = time.time(); e = la.eigvalsh(A, overwrite_a=False, check_finite=False); say(eig_below={k: int((e < float(k)).sum()) for k in ('1e-12', '1e-10', '1e-8', '1e-7', '1e-6', '1e-5', '1e-4')}, least=float(e[0]), greatest=float(e[-1]), sec=round(time.time() - t))
def tell(name, M, h, ty=np.float64, cg=False):
    t = time.time()
    try: L = solve(M, h, ty)
    except la.LinAlgError as q: say(row=name, helper=h, result='factor fails: ' + str(q)[:50]); return
    o = dict(row=name, helper=h, off=off(F.T @ ans(L, F)))
    if cg: o.update(steps(L, h))
    o['sec'] = round(time.time() - t, 1); say(**o)
H = (1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5)
for h in H: tell('helper alone, doubles', A, h)
R = A.astype(np.float32)
for h in (1e-10, 1e-8, 1e-7, 1e-6): tell('entries rounded to singles, rest doubles', R, h)
for h in H[1:]: tell('factor in singles, residual in doubles', A, h, np.float32, True)
for h in (1e-6, 1e-5):                             # the helper only in the singles' factor; the double matrix keeps 1e-10
    try: say(row='factor in singles with its own helper, double matrix with 1e-10', helper=h, **steps(solve(A, h, np.float32), 1e-10, 200))
    except la.LinAlgError: say(row='factor in singles with its own helper, double matrix with 1e-10', helper=h, result='factor fails')
for h in H[2:]: tell('all in singles from the matrix on', R, h, np.float32)
del R; B, _ = make(True); B = B[np.ix_(on, on)]; B *= d; B *= d[:, None]; say(row='products in singles: greatest change of an entry of the scaled matrix', change=float(np.abs(B - A).max()))
for h in (1e-10, 1e-8, 1e-7, 1e-6): tell('products in singles, rest doubles', B, h)
