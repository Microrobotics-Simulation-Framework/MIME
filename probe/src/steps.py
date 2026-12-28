"""How many steps does a solver need that knows the room alone exactly and the body alone exactly? Block in rooms of growing size.
python steps.py scene Lx,Ly,Lz"""
import sys, json, time, copy, numpy as np, scipy.sparse as sp, pypardiso
import soft3 as s3, scene3 as sc
def fac(A, shift):
    A = sp.triu(A, format='csr').copy(); d = 1 / np.sqrt(np.maximum(A.diagonal(), 1e-300)); D = sp.diags(d); A = (D @ A @ D).tocsr(); A = (A + shift * sp.eye(A.shape[0], format='csr')).tocsr(); A.sort_indices(); A.indptr = A.indptr.astype(np.int32); A.indices = A.indices.astype(np.int32); ps = pypardiso.PyPardisoSolver(mtype=2); ps.set_iparm(1, 1); ps.set_iparm(2, 2); ps.set_iparm(24, 0); ps.factorize(A)
    return lambda r: d[:, None] * ps.solve(A, np.ascontiguousarray(d[:, None] * r)).reshape(r.shape)
def pinv(R):                                        # empty room: exact on flows, nothing on potentials without flow
    import scipy.linalg as la
    d = 1 / np.sqrt(R.diagonal()); w, V = la.eigh(R.toarray() * d * d[:, None], overwrite_a=True, driver='evd'); k = w > 1e-9 * w[-1]; print('empty room: numbers', len(w), 'without flow', int((~k).sum()), 'smallest with flow', w[k][0], flush=True); V = V[:, k]; w = w[k]; return lambda r: d[:, None] * (V @ ((V.T @ (d[:, None] * r)) / w[:, None]))
class Empty(s3.Model):                             # the room alone
    def pieces(s, n, nr):
        a, w = s3.gauss(4); g = np.stack(np.meshgrid(a, a, a, indexing='ij'), -1).reshape(-1, 3); w = np.einsum('i,j,k->ijk', w, w, w).ravel(); E = np.stack(np.meshgrid(*[np.arange(round(L / s.h)) for L in s.room], indexing='ij'), -1).reshape(-1, 3); E = E[(E[:, 1] + .5) * s.h > s.room[1] / 2] if s.mir else E
        for q in np.array_split(np.arange(len(E)), max(1, len(E) // 200)): yield (E[q][:, None] + g) * s.h, np.tile(w * s.h**3, (len(q), 1)), np.zeros(len(q), int)
    def factors(s, x): X, P, Q, dP, phi = super().factors(x); phi[:] = 0; phi[0, :, 0] = 1; return X, P, Q, dP, phi
def full(m, a): i0, i1 = m.sp[a], m.sp[a + 1]; p0, p1 = m.ip[i0], m.ip[i1]; U = sp.csr_matrix((m.val[p0:p1], m.idx[p0:p1] - i0, m.ip[i0:i1 + 1] - p0), (i1 - i0,) * 2); return (U + sp.triu(U, 1).T).tocsr()
S = sc.get(sys.argv[1]); L = np.array(eval(sys.argv[2]), float); sh = np.floor((L - S['room']) / 2); S['room'] = L.tolist()
S['bodies'][0]['c'] = [S['bodies'][0]['c'][0] + sh[0], L[1] / 2, S['bodies'][0]['c'][2] + sh[2]]
for l in S['loads'].values():
    for p in l: p['c'] = S['bodies'][0]['c']
m = s3.Model(S, near='auto', lay=(1,)); m.build(6, 6); e = Empty(S, near='auto', lay=(1,)); e.build(5, 5); nroom = m.fam[0][1]
for a in range(len(m.new)):
    A, R = full(m, a), full(e, a); kk = np.where(m.new[a][0] >= 0, m.new[a][0] - m.sp[a], -1); ke = np.where(e.new[a][0] >= 0, e.new[a][0] - e.sp[a], -1); rep = np.zeros(A.shape[0], int); i = np.flatnonzero(m.new[a][0] >= 0); rep[kk[i][::-1]] = i[::-1]; isr = rep < nroom; er = ke[rep[isr]]; assert (er >= 0).all() and len(er) == R.shape[0]
    b = m.b[m.sp[a]:m.sp[a + 1]]; g = A.diagonal(); ok = np.flatnonzero(g > 1e-22 * g.max()); A = A[ok][:, ok]; b = b[ok]; isr = isr[ok]; r_ = np.flatnonzero(isr); o_ = np.flatnonzero(~isr); keep = np.abs(b).max(0) > 1e-12 * np.abs(b).max(); b = b[:, keep]; touch = r_[np.asarray(abs(A[r_][:, o_]).sum(1)).ravel() > 0]; n_ = np.r_[touch, o_]; Rr = R[er][:, er]
    t = time.time(); FA = fac(A, 1e-10); tA = time.time() - t; x = FA(b)
    for _ in range(40): x += FA(b - A @ x)
    C0 = (b * x).sum(0); FR = fac(A[r_][:, r_], 1e-10); FB = fac(A[o_][:, o_], 1e-10); t = time.time(); FN = fac(A[n_][:, n_], 1e-10); tN = time.time() - t; FE = pinv(Rr)
    def P1(r): z = np.empty_like(r); z[r_] = FR(r[r_]); z[o_] = FB(r[o_]); return z
    def P2(r): z = np.zeros_like(r); z[r_] = FE(r[r_]); z[n_] += FN(r[n_]); return z
    for nm, P in (('two blocks', P1), ('empty room + body with the room splines it touches', P2)):
        x = np.zeros_like(b); r = b.copy(); z = P(r); p = z.copy(); rz = (r * z).sum(0); hit = {}; 
        for it in range(1, 301):
            q = A @ p; al = rz / (p * q).sum(0); x += al * p; r -= al * q; z = P(r); n = (r * z).sum(0); p = z + n / rz * p; rz = n; err = np.abs((b * x).sum(0) / C0 - 1).max()
            for tol in (1e-2, 1e-3, 1e-4, 1e-6):
                if err < tol and tol not in hit: hit[tol] = it
            if err < 1e-6: break
        row = dict(scene=sys.argv[1], room=L.tolist(), space=a, solver=nm, unknowns=[len(r_), len(o_)], near=len(touch), steps={str(k): v for k, v in hit.items()}, factor_all=round(tA, 1), factor_near=round(tN, 1)); print(json.dumps(row), flush=True); open('steps.jsonl', 'a').write(json.dumps(row) + '\n')
