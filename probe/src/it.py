"""steps of an iterative solve of each form's system: full GMRES until the flow is within 1e-4 in the energy norm, at most 900; velocity: overlapping vertex patches (exact), free global numbers exact,
rows: exact Schur blocks a bit built with the patch solve. python it.py case gap h out"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl, scipy.sparse.linalg as spl, fo, cases
k, g, h, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; sc = cases.C[k](g); O = []; t = time.time()


def gm(K, P, b, err, m=900):
    """full GMRES, right side preconditioned; steps until err(x) < 1e-4"""
    sc_ = np.linalg.norm(b); Q = np.zeros((m + 1, len(b))); W = np.zeros((m, len(b))); H = np.zeros((m + 1, m)); Q[0] = b / sc_; q = 1.
    for j in range(m):
        W[j] = P @ Q[j]; w = K @ W[j]
        for _ in range(2): c = Q[:j + 1] @ w; H[:j + 1, j] += c; w -= c @ Q[:j + 1]
        H[j + 1, j] = np.linalg.norm(w); Q[j + 1] = w / H[j + 1, j]
        if j % 5 == 4:
            e = np.zeros(j + 2); e[0] = sc_; z = np.linalg.lstsq(H[:j + 2, :j + 1], e, rcond=None)[0]; q = float(err(z @ W[:j + 1]))
            if q < 1e-4: return j + 1, 0, q
    return m, 1, q


r = fo.Rig(sc, fo.lines(sc.L[0], h, .37), fo.lines(sc.L[1], h, .21), h)
for a in ('U', 'B', 'D', 'D10', 'N'):
    Z = r.resist(**fo.ARMS[a], info=True); y = r.sys; A = y['A'].tocsr(); n = y['n']; nf = len(y['dl']); Cc = sp.hstack([y['C'], sp.csr_matrix(y['Rf'])]).tocsr(); nr = Cc.shape[0]
    d = 1 / np.sqrt(A.diagonal()); Ad = (sp.diags(d) @ A @ sp.diags(d)).tocsr(); my = 2 * r.ny + 1; T = y['nt'] // 2; act = y['act']; ix, iy = (act % T) // my, (act % T) % my
    P = []
    for i in range(r.nx + 1):
        for j in range(r.ny + 1):
            q = np.where((abs(ix - 2 * i) < 2) & (abs(iy - 2 * j) < 2))[0]
            if len(q): w, V = np.linalg.eigh(Ad[q][:, q].toarray()); P.append((q, V[:, w > 1e-13 * w[-1]], 1 / w[w > 1e-13 * w[-1]]))
    B = sum((sp.coo_matrix((((V * w) @ V.T).ravel(), (np.repeat(q, len(q)), np.tile(q, len(q)))), shape=(n, n)).tocsr() for q, V, w in P), sp.csr_matrix((n, n))); B = (sp.diags(d) @ B @ sp.diags(d)).tocsr()
    X = B @ y['Gf']; Sf = np.linalg.inv(y['Sff'] - y['Gf'].T @ spl.splu(A.tocsc()).solve(y['Gf'])) if nf else np.zeros((0, 0))          # free numbers: exact Schur complement on the lattice part
    Sf = (Sf + Sf.T) / 2; AiG = spl.splu(A.tocsc()).solve(y['Gf']) if nf else np.zeros((n, 0))
    Ap = lambda v: np.concatenate([B @ v[:n] - AiG @ (Sf @ (v[n:n + nf] - AiG.T @ v[:n])), Sf @ (v[n:n + nf] - AiG.T @ v[:n])])
    C = y['C']; S = (C @ B @ C.T).toarray() + (lambda M: M @ Sf @ M.T)(y['Rf'] - C @ AiG); bit = y['keep'] // 3; M = np.zeros((nr, nr))
    for b in np.unique(bit): q = np.where(bit == b)[0]; w, V = np.linalg.eigh(S[np.ix_(q, q)]); w = np.maximum(w, 1e-14 * w[-1]); M[np.ix_(q, q)] = (V / w) @ V.T
    N = n + nf + nr; K = sp.bmat([[A, sp.csr_matrix(y['Gf']), C.T], [sp.csr_matrix(y['Gf'].T), sp.csr_matrix(y['Sff']), sp.csr_matrix(y['Rf'].T)], [C, sp.csr_matrix(y['Rf']), None]]).tocsr()
    Pc = spl.LinearOperator((N, N), lambda v: np.concatenate([Ap(v[:n + nf]), M @ v[n + nf:]])); e = []
    for m in range(y['nm']):
        if m < 3:
            F = y['z'][:, m]; E = Z[m, m]; KK = K[:n + nf, :n + nf]; e.append(gm(K, Pc, y['b'][:, m], lambda x: abs((x - F)[:n + nf] @ (KK @ (x - F)[:n + nf]))**.5 / E**.5))
    w = sl.eigvalsh(S + 1e-300 * np.eye(nr)) if nr < 3000 else [0, 0]; mw = sl.eigvalsh(sl.sqrtm(M).real @ S @ sl.sqrtm(M).real) if nr < 1500 else [0]
    o = dict(case=k, gap=g, h=h, arm=a, steps=[q[0] for q in e], err=[q[2] for q in e], schur=(float(w[0]), float(w[-1])), pre=(float(mw[0]), float(mw[-1]))); O.append(o); json.dump(O, open(out, 'w'))
    print(k, g, h, a, 'steps', [q[0] for q in e], 'energy error', ['%.0e' % q[2] for q in e], 'rows least/most %.1e %.1e' % (w[0], w[-1]), 'after blocks %.1e %.1e' % (mw[0], mw[-1]), '%.0f s' % (time.time() - t), flush=True)
