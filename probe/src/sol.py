"""python sol.py OUT set scene ...: can an iteration that only multiplies by the rows replace the full factoring? Rows A (scaled columns). Compared: QR; usual (Cholesky of the squared system, refined); iteration = conjugate gradients on L^-1 A'A L^-T, L from the squared system + 1e-13, products always A then A'; same with only the diagonal."""
from att import *
def rows(r, x, w, lab, L, chunk=4000):
    s = r.sc; R = np.zeros((0, s.N)); K = 0.; F = np.zeros((s.N, len(L)))
    for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
        gx, gy, xx, xy, yy, _ = s.rows(x[q], lab[q]); mu = np.full(len(q), s.mu)
        for i, b in enumerate(s.b): mu[lab[q] == i+1] = b.mu
        a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]).toarray(); K = K+A.T@A; R = la.qr(np.r_[R, A], mode='r', check_finite=False)[0][:s.N]
        for j, (i, f) in enumerate(L):
            t = lab[q] == i+1
            if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
    return R, K, F
def cg(B, Bt, F, P0, nmax, tol=1e-10):             # block-free: one load at a time; -> powers, steps to .1 % of P0, steps in all
    P = []; k1 = []; 
    for j in range(F.shape[1]):
        r = F[:, j].copy(); x = 0*r; p = r.copy(); rr = r@r; r0 = rr; hit = -1; e = 0.
        for k in range(1, nmax+1):
            q = B(p); a = rr/(q@q); x += a*p; e += a*rr; r -= a*Bt(q); n = r@r
            if hit < 0 and abs(e/P0[j]-1) < 1e-3: hit = k
            if n < tol**2*r0: break
            p = r+n/rr*p; rr = n
        P.append(e); k1.append((hit, k))
    return np.array(P), k1
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); o = dict(z.split('=') for z in sys.argv[2].split(',') if z)
    for t in sys.argv[3:]:
        r = build(t, o); L = lds(r); Tr_ = truth(r, t, o, L, 1.4, 3); x, w, lab = mpts(msh(r, t, o, 1.3, 1), 5); R, K, F = rows(r, x, w, lab, L); F = F@r.T; dg = np.sqrt((R**2).sum(0)); i = np.flatnonzero(~r.sc.dead_ & (dg > 1e-13*dg.max())); d = 1/dg[i]; A = R[:, i]*d; b = d[:, None]*F[i]; n = len(i); tr_ = np.diag(Tr_.P); pc = lambda P: (100*np.array(P)/tr_-100).round(2).tolist(); res = dict(task=t, n=n, names=r.names)
        U = la.qr(np.r_[A, 1e-12*np.eye(n)], mode='r')[0][:n]; y = la.solve_triangular(U, b, trans='T'); q = (y**2).sum(0); res['qr'] = pc(q); sv = la.svdvals(A); res['cond'] = float(sv[0]/sv[-1])
        S = A.T@A if 0 else K[np.ix_(i, i)]*d[:, None]*d; 
        for eps in (1e-13, 1e-11, 1e-9):
            try: C = la.cholesky(S+eps*np.eye(n), lower=True)
            except Exception: res['it%g' % eps] = 'no factor'; continue
            if eps == 1e-13:
                z = la.cho_solve((C, True), b)
                for _ in range(8): z += la.cho_solve((C, True), b-S@z)
                res['usual'] = pc((b*z).sum(0))
            g = la.solve_triangular(C, b, lower=True); P, k = cg(lambda p: A@la.solve_triangular(C, p, lower=True, trans='T'), lambda q_: la.solve_triangular(C, A.T@q_, lower=True), g, q, 150); res['it%g' % eps] = pc(P); res['k%g' % eps] = k
        P, k = cg(lambda p: A@p, lambda q_: A.T@q_, b, q, 1500); res['diag'] = pc(P); res['kd'] = k
        m = lambda v: max(v, key=abs) if not isinstance(v, str) else v; print(t, 'n', n, 'cond %.0e' % res['cond'], {k_: (m(v) if k_[0] != 'k' else (max(z[0] for z in v), max(z[1] for z in v), sum(z[0] < 0 for z in v))) for k_, v in res.items() if k_ not in ('task', 'n', 'names', 'cond')}, flush=True); out.write(json.dumps(res)+'\n'); out.flush()
