"""python helper.py OUT scene ... : can the usual (squared, lifted) factor serve as a helper for steps on the rows themselves? (seat R7IN2, card 5)
Reference: r7con's QR answer. Steps: least-squares conjugate gradients (never forms the square) with the lifted factor as change of unknowns."""
import con; from con import *
def go(t, f=1., lifts=(1e-13, 1e-12, 1e-10), top=400):
    r = build(t, f, dict(marks='/'.join('%g' % (.2*5.**-k) for k in range(8)), pose='')); L = lds(r); M = msh(r, 1.4, 3); x, w, lab = mpts(M, 4); s = r.sc; R = np.zeros((0, s.N)); K = 0.; F = np.zeros((s.N, len(L)))
    for q in np.array_split(np.arange(len(x)), max(1, len(x)//4000)):
        gx, gy, xx, xy, yy, _ = s.rows(x[q], lab[q]); mu = np.full(len(q), s.mu)
        for i, b in enumerate(s.b): mu[lab[q] == i+1] = b.mu
        a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]).tocsr(); K = K+(A.T@A).toarray(); c = np.flatnonzero(np.diff(A.tocsc().indptr)); D = A[:, c].toarray(); D = la.qr(D, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)]; E = np.zeros((len(D), s.N)); E[:, c] = D; R = np.r_[R, E]
        if len(R) > 3*s.N: R = la.qr(R, mode='r', overwrite_a=True, check_finite=False)[0][:s.N]
        for j, (i, g) in enumerate(L):
            k = lab[q] == i+1
            if k.any(): v = g(x[q][k])*w[q][k][:, None]; F[:, j] += gy[k].T@v[:, 0]-gx[k].T@v[:, 1]
    F = comb(r, F); dg = np.sqrt((R**2).sum(0)); i = np.flatnonzero(~s.dead_ & (dg > 1e-13*dg.max())); d = 1/dg[i]; n = len(i); R = la.qr(R[:, i]*d, mode='r', check_finite=False)[0][:n]; b = d[:, None]*F[i]; U = la.qr(np.r_[R, 1e-12*np.eye(n)], mode='r', check_finite=False)[0][:n]; y = la.solve_triangular(U, b, trans='T'); P0 = (y*y).sum(0); A = K[np.ix_(i, i)]*d[:, None]*d; o = []
    for lift in lifts:
        try: C = la.cholesky(A+lift*np.eye(n), lower=False, check_finite=False)
        except Exception as e: o.append(dict(task=t, lift=lift, fail='no factor')); continue
        z = la.cho_solve((C, False), b); u = z.copy()
        for _ in range(8): u += la.cho_solve((C, False), b-A@u)
        us = 100*((b*u).sum(0)/P0-1); B = la.solve_triangular(C, R.T, trans='T', check_finite=False).T; h = la.solve_triangular(C, b, trans='T', check_finite=False); st = np.full(b.shape[1], -1)       # unknowns v = C z; min |B v|^2/2 - h.v, one load at a time together
        v = np.zeros_like(h); g = h.copy(); p = g.copy(); gg = (g*g).sum(0); last = None; ok = np.ones(b.shape[1], bool); tr = {}
        for k in range(1, top+1):
            q = B@p; al = gg/(q*q).sum(0); v += al*p; g -= al*(B.T@q); g2 = (g*g).sum(0); p = g+g2/gg*p; gg = g2; e = 100*((h*v).sum(0)/P0-1); st[(st < 0) & (abs(e) < .1)] = k
            if k in (1, 3, 10, 30, 100, 300): tr[k] = float('%.3g' % abs(e).max())
            if (st > 0).all() and k > 12: break
        o.append(dict(task=t, lift=lift, n=n, usual=float('%.3g' % abs(us).max()), steps_to_01=st.tolist(), after=tr))
    return o
if __name__ == '__main__':
    for t in sys.argv[2:]:
        s = time.time()
        for r in go(t): r['sec'] = round(time.time()-s); print(json.dumps(r), flush=True); open(sys.argv[1], 'a').write(json.dumps(r)+'\n')
