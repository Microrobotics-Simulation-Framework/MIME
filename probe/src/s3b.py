"""3-D, block solver: stiffness by nested levels with one-cell velocity patches (81 numbers square), rows by their own size; no factor ('P': chi = 1, free walls, no plate share) as the plain case. python s3b.py OUT H LAW [one=1]"""
import sys, json, time
import s3; from s3 import *
_f = s3.factor
def factor(X, h, law):
    if law != 'P': return _f(X, h, law)
    c, gc, s, gs = _f(X, h, 'S'); return np.ones(len(X)), np.zeros_like(X), s, gs
s3.factor = factor


PR, CUT = np.float32, 1e-7
def vlev(A, N):
    d = A.diagonal(); al = d > 1e-12*d.max(); s = np.where(al, 1/np.sqrt(np.where(al, d, 1)), 0); A = (sp.diags(s)@A@sp.diags(s)).tocsr(); A.eliminate_zeros(); A.sort_indices(); NV = 2*N+1; tr = np.arange(3); c = np.stack(np.unravel_index(np.arange(N**3), (N,)*3), 1); col = (c % 3)@np.array([9, 3, 1]); pt = []; nn = A.shape[0]; tot = 0
    for q in range(27):
        cs = c[col == q]; nd = (((2*cs[:, 0, None]+tr)[:, :, None, None]*NV+(2*cs[:, 1, None]+tr)[:, None, :, None])*NV+(2*cs[:, 2, None]+tr)[:, None, None, :]).reshape(len(cs), 27); I = (3*nd[:, :, None]+tr).reshape(len(cs), 81); keep = al[I].any(1); I = I[keep]
        if not len(I): continue
        Z = np.stack([A[i][:, i].toarray() for i in I]); w, V = np.linalg.eigh(Z); iw = np.where(w > CUT, 1/np.where(w > CUT, w, 1), 0); pt.append((I, np.einsum('pik,pk,pjk->pij', V, iw, V).astype(PR))); tot += len(I)*81*81
    return dict(S=A, s=s, al=al, pt=pt, n=nn, stored=tot)


def gmr(S, M, b, kmax, tol):
    be = np.linalg.norm(b); V = np.zeros((kmax+1, len(b)), np.float32 if len(b) > 3e5 else float); Z = np.zeros((kmax, len(b)), V.dtype); V[0] = b/be; H = np.zeros((kmax+1, kmax)); ys = []
    for k in range(kmax):
        Z[k] = M(V[k].astype(float)); w = S@Z[k].astype(float)
        for _ in range(2): q = V[:k+1]@w; H[:k+1, k] += q; w = w-q@V[:k+1]
        H[k+1, k] = np.linalg.norm(w); V[k+1] = w/H[k+1, k]; r = np.r_[be, np.zeros(k+1)]; y = np.linalg.lstsq(H[:k+2, :k+1], r, rcond=None)[0]; ys.append(y); re = np.linalg.norm(H[:k+2, :k+1]@y-r)/be
        if re < tol: break
    return Z, ys, re


if __name__ == '__main__':
    out, h, law = sys.argv[1], float(sys.argv[2]), sys.argv[3]; one = 'one=1' in sys.argv; dbl = 'dbl' in sys.argv
    if dbl: PR, CUT = np.float64, 1e-12
    t0 = time.time(); N, A, B, F, G = assemble(h, law, 8 if h == 1 else 4); L = [vlev(A, N)]; T = []; M = N
    while not one and M % 2 == 0 and M > 3:
        P = sp.kron(sp.kron(sp.kron(interp(M//2, 2), interp(M//2, 2)), interp(M//2, 2)), sp.eye(3)).tocsr(); A = (P.T@A@P).tocsr(); M //= 2; a = L[-1]; b = vlev(A, M); T.append((sp.diags(np.where(a['s'] > 0, 1/np.where(a['s'] > 0, a['s'], 1), 0))@P@sp.diags(b['s'])).tocsr()); L.append(b)
    if not one: w, V = np.linalg.eigh(L[-1]['S'].toarray()); g = w > 1e-10; L[-1]['inv'] = (V[:, g]/w[g])@V[:, g].T
    a = L[0]; As = a['S']; n = a['n']; B = B@sp.diags(a['s']); nr = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); k = nr > 1e-9*nr.max(); B = (sp.diags(1/nr[k])@B[k]).tocsr(); S = sp.bmat([[As, B.T], [B, None]], format='csr'); R = -np.r_[a['s'][:, None]*F, G[k]/nr[k][:, None]]; res = dict(h=h, law=law, one=one, N=N, unknowns=int(a['al'].sum()), rows=int(k.sum()), stored_a_cell=a['stored']/(SIDE/h)**3, stored_total=a['stored'], steps=[], left=[])
    def Mi(r): p = -r[n:]; return np.r_[cycle(L, T, 0, r[:n]-B.T@p) if not one else sweep(a, sweep(a, 0*r[:n], r[:n]-B.T@p), r[:n]-B.T@p, True), p]
    print('ready', N, res['unknowns'], len(L), round(time.time()-t0), flush=True)
    if dbl:                                                    # stiffness alone, same cycle
        Z, ys, re = gmr(As, lambda r: cycle(L, T, 0, r), R[:n, 1], 200, 1e-7); xt = ys[-1]@Z[:len(ys)]; e0 = xt@(As@xt); res['stiffness_alone'] = next(i+1 for i, y in enumerate(ys) if (lambda e: e@(As@e))(y@Z[:i+1]-xt) < 1e-8*e0); print(res, flush=True)
    for c in ((1, 0) if dbl else (1, 0, 2, 3)):
        Z, ys, re = gmr(S, Mi, R[:, c], 260, 1e-7); Zv = Z[:len(ys), :n].astype(float); xt = ys[-1]@Zv; e0 = xt@(As@xt); step = None
        for i, y in enumerate(ys):
            e = y@Zv[:i+1]-xt
            if e@(As@e) < 1e-8*e0: step = i+1; break
        res['steps'].append(step); res['left'].append(float(re)); print(res, round(time.time()-t0), flush=True); json.dump(res, open(out, 'w'))
