"""Block solver: stiffness by nested levels with one-cell velocity patches (factor of the finest lattice kept), rows by their own size. python bl.py OUT SHAPE GAP H,H LAWS [one=1]"""
import sys, json, time
import mg; from mg import *


def alev(A, nx, ny):
    d = A.diagonal(); al = d > 1e-12*d.max(); s = np.where(al, 1/np.sqrt(np.where(al, d, 1)), 0); A = (sp.diags(s)@A@sp.diags(s)).tocsr(); A.eliminate_zeros(); NX = 2*nx+1; pt = []
    for c in range(nx*ny):
        i, j = c % nx, c//nx; nd = ((2*i+np.arange(3))[:, None]+NX*(2*j+np.arange(3))[None, :]).ravel(); I = np.r_[2*nd, 2*nd+1]; I = I[al[I]]
        if len(I): w, V = np.linalg.eigh(A[I][:, I].toarray()); g = w > 1e-11; q = A[I]; pt.append((I, (V[:, g]/w[g])@V[:, g].T, (q.indptr, q.indices, q.data)))
    return dict(S=A, s=s, al=al, pt=pt)


def abuild(K, nx, ny, one=False):
    L = [alev(K, nx, ny)]; T = []
    while not one and nx % 2 == 0 and ny % 2 == 0 and min(nx, ny) > 2:
        P = sp.kron(sp.kron(interp(ny//2, 2), interp(nx//2, 2)), sp.eye(2)).tocsr()
        if mg.HOLD: I_, J_ = np.meshgrid(np.arange(nx+1), np.arange(ny+1)); P = (P@sp.diags(np.repeat(((I_ > 0) & (I_ < nx) & (J_ > 0) & (J_ < ny)).ravel(), 2).astype(float))).tocsr()
        K = (P.T@K@P).tocsr(); nx //= 2; ny //= 2; a = L[-1]; b = alev(K, nx, ny); T.append((sp.diags(np.where(a['s'] > 0, 1/np.where(a['s'] > 0, a['s'], 1), 0))@P@sp.diags(b['s'])).tocsr()); L.append(b)
    if not one: w, V = np.linalg.eigh(L[-1]['S'].toarray()); g = w > 1e-11; L[-1]['inv'] = (V[:, g]/w[g])@V[:, g].T
    return L, T


def run(B, h, law, one=False):
    al_ = law.endswith('a') or law == 'P'; fit = {'P': 2, 'Ha': 1, 'Sa': 1}.get(law, 0); lw = law.rstrip('a'); mg.HOLD = law == 'P'; K, Bm, lat, inf = assemble(B, h, lw, fit=fit); nl = inf['nl']; nx, ny, NX = inf['nx'], inf['ny'], inf['NX']; mx, my = (nx, ny) if al_ else grid(h)
    hold = np.zeros(K.shape[0]); hold[lat] = 1; hold[nl:] = 1; K = (sp.diags(hold)@K@sp.diags(hold)).tocsr(); Bm = (Bm@sp.diags(hold)).tocsr(); node = np.arange(nl//2); to = node % NX+(2*mx+1)*(node//NX); E = sp.kron(sp.csr_matrix((np.ones(len(node)), (to, node)), ((2*mx+1)*(2*my+1), nl//2)), sp.eye(2)).tocsr()
    A = (E@K[:nl][:, :nl]@E.T).tocsr(); C = (Bm[:, :nl]@E.T).tocsr(); L, T = abuild(A, mx, my, one); a = L[0]; As = a['S']; n = As.shape[0]; C = C@sp.diags(a['s']); nr = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); k = nr > 1e-9*nr.max(); C = (sp.diags(1/nr[k])@C[k]).tocsr(); m = C.shape[0]; S = sp.bmat([[As, C.T], [C, None]], format='csr'); rh = -np.r_[a['s'][:, None]*(E@K[:nl][:, nl:nl+4].toarray()), Bm[:, nl:nl+4].toarray()[k]/nr[k][:, None]]
    ia = np.r_[np.flatnonzero(a['al']), n+np.arange(m)]; Sa = S[ia][:, ia].tocsc(); lu = sl.splu((Sa+sp.diags(np.where(ia < n, 1e-13, -1e-11))).tocsc())
    def M(r): p = r[n:]*-1.; return np.r_[cycle(L, T, 0, r[:n]-C.T@p) if not one else sweep(a, sweep(a, 0*r[:n], r[:n]-C.T@p, lambda q: q), r[:n]-C.T@p, reversed), p]
    out = []
    for c in range(4):
        b = rh[ia, c]
        if np.linalg.norm(b) < 1e-12*np.linalg.norm(rh): continue
        x = lu.solve(b)
        for _ in range(4): x = x+lu.solve(b-Sa@x)
        x0 = np.zeros(n+m); x0[ia] = x; b = S@x0; out.append(gm(S, M, b, x0, n, As, 200))
    y = lu; q = None
    if m < 700: X = lu.solve(np.vstack([np.zeros((len(ia)-m, m)), np.eye(m)]))[-m:]; w = np.sort(-1/np.linalg.eigvalsh((X+X.T)/2)) if False else None
    return dict(steps=max(out), all=out, n=int(a['al'].sum()), rows=m, levels=len(L), patch=max(len(p[0]) for p in a['pt']))


def gm(S, M, b, x0, n, A, kmax, tol=1e-4):
    e0 = np.sqrt(x0[:n]@(A@x0[:n])); be = np.linalg.norm(b); V = np.zeros((kmax+1, len(b))); Z = np.zeros((kmax, len(b))); V[0] = b/be; H = np.zeros((kmax+1, kmax))
    for k in range(kmax):
        Z[k] = M(V[k]); w = S@Z[k]
        for _ in range(2): q = V[:k+1]@w; H[:k+1, k] += q; w = w-q@V[:k+1]
        H[k+1, k] = np.linalg.norm(w); V[k+1] = w/H[k+1, k]; y = np.linalg.lstsq(H[:k+2, :k+1], np.r_[be, np.zeros(k+1)], rcond=None)[0]; e = y@Z[:k+1, :n]-x0[:n]
        if np.sqrt(e@(A@e)) < tol*e0: return k+1
    return kmax


if __name__ == '__main__':
    out, shape, gap, hs, laws = sys.argv[1], sys.argv[2], float(sys.argv[3]), [float(z) for z in sys.argv[4].split(',')], sys.argv[5].split(','); one = len(sys.argv) > 6; res = []; B0 = Body((4.3, 3.1), None, 1.) if shape == 'open' else Body((4.3, 3.1), None, 1e-3) if shape == 'none' else SH[shape](gap)
    for law in laws:
        for h in hs: t = time.time(); r = run(B0, h, law, one); r.update(shape=shape, gap=gap, h=h, law=law, one=one); res.append(r); print(shape, gap, law, 'h', h, 'steps', r['steps'], r['all'], 'n', r['n'], 'rows', r['rows'], 'levels', r['levels'], 'patch', r['patch'], round(time.time()-t, 1), flush=True); json.dump(res, open(out, 'w'))
