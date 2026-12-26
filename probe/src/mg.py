"""Solver steps of the plane rig (lattice part inside the rows): nested levels V_H = factor of the finest lattice x Q2(H), patches = a lattice corner's row with every
velocity function it meets, one symmetric multiplicative sweep down and up, outer GMRES. Count: steps until the energy of the error is 1e-8 of the field's, worst of the motions (and the level's column).
Control ('raw'): the same patches without the coarser levels. Spread: diagonally scaled stiffness inside the rows, dense, small lattices. python mg.py OUT SHAPE GAP H,H,.. LAWS [levels]"""
import sys, json, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
import f2
from f2 import *


def interp(nc, q):
    """1-D interpolation, order q, from nc cells to 2 nc cells"""
    M = sp.lil_matrix((2*nc*q+1, nc*q+1)); N = (lambda t: [1-t, t]) if q == 1 else (lambda t: [2*(t-.5)*(t-1), -4*t*(t-1), 2*t*(t-.5)])
    for k in range(2*nc*q+1):
        c = min(k//(2*q), nc-1); t = (k-2*q*c)/(2*q)
        for a, v in enumerate(N(t)):
            if abs(v) > 1e-14: M[k, c*q+a] = v
    return M.tocsr()


STAR = 0
def level(A, C, mx=0):
    """scaled saddle matrix and patches. A, C over all functions; dead ones left out"""
    d = A.diagonal(); al = d > 1e-12*d.max(); s = np.where(al, 1/np.sqrt(np.where(al, d, 1)), 0); Dg = sp.diags(s); A = Dg@A@Dg; C = C@Dg; nr = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); k = nr > 1e-9*nr.max(); r = np.where(k, 1/np.where(k, nr, 1), 0); C = (sp.diags(r)@C).tocsr(); C.eliminate_zeros()
    n, m = A.shape[0], C.shape[0]; S = sp.bmat([[A, C.T], [C, None]], format='csr'); pt = []; seen = np.zeros(n, bool)
    if STAR == 2:                                               # one cell: its nine nodes and its four rows
        my = m//(mx+1)-1; NX = 2*mx+1
        for c in range(mx*my):
            i, j = c % mx, c//mx; nd = ((2*i+np.arange(3))[:, None]+NX*(2*j+np.arange(3))[None, :]).ravel(); ix = np.r_[2*nd, 2*nd+1]; ix = ix[al[ix]]; rw = np.array([i+j*(mx+1), i+1+j*(mx+1), i+(j+1)*(mx+1), i+1+(j+1)*(mx+1)]); rw = rw[k[rw]]
            if not len(ix): continue
            seen[ix] = True; I = np.r_[ix, n+rw]; w, V = np.linalg.eigh(S[I][:, I].toarray()); g = abs(w) > 1e-10; pt.append((I, (V[:, g]/w[g])@V[:, g].T))
    else:
      for j in np.flatnonzero(k):
          ix = C.indices[C.indptr[j]:C.indptr[j+1]]; 
          if STAR: nd = ix//2; a_, b_ = j % (mx+1), j//(mx+1); ix = ix[(abs(nd % (2*mx+1)-2*a_) < 2) & (abs(nd//(2*mx+1)-2*b_) < 2)]
          seen[ix] = True; I = np.r_[ix, n+j]; w, V = np.linalg.eigh(S[I][:, I].toarray()); g = abs(w) > 1e-10; pt.append((I, (V[:, g]/w[g])@V[:, g].T))
    lost = np.flatnonzero(al & ~seen)
    if len(lost): pt.append((lost, np.linalg.pinv(A[lost][:, lost].toarray())))
    pt = [(I, Z, (lambda q: (q.indptr, q.indices, q.data))(S[I])) for I, Z in pt]; return dict(S=S, s=s, r=r, pt=pt, n=n, al=al, k=k)


def sweep(L, x, b, order):
    for I, Z, (p, c, v) in order(L['pt']): x[I] += Z@(b[I]-np.add.reduceat(v*x[c], p[:-1]))
    return x


HOLD = 0
def build(K, C, nx, ny, nl):
    out = []; Ps = []
    while True:
        out.append(level(K, C, nx))
        if nx % 2 or ny % 2 or min(nx, ny) <= 2: break
        P1 = sp.kron(interp(ny//2, 2), interp(nx//2, 2)); P = sp.kron(P1, sp.eye(2)).tocsr()
        if HOLD: I_, J_ = np.meshgrid(np.arange(nx+1), np.arange(ny+1)); P = (P@sp.diags(np.repeat(((I_ > 0) & (I_ < nx) & (J_ > 0) & (J_ < ny)).ravel(), 2).astype(float))).tocsr()
        Q = sp.kron(interp(ny//2, 1), interp(nx//2, 1)).tocsr()
        K = (P.T@K@P).tocsr(); C = (Q.T@C@P).tocsr(); f = out[-1]; nx //= 2; ny //= 2; Ps.append((P, Q))
    # transfers in the scaled unknowns: fine y = x / s
    T = []
    for a, b, (P, Q) in zip(out[:-1], out[1:], Ps):
        inv = lambda s: np.where(s > 0, 1/np.where(s > 0, s, 1), 0)
        T.append(sp.block_diag([sp.diags(inv(a['s']))@P@sp.diags(b['s']), sp.diags(inv(a['r']))@Q@sp.diags(b['r'])]).tocsr())
    S = out[-1]['S'].toarray(); w, V = np.linalg.eigh(S); g = abs(w) > 1e-10; out[-1]['inv'] = (V[:, g]/w[g])@V[:, g].T; return out, T


def cycle(L, T, l, b, nu=1):
    if l == len(L)-1: return L[l]['inv']@b
    x = np.zeros_like(b)
    for _ in range(nu): x = sweep(L[l], x, b, lambda p: p)
    x += T[l]@cycle(L, T, l+1, T[l].T@(b-L[l]['S']@x), nu)
    for _ in range(nu): x = sweep(L[l], x, b, reversed)
    return x


def gmres(S, M, b, x0, n, A, kmax, tol=1e-4):
    """right-preconditioned; returns first step at which the energy error is under tol^2 of the exact field's"""
    e0 = np.sqrt(x0[:n]@(A@x0[:n])); be = np.linalg.norm(b); V = [b/be]; Z = []; H = np.zeros((kmax+1, kmax))
    for k in range(kmax):
        z = M(V[-1]); Z.append(z); w = S@z
        for _ in range(2):
            for i, v in enumerate(V): h = v@w; H[i, k] += h; w = w-h*v
        H[k+1, k] = np.linalg.norm(w); V.append(w/H[k+1, k])
        if k < 40 or k % 10 == 9:
            y = np.linalg.lstsq(H[:k+2, :k+1], np.r_[be, np.zeros(k+1)], rcond=None)[0]; x = np.array(Z).T@y; e = x[:n]-x0[:n]; er = np.sqrt(e@(A@e))/e0
            if er < tol: return k+1, er
    return kmax, er


def grid(h, off=(.37, .21), q=8):
    return q*int(np.ceil((LX/h+1)/q)), q*int(np.ceil((LY/h+1)/q))


def cond(A, C, a):
    """spread of the scaled stiffness inside the rows (dense)"""
    al = np.flatnonzero(a['al']); S = a['S']; n = a['n']; Ad = S[al][:, al].toarray(); Cd = S[n+np.flatnonzero(a['k'])][:, al].toarray(); U, s, V = np.linalg.svd(Cd); r = int((s > 1e-9*s[0]).sum()); Z = V[r:].T; w = np.linalg.eigvalsh(Z.T@Ad@Z); return float(w[-1]/abs(w[0]))


def run(B, h, law, kmax=400, raw=True, nu=1):
    al_ = law.endswith('a') or law == 'P'; fit = {'P': 2, 'Ha': 1, 'Sa': 1}.get(law, 0); law = law.rstrip('a'); global HOLD; HOLD = law == 'P'; K, Bm, lat, inf = assemble(B, h, law, fit=fit); nl = inf['nl']; nx, ny, NX = inf['nx'], inf['ny'], inf['NX']; mx, my = (nx, ny) if al_ else grid(h)
    hold = np.zeros(K.shape[0]); hold[lat] = 1; hold[nl:] = 1; K = (sp.diags(hold)@K@sp.diags(hold)).tocsr(); Bm = (Bm@sp.diags(hold)).tocsr()
    # put into a lattice whose cell counts halve three times
    node = np.arange(nl//2); I, Jn = node % NX, node//NX; to = I+(2*mx+1)*Jn; E = sp.kron(sp.csr_matrix((np.ones(len(node)), (to, node)), ((2*mx+1)*(2*my+1), nl//2)), sp.eye(2)).tocsr(); v = np.arange((nx+1)*(ny+1)); F = sp.csr_matrix((np.ones(len(v)), ((v % (nx+1))+(mx+1)*(v//(nx+1)), v)), ((mx+1)*(my+1), len(v)))
    A = (E@K[:nl][:, :nl]@E.T).tocsr(); C = (F@Bm[:, :nl]@E.T).tocsr(); fv = E@K[:nl][:, nl:nl+4].toarray(); fp = F@Bm[:, nl:nl+4].toarray(); L, T = build(A, C, mx, my, nl); a = L[0]; S = a['S']; n = a['n']; act = np.r_[a['al'], a['k']]; ia = np.flatnonzero(act); rh = np.r_[a['s'][:, None]*fv, a['r'][:, None]*fp]; rh[~act] = 0
    Sa = S[ia][:, ia].tocsc(); eps = sp.diags(np.where(ia < n, 1e-13, -1e-11)); lu = sl.splu((Sa+eps).tocsc()); As = S[:n][:, :n]; out = []; m = len(a['r']); dg = np.r_[np.ones(n), np.ones(m)]
    for c in range(4):
        b = rh[:, c]
        if np.linalg.norm(b) < 1e-12*np.linalg.norm(rh): continue
        x = lu.solve(b[ia])
        for _ in range(4): x = x+lu.solve(b[ia]-Sa@x)
        x0 = np.zeros(len(b)); x0[ia] = x; b = S@x0; r = [gmres(S, lambda r: cycle(L, T, 0, r, nu), b, x0, n, As, 80)[0]]
        if raw: r.append(gmres(S, lambda r: sweep(a, sweep(a, 0*r, r, lambda p: p), r, reversed), b, x0, n, As, kmax)[0])
        out.append(r)
    o = np.array(out).max(0).tolist(); return dict(steps=o[0], raw=o[1] if raw else None, all=out, n=int(a['al'].sum()), levels=len(L), spread=cond(A, C, a) if law[0] != "P" and a['al'].sum() < 2500 else None, patch=max(len(p[0]) for p in a['pt']))


if __name__ == '__main__':
    out, shape, gap, hs, laws = sys.argv[1], sys.argv[2], float(sys.argv[3]), [float(z) for z in sys.argv[4].split(',')], sys.argv[5].split(','); res = []; nu = int(sys.argv[6]) if len(sys.argv) > 6 else 1; STAR = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    B0 = Body((4.3, 3.1), None, 1.) if shape == 'open' else Body((4.3, 3.1), None, 1e-3) if shape == 'none' else SH[shape](gap)
    for law in laws:
        for h in hs:
            t = time.time(); r = run(B0, h, law, nu=nu); r.update(shape=shape, gap=gap, h=h, law=law); res.append(r); print(shape, gap, 'h', h, law, r, round(time.time()-t, 1), flush=True); json.dump(res, open(out, 'w'))
