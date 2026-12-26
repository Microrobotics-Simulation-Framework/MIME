"""3-D look at the solver: cubic room of side 4, level plate 1 x 1 x .5 at gap .1. Lattice velocity Q2 (3 parts) x factor chi (1 - T), one row a lattice corner. No film unknown (the lift alone fills T = 1).
Patches: a row with every velocity it meets (376 numbers square), 64 colours, sweep down and up, nested levels with the finest factor. python s3.py OUT H LAW [one=1]"""
import sys, json, time
import numpy as np, scipy.sparse as sp
from mg import interp
SIDE = 4.; C = np.array([2.07, 1.93, .35]); HALF = np.array([.5, .5, .25]); OFF = np.array([.37, .21, .29])


def factor(X, h, law):
    q = np.maximum(abs(X-C)-HALF, 0)*np.sign(X-C); db = np.linalg.norm(q, axis=1); gb = q/db[:, None]; ds = [db]; gs = [gb]
    for k in range(3):
        e = np.zeros_like(X); e[:, k] = 1; ds += [X[:, k], SIDE-X[:, k]]; gs += [e, -e]
    D = X[:, 2]+db; gD = gb.copy(); gD[:, 2] += 1; t = np.clip(D/h-1, 0, 1); m = t*t*(3-2*t); gm = (6*t*(1-t)/h)[:, None]*gD; S = np.zeros(len(X)) if law == 'H' else np.ones(len(X)); gS = np.zeros_like(X); a0 = None
    for d, g in zip(ds, gs):
        if law == 'H': a, da = 1/d, -1/d**2
        else: i = d < 2*h; u = np.where(i, d/(2*h), 1.); a = i*(1-u)**2/u; da = i*(1-1/u**2)/(2*h)
        if a0 is None: a0, g0 = a, da[:, None]*g
        S = S+a; gS = gS+da[:, None]*g
    chi = 1/S; gc = -gS/S[:, None]**2; s = a0*chi; gs_ = g0*chi[:, None]+a0[:, None]*gc
    return chi*m, gc*m[:, None]+chi[:, None]*gm, s*m, gs_*m[:, None]+s[:, None]*gm


def assemble(h, law, n):
    N = int(np.ceil((SIDE/h+1)/n))*n; o = (OFF-1)*h; NV = 2*N+1; g, w = np.polynomial.legendre.leggauss(5); g = (g+1)/2; w = w/2; sq = lambda t: np.stack([2*(t-.5)*(t-1), -4*t*(t-1), 2*t*(t-.5)], 1); dq = lambda t: np.stack([4*t-3, -8*t+4, 4*t-1], 1)/h
    I, Jc, V, RI, RJ, RV = [], [], [], [], [], []; F = np.zeros((3*NV**3, 4)); G = np.zeros(((N+1)**3, 4)); br = [np.r_[0., C[k]-HALF[k], C[k]+HALF[k], SIDE] for k in range(3)]; tr = np.arange(3)
    for c in np.ndindex(N, N, N):
        lo = o+np.array(c)*h; hi = lo+h; P, W = [], []; iv = []
        for k in range(3): e = np.unique(np.clip(br[k], lo[k], hi[k])); e = np.unique(np.r_[max(lo[k], 0), e, min(hi[k], SIDE)]); e = e[(e >= max(lo[k], 0)-1e-14) & (e <= min(hi[k], SIDE)+1e-14)]; iv.append([(a, b) for a, b in zip(e[:-1], e[1:]) if b-a > 1e-12])
        for a in iv[0]:
            for b in iv[1]:
                for d in iv[2]:
                    if all(abs((u+v)/2-C[k]) < HALF[k] for k, (u, v) in enumerate((a, b, d))): continue
                    x, y, z = (u+(v-u)*g for u, v in (a, b, d)); P.append(np.stack(np.meshgrid(x, y, z, indexing='ij'), -1).reshape(-1, 3)); W.append((w[:, None, None]*w[None, :, None]*w[None, None, :]).ravel()*np.prod([v-u for u, v in (a, b, d)]))
        if not P: continue
        X = np.concatenate(P); W = np.concatenate(W); ch, gc, s, gs = factor(X, h, law); T = (X-lo)/h; a, b, d = (sq(T[:, k]) for k in range(3)); da, db, dd = (dq(T[:, k]) for k in range(3)); T3 = lambda p, q, r: np.einsum('pi,pj,pk->pijk', p, q, r).reshape(len(X), 27)
        f = T3(a, b, d); D = np.stack([T3(da, b, d), T3(a, db, d), T3(a, b, dd)], -1)*ch[:, None, None]+f[:, :, None]*gc[:, None, :]; M = np.einsum('p,pai,pbj->aibj', W, D, D, optimize=True); K = M.transpose(0, 3, 2, 1).copy(); tc = np.einsum('aibi->ab', M)
        for i in range(3): K[:, i, :, i] += tc
        nd = (((2*c[0]+tr)[:, None, None]*NV+(2*c[1]+tr)[None, :, None])*NV+(2*c[2]+tr)[None, None, :]).ravel(); ix = (3*nd[:, None]+tr).ravel(); I.append(np.repeat(ix, 81)); Jc.append(np.tile(ix, 81)); V.append(K.reshape(81, 81).ravel())
        l = lambda t: np.stack([1-t, t], 1); hat = np.einsum('pi,pj,pk->pijk', l(T[:, 0]), l(T[:, 1]), l(T[:, 2])).reshape(len(X), 8); rr = (((c[0]+tr[:2])[:, None, None]*(N+1)+(c[1]+tr[:2])[None, :, None])*(N+1)+(c[2]+tr[:2])[None, None, :]).ravel(); B = np.einsum('p,pr,pai->rai', W, hat, D, optimize=True).reshape(8, 81); RI.append(np.repeat(rr, 81)); RJ.append(np.tile(ix, 8)); RV.append(B.ravel())
        # data: share x (speed along x, speed along z, turning about y); and a smooth force
        r = X-C; o1 = np.zeros(len(X)); U = [np.stack([o1+1, o1, o1], 1), np.stack([o1, o1, o1+1], 1), np.stack([r[:, 2], o1, -r[:, 0]], 1)]; gU = np.zeros((3, 3, 3)); gU[2, 0, 2] = 1; gU[2, 2, 0] = -1
        for q in range(3):
            L = U[q][:, :, None]*gs[:, None, :]+s[:, None, None]*gU[q][None]; F[ix, q] += np.einsum('p,pij,paj->ai', W, L+L.transpose(0, 2, 1), D, optimize=True).ravel(); np.add.at(G[:, q], rr, hat.T@(W*np.trace(L, axis1=1, axis2=2)))
        fo = np.stack([X[:, 1]*(4-X[:, 2]), X[:, 2]*X[:, 0], (X[:, 0]-1)*X[:, 1]], 1); F[ix, 3] += np.einsum('p,pa,pi->ai', W*ch, f, fo).ravel()
    f = np.concatenate; return N, sp.csr_matrix((f(V), (f(I), f(Jc))), (3*NV**3,)*2), sp.csr_matrix((f(RV), (f(RI), f(RJ))), ((N+1)**3, 3*NV**3)), F, G


def level(A, B, N):
    d = A.diagonal(); al = d > 1e-12*d.max(); s = np.where(al, 1/np.sqrt(np.where(al, d, 1)), 0); A = sp.diags(s)@A@sp.diags(s); B = B@sp.diags(s); nr = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); k = nr > 1e-9*nr.max(); r = np.where(k, 1/np.where(k, nr, 1), 0); B = (sp.diags(r)@B).tocsr()
    n = A.shape[0]; S = sp.bmat([[A, B.T], [B, None]], format='csr'); S.eliminate_zeros(); return dict(S=S, s=s, r=r, al=al, k=k, n=n, N=N, B=B)


def patches(L):
    N, n = L['N'], L['n']; ks = np.flatnonzero(L['k']); c = np.stack(np.unravel_index(ks, (N+1,)*3), 1); col = ((c % 4)@np.array([16, 4, 1])); out = []; big = 0; B = L['B']; S = L['S']; tot = 0; seen = np.zeros(n, bool)
    for q in range(64):
        idx, inv = [], []
        for j in ks[col == q]: ix = B.indices[B.indptr[j]:B.indptr[j+1]]; ix = ix[L['al'][ix]]; seen[ix] = True; idx.append(np.r_[ix, n+j])
        if not idx: continue
        m = max(map(len, idx)); big = max(big, m); I = np.full((len(idx), m), S.shape[0]); Z = np.zeros((len(idx), m, m), np.float32)
        for a, ii in enumerate(idx): w, V = np.linalg.eigh(S[ii][:, ii].toarray()); g = abs(w) > 1e-7; Z[a, :len(ii), :len(ii)] = (V[:, g]/w[g])@V[:, g].T; I[a, :len(ii)] = ii; tot += len(ii)**2
        out.append((I, Z))
    L['pt'] = out; L['big'] = big; L['stored'] = tot; L['lost'] = int((L['al'] & ~seen).sum())


def sweep(L, x, b, rev=False):
    S = L['S']
    for I, Z in (L['pt'][::-1] if rev else L['pt']): r = np.append(b-S@x, 0.); dx = np.einsum('pij,pj->pi', Z, r[I].astype(np.float32)); y = np.append(x, 0.); y[I] += dx; x = y[:-1]
    return x


def cycle(L, T, l, b):
    if l == len(L)-1: return L[l]['inv']@b
    x = sweep(L[l], np.zeros_like(b), b)
    if T: x = x+T[l]@cycle(L, T, l+1, T[l].T@(b-L[l]['S']@x))
    return sweep(L[l], x, b, True)


def gm(S, M, b, kmax, tol):
    be = np.linalg.norm(b); V = [b/be]; Z = []; H = np.zeros((kmax+1, kmax)); xs = []
    for k in range(kmax):
        z = M(V[-1]); Z.append(z); w = S@z
        for _ in range(2):
            for i, v in enumerate(V): h = v@w; H[i, k] += h; w = w-h*v
        H[k+1, k] = np.linalg.norm(w); V.append(w/H[k+1, k]); y, *_ = np.linalg.lstsq(H[:k+2, :k+1], np.r_[be, np.zeros(k+1)], rcond=None); xs.append(np.array(Z).T@y); re = np.linalg.norm(H[:k+2, :k+1]@y-np.r_[be, np.zeros(k+1)])/be
        if re < tol: break
    return xs, re


if __name__ == '__main__':
    out, h, law = sys.argv[1], float(sys.argv[2]), sys.argv[3]; one = len(sys.argv) > 4; t0 = time.time(); N, A, B, F, G = assemble(h, law, 8 if h == 1 else 4); L = [level(A, B, N)]; T = []; M = N; print('assembled', N, A.nnz, round(time.time()-t0), flush=True)
    while M % 2 == 0 and M > 3:
        P = sp.kron(sp.kron(sp.kron(interp(M//2, 2), interp(M//2, 2)), interp(M//2, 2)), sp.eye(3)).tocsr(); Q = sp.kron(sp.kron(interp(M//2, 1), interp(M//2, 1)), interp(M//2, 1)).tocsr(); A = (P.T@A@P).tocsr(); B = (Q.T@B@P).tocsr(); M //= 2; a = L[-1]; b = level(A, B, M); L.append(b); iv = lambda s: np.where(s > 0, 1/np.where(s > 0, s, 1), 0); T.append(sp.block_diag([sp.diags(iv(a['s']))@P@sp.diags(b['s']), sp.diags(iv(a['r']))@Q@sp.diags(b['r'])]).tocsr())
    for a in L[:-1]: patches(a)
    w, V = np.linalg.eigh(L[-1]['S'].toarray()); g = abs(w) > 1e-10; L[-1]['inv'] = (V[:, g]/w[g])@V[:, g].T; print('ready', [a['N'] for a in L], 'patch', L[0]['big'], 'left out', [a.get('lost') for a in L[:-1]], round(time.time()-t0), flush=True)
    a = L[0]; S = a['S']; n = a['n']; act = np.r_[a['al'], a['k']]; R = -np.r_[a['s'][:, None]*F, a['r'][:, None]*G]; R[~act] = 0; As = S[:n][:, :n]; res = dict(h=h, law=law, one=one, N=N, unknowns=int(a['al'].sum()), rows=int(a['k'].sum()), patch=a['big'], stored_per_room_cell=a['stored']/(SIDE/h)**3, stored_total=a['stored'], steps=[], first=[]); cy = lambda r: cycle(L, T, 0, r)
    for c in range(4):
        xs, re = gm(S, cy, R[:, c], 40, 1e-9); xt = xs[-1]; b = S@xt; xs, re2 = gm(S, cy, b, 60, 1e-9); xt = xt[:n]; e0 = xt@(As@xt); er = [float(np.sqrt(abs((x[:n]-xt)@(As@(x[:n]-xt)))/e0)) for x in xs]; k = next((i+1 for i, e in enumerate(er) if e < 1e-4), None); res['steps'].append(k); res['first'].append([float(re), float(re2)])
        if one: o2 = lambda r: sweep(a, sweep(a, 0*r, r), r, True); xs, _ = gm(S, o2, b, 120, 1e-9); er = [float(np.sqrt(abs((x[:n]-xt)@(As@(x[:n]-xt)))/e0)) for x in xs]; res.setdefault('one_level', []).append(next((i+1 for i, e in enumerate(er) if e < 1e-4), None))
        print(res, round(time.time()-t0), flush=True); json.dump(res, open(out, 'w'))
