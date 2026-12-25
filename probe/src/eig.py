"""R = S x (assumed diagonal give)^-1 for the detail rows of a block of split cells; hard rows held everywhere; inertia only.
Also D = Schur complement of the detail functions' mass over their own diagonal. eig.py dim N pad : N^dim fading cells, pad coarse cells round."""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from lev2 import hier1, G4x, G4w
dim, N, pad = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); n = N+2*pad; g = np.r_[(G4x+1)/4, (G4x+1)/4+.5]; w = np.r_[G4w/4]*1.
w = np.r_[w, w]; v, d = hier1(g); m1 = v@(w[:, None]*v.T)
# 1-D child moments of value and slope: rows (child, moment)
q = np.array([[2**.5*(g//.5 == c), 2**.5*12**.5*2*(g-.25-.5*c)*(g//.5 == c)] for c in (0, 1)]).reshape(4, -1)
V, D = (q*w)@v.T, (q*w)@d.T
from itertools import product
ch = list(product(*[(0, 1)]*dim)); rows = []
for c in ch:
    for k in range(dim+1):
        s = [2*c[a]+(1 if k == a+1 else 0) for a in range(dim)]
        r = []
        for comp in range(dim):
            t = np.ones(1)
            for a in range(dim): t = np.kron(t, (D if a == comp else V)[s[a]])
            r.append(t)
        rows.append(np.concatenate(r))
rows = np.array(rows); par = np.zeros((dim+1, len(rows)))
for i, c in enumerate(ch):
    par[0, i*(dim+1)] = 1
    for a in range(dim): par[a+1, i*(dim+1)] = (2*c[a]-1)*3**.5; par[a+1, i*(dim+1)+a+1] = 1
par /= np.linalg.norm(par, axis=1)[:, None]; Q = np.vstack([par, np.linalg.svd(par)[2][dim+1:]]); Be = Q@rows
me = np.ones((1, 1))
for a in range(dim): me = np.kron(me, m1)
n1 = 4*n+1; st = [n1**(dim-1-a) for a in range(dim)]; loc = np.array(list(product(range(5), repeat=dim)))@st
cells = np.array(list(product(range(n), repeat=dim))); en = (4*cells@st)[:, None]+loc; nn = n1**dim; idx = np.array(np.unravel_index(np.arange(nn), (n1,)*dim)).T
infade = np.all((cells >= pad) & (cells < pad+N), axis=1); det = (idx % 2 == 1).any(1); keep = ~((idx == 0) | (idx == n1-1)).any(1)
own = np.ones(nn, bool); own[np.unique(en[~infade])] = False; keep &= ~det | own       # detail only inside the block
fm = np.full(nn, -1); fm[keep] = np.arange(keep.sum()); nf = keep.sum()
k = len(loc); r, c = np.repeat(en, k, 1).ravel(), np.tile(en, (1, k)).ravel(); M = sp.csr_matrix((np.tile(me.ravel(), len(en)), (r, c)), (nn, nn))[keep][:, keep]
M = sp.block_diag([M]*dim).tocsr(); nr = Be.shape[0]; ed = np.hstack([en+a*nn for a in range(dim)]); rr = np.repeat(np.arange(len(en)*nr).reshape(-1, nr), ed.shape[1], 1).ravel()
B = sp.csr_matrix((np.tile(Be.ravel(), len(en)), (rr, np.repeat(ed, nr, 0).ravel())), (len(en)*nr, dim*nn)); kk = np.tile(keep, dim); B = B[:, kk]
hard = np.zeros((len(en), nr), bool); hard[:, :dim+1] = True; hard[0, 0] = False; soft = np.zeros_like(hard); soft[infade, dim+1:] = True
H, Sf = B[hard.ravel()], B[soft.ravel()]; ns = Sf.shape[0]
KK = sp.bmat([[M, H.T], [H, None]]).tocsc()
from pypardiso import PyPardisoSolver
ps = PyPardisoSolver(mtype=11); KK = KK.tocsr(); ps.factorize(KK); F = np.zeros((KK.shape[0], ns)); F[:M.shape[0]] = Sf.T.toarray()
S = np.empty((ns, ns))
for a in range(0, ns, 64): S[:, a:a+64] = Sf@ps.solve(KK, np.asfortranarray(F[:, a:a+64]))[:M.shape[0]].reshape(M.shape[0], -1)
psM = PyPardisoSolver(mtype=11); M = M.tocsr(); psM.factorize(M); nr0 = nr-dim-1; mid = (ns//nr0//2)*nr0
sd = np.array([Sf[mid+j].toarray().ravel()@psM.solve(M, Sf[mid+j].toarray().ravel()) for j in range(nr0)]); sd = np.tile(sd, ns//nr0)
e = np.linalg.eigvalsh((S+S.T)/2/np.sqrt(sd)[:, None]/np.sqrt(sd))
o = dict(dim=dim, N=N, pad=pad, unknowns=int(nf*dim), rows=int(ns), rmin=float(e[0]), r5=float(np.quantile(e, .05)), med=float(np.median(e)), rmax=float(e[-1]), under1=float((e < 1).mean()), asym=float(abs(S-S.T).max()/abs(S).max()))
print(json.dumps(o)); open(f'eig_{dim}_{N}_{pad}.jsonl', 'w').write(json.dumps(o)+'\n')
