"""consistency, conditioning and solver steps. python solve.py cons | cond PART"""
import sys, json
from core import *
from statics import smooth, want2, NEST
import scipy.linalg as la

def nodepos(T):
    P = np.array(sorted(T.nid, key=T.nid.get), float); return P*T.h/2**T.K/2+T.o
def pinv(A):
    d = 1/np.sqrt(np.maximum(np.diag(A), 1e-300)); v, V = la.eigh(d[:, None]*A*d); k = v > 1e-11*v[-1]
    V = d[:, None]*V[:, k]; return (V/v[k])@V.T
def trunc(T, k):
    L = set()
    for c in T.L:
        while c[0] > k: c = (c[0]-1, c[1] >> 1, c[2] >> 1)
        L.add(c)
    S = set()
    for c in L:
        while c[0]:
            c = (c[0]-1, c[1] >> 1, c[2] >> 1)
            if c in S: break
            S.add(c)
    f = lambda X, H: np.array([(int(round(np.log2(T.h/h))), int(round(x/h)), int(round(y/h))) in S for h, (x, y) in zip(H, X-T.o)], bool)
    return Tree(T.o, T.n, T.h, f)
def pcg_steps(S, gam=100., tol=1e-8):
    """additive multilevel solver, blocks around every corner; one copy a node (no split pieces)"""
    n = S.unk; T = S.tree; K = (S.A[:n, :n]+gam*S.B[:, :n].T@S.B[:, :n]).tocsr(); b = -(S.A[:n, n:]+gam*S.B[:, :n].T@S.B[:, n:]).toarray()[:, 0]
    node2dof = {}; C = S.P1.tocsr(); pos = nodepos(T)
    dofpos = np.zeros((S.nd, 2)); lev = []
    for i in range(len(T.L)):
        for q in range(9):
            p = T.ln[i, q]
            if p in T.hang or not S.has[S.off[i]]: continue
            r = C[9*S.off[i]+q]; dofpos[r.indices[0]] = pos[p]
    def blocks(Tk, P1, off, has, Kk):
        nd = P1.shape[1]; own = {}
        for i in range(len(Tk.L)):
            if not has[off[i]]: continue
            ds = np.unique(P1[9*off[i]:9*off[i]+9].indices)
            for c in Tk.corn[i]: own.setdefault(c, set()).update(ds)
        out = []
        for c, ds in own.items():
            if c in Tk.chang: continue
            ds = np.array(sorted(ds)); I = np.concatenate([ds, ds+nd]); out.append((I, pinv(Kk[I][:, I].toarray())))
        return out
    for k in range(T.K, -1, -1):
        Tk = T if k == T.K else trunc(T, k)
        if k == T.K: P = sp.eye(n).tocsr(); Pk, off, has = S.P1, S.off, S.has
        else:
            a = Tk.find(S.X); has = np.bincount(a, S.W, len(Tk.L)) > 0; off = np.arange(len(Tk.L)+1); Pk = build_dofs(Tk, off, has, {})
            e = 1e-9*T.H.min(); X = dofpos; best = None
            i = Tk.find(X); 
            for dx in ((e, e), (-e, e), (e, -e), (-e, -e)):              # a leaf that touches the node and meets fluid
                j = Tk.find(X+np.array(dx)); bad = ~has[i]; i[bad] = j[bad]
            t = (X-Tk.X[i])/Tk.H[i][:, None]; fx, fy = q2(t[:, 0])[0], q2(t[:, 1])[0]; N = (fy[:, :, None]*fx[:, None, :]).reshape(-1, 9)
            Q = sp.csr_matrix((N.ravel(), (9*i[:, None]+np.arange(9)).ravel(), np.arange(len(X)+1)*9), (len(X), 9*len(Tk.L)))@Pk
            P = sp.block_diag([Q, Q]).tocsr()
        Kk = (P.T@K@P).tocsr()
        lev.append((P, pinv(Kk.toarray()) if k == 0 else blocks(Tk, Pk, off, has, Kk), k))
    def prec(r):
        z = np.zeros(n)
        for P, B, k in lev:
            q = P.T@r
            if k == 0: y = B@q
            else:
                y = np.zeros(len(q))
                for I, c in B: y[I] += c@q[I]
            z += P@y
        return z
    x = np.zeros(n); r = b.copy(); z = prec(r); p = z; rz = r@z; r0 = rz; al = []; be = []
    for it in range(1, 400):
        q = K@p; a = rz/(p@q); x += a*p; r -= a*q; z = prec(r); rn = r@z; al.append(a); be.append(rn/rz)
        if rn < tol**2*r0: break
        p = z+rn/rz*p; rz = rn
    m = len(al); Tm = np.diag([1/al[i]+(be[i-1]/al[i-1] if i else 0) for i in range(m)])
    for i in range(m-1): Tm[i, i+1] = Tm[i+1, i] = np.sqrt(be[i])/al[i]
    ev = np.linalg.eigvalsh(Tm); return it, float(ev[-1]/ev[0])

if __name__ == '__main__':
    rng = np.random.default_rng(7)
    if sys.argv[1] == 'cons':
        for a, c in ((1., (.4, .2)), (.1, (2., .5)), (.01, (.3, -1.))):
            o = -4.5-rng.random(2)*.9; bs = [Disc((0, 0), 4, True), Disc(c, a)]; ce = Disc((0, 0), 1)
            for mk in ('xyrsB',):
                # the container and the body carry the SAME field (about the container's centre)
                m = modes(ce, mk); M = [m, m]; T = Tree(o, 10, 1., want2(bs, [None, a], 1.6, 1.)); pts = points(T, bs)
                for k in 'WNH':
                    S = Sys(T, bs, M, 'S' if k == 'H' else k, S=smooth(bs, 1., 1.6, 1., [None, a]), pts=pts); R, F = S.resist(); n = len(mk)
                    J = np.vstack([np.eye(n), np.eye(n)]); E = J.T@R@J; ex = [0, 0, 0, 4*(16-a*a)*np.pi]
                    y = S.B@(F@J); print(a, k, 'energy of common x y r: %.1e; strain err %.1e' % (np.abs(E[:3, :3]).max()/R[n, n], E[3, 3]/ex[3]-1),
                        'force sum on body and wall %.1e of the force' % (np.abs(R[:n, n:]+R[n:, n:])[:2, :2].max()/R[n, n]), 'rows %.0e' % np.abs(y).max(),
                        'quadratic energy against exact %.1e' % (E[4, 4]/(4*np.sum(pts[1]*S.X[:, 1]**2))-1), flush=True)
    if sys.argv[1] == 'cond':
        part = int(sys.argv[2]); OUT = open(f'out_cond_{part}.jsonl', 'w'); rng = np.random.default_rng(700+part)
        for q in range(2):
            o = -4.5-rng.random(2)*.9
            sc = [(f'disc {a}', [Disc((.3, .1), a)], [a], []) for a in (1., .1, .01, .003)]
            for g in (.1, .01): sc.append((f'film {g}', [Disc((4-.5-g, 0), .5)], [.5], [((4-g/2, 0), np.sqrt(2*.57*g)/1.6)]))
            sc.append(('two .01 gap .003', [Disc((0, 0), .01), Disc((.023, 0), .01)], [.01, .01], [((.0115, 0), .002)]))
            sc.append(('wall nest', [Disc((.3, .1), 1.)], [1.], [((-4., 0.), 1/64)])); sc.append(('big and small', [Disc((0, 0), 1.), Disc((1.02, 0), .01)], [1., .01], []))
            for nm, B, z, tg in sc:
                bs = [Disc((0, 0), 4, True)]+B; M = [[]]+[modes(b, 'xyr') for b in B]; T = Tree(o, 10, 1., want2(bs, [None]+z, 1.6, 1., [(np.array(p), s) for p, s in tg])); pts = points(T, bs); r = {}
                for k in 'WNH':
                    S = Sys(T, bs, M, 'S' if k == 'H' else k, S=smooth(bs, 1., 1.6, 1., [None]+z), pts=pts); st, cn = pcg_steps(S); n = S.unk
                    A = S.A[:n, :n].toarray(); d = 1/np.sqrt(np.diag(A)); A = d[:, None]*A*d; ev = la.eigvalsh(A); Bm = S.B[:, :n].toarray()*d; Sc = Bm@la.solve(A, Bm.T, assume_a='pos'); es = la.eigvalsh(Sc)
                    r[k] = [st, cn, float(ev[-1]/max(ev[0], 1e-300)), float(es[1]), float(es[-1])]
                OUT.write(json.dumps(dict(scene=nm, q=q, n=len(T.L), **r))+'\n'); OUT.flush()
