"""desk look: a plain number a point (heat) on the lean form's own parts (r6uni's kernels, unchanged). python scal.py CASE h [k,k] [a]"""
import sys, os, math, time, json, numpy as np, scipy.linalg as sl, scipy.sparse as sp, scipy.sparse.linalg as sla
import mform_r6uni as mf, unik as uk, leanb as lb, mscene as ms
class Heat(mf.Form):
    norm = False
    def columns(s, X, r, wall=False):
        """points, columns, jets (6, n, m); last item: jet of the told part (walls at 1)"""
        g = s.reg[r]; h = s.h; I = np.floor((X-s.off)/h).astype(int)
        for grp in lb.groups(I):
            ij = I[grp[0]]
            for u in range(0, len(grp), 3000):
                p = grp[u:u+3000]; x = np.ascontiguousarray(X[p]); H, S, B = uk.still(x, g.seg, g.cur, g.nc, mf.OPT['nk'], s.Ls[r], mf.OPT['reach']*h, mf.OPT['pair'], True, h); H = H.transpose(1, 2, 0); ix = []; J = []; T0 = np.zeros((6, len(x)))
                if s.norm: q = mf.geom.inv(H.sum(0)); H = np.stack([mf.mulj(a, q) for a in H])
                for c, o in enumerate(g.mono):
                    if o: T0 += H[c]                                           # a curve that is wall only: told value
                if len(g.tab[0]):
                    K, _ = uk.fill(x, g.nc, *g.tab[:9], *g.tab[9:], s.tz, s.tc, 0)
                    for (c, k), q in g.keys.items():
                        if k[0] in 'wr': T0 += mf.mulj(H[c], K[:, q].T); continue
                        b = s.col[k]; ix += range(b, b+s.npo); J.append(np.stack(list(mf.mulj(mf.mulj(H[c], K[:, q].T)[:, :, None], s.pol(x, s.at[k])))))
                for m in range(B.shape[1]): ix += [s.new(('t', r, m, int(ij[0]+a), int(ij[1]+b)), 1, ('t', r, m)) for a in range(3) for b in range(3)]
                J.append(uk.lattice(x, B, *(s.off+h*ij), h)); yield p, np.array(ix), np.concatenate(J, 2), T0
    def run(s, k, c, qs, told=0.):
        """k, c (a times heat capacity) for each stuff; qs: heating functions on body 1"""
        A = np.zeros((14000, 14000)); F = np.zeros((14000, len(qs)+1)); s.k = k; e0 = 0.; n = 0
        for r in range(s.nb+1):
            g = s.reg[r]; X, W, _ = mf.quad(g, s.off, s.h, min(s.Ls[r].min(), s.h/16) if len(s.Ls[r]) else s.h/16, mf.OPT['nq'], mf.OPT['small'], mf.OPT['fac']); n += len(W)
            for p, ix, J, T0 in s.columns(X, r):
                w = W[p]; G = np.concatenate([J[1], J[2]])*np.sqrt(np.tile(w, 2)*k[r])[:, None]; g0 = np.concatenate([T0[1], T0[2]])*np.sqrt(np.tile(w, 2)*k[r]); A[np.ix_(ix, ix)] += G.T@G; F[ix, -1] -= told*(G.T@g0); e0 += told**2*g0@g0
                if c[r]: G = J[0]*np.sqrt(w*c[r])[:, None]; A[np.ix_(ix, ix)] += G.T@G
                if r == 1:
                    for i, q in enumerate(qs): F[ix, i] += J[0].T@(w*q(X[p]))
        N = s.N; A = A[:N, :N]; F = F[:N]; d = np.diag(A).copy(); ok = d > 1e-22*d.max(); q = 1/np.sqrt(d[ok]); kf = A[np.ix_(ok, ok)]*q*q[:, None]; b = F[ok]*q[:, None]; f = sl.cho_factor(kf+1e-13*np.eye(len(q)), lower=True); z = sl.cho_solve(f, b)
        for _ in range(3): z += sl.cho_solve(f, b-kf@z)
        s.Z = np.zeros((N, F.shape[1])); s.Z[ok] = q[:, None]*z; s.told = told; s.P = np.einsum('ni,ni->i', F, s.Z); s.info = dict(unknowns=int(ok.sum()), points=n, energy0=e0); return s
    def val(s, Y):
        o = np.zeros((3, len(Y), s.Z.shape[1])); R = s.G.where(Y)
        for r in range(s.nb+1):
            j = np.flatnonzero(R == r)
            for p, ix, J, T0 in (s.columns(Y[j], r) if len(j) else ()):
                k = ix < len(s.Z)
                for d in range(3): o[d, j[p]] = J[d][:, k]@s.Z[ix[k]]; o[d, j[p], -1] += s.told*T0[d]
        return o
def box_truth(L, t, x0, gap, k, c, qs, m):
    """tensor mesh of quadratics on the plain room, box level; graded toward the faces of box and walls"""
    def lines(a, stops):
        o = [0.]
        for u, v in zip(stops[:-1], stops[1:]): g = .5*(1-np.cos(np.pi*np.arange(m+1)/m)); g = g+.0*g; g = .5*(1-np.cos(np.pi*g)); o += list(u+(v-u)*g[1:])
        return np.array(o)
    x = lines(0, [0, x0-L/2, x0+L/2, ms.W]); y = lines(0, [0, gap, gap+t, ms.H]); a, w = np.polynomial.legendre.leggauss(4)
    def oned(x):
        n = len(x)-1; X = np.sort(np.r_[x, .5*(x[1:]+x[:-1])]); t = (a+1)/2; N = np.stack([(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)], 1); D = np.stack([4*t-3, 4-8*t, 4*t-1], 1); h = np.diff(x); return X, h, N, D
    X, hx, N, D = oned(x); Y, hy, _, _ = oned(y); wq = w/2
    def mats(h, f=None):
        n = len(h); i = 2*np.arange(n)[:, None]+np.arange(3); r = np.repeat(i, 3, 1); cc = np.tile(i, (1, 3)); M = np.einsum('q,qa,qb->ab', wq, N, N); K = np.einsum('q,qa,qb->ab', wq, D, D); return r, cc, M, K
    xm = .5*(x[1:]+x[:-1]); ym = .5*(y[1:]+y[:-1]); inb = lambda i, j: (abs(xm[i]-x0) < L/2) & (ym[j] > gap) & (ym[j] < gap+t); rows, cols, val = [], [], []; I, Jj = np.meshgrid(np.arange(len(hx)), np.arange(len(hy)), indexing='ij'); I = I.ravel(); Jj = Jj.ravel(); B = inb(I, Jj); kk = np.where(B, k[1], k[0]); ca = np.where(B, c[1], c[0]); nY = len(Y)
    _, _, M, K = mats(hx); id_ = ((2*I[:, None]+np.repeat(np.arange(3), 3))*nY+2*Jj[:, None]+np.tile(np.arange(3), 3)); k0 = np.kron(K, M); k1 = np.kron(M, K); mm = np.kron(M, M); E = (kk*hy[Jj]/hx[I])[:, None, None]*k0+(kk*hx[I]/hy[Jj])[:, None, None]*k1+(ca*hx[I]*hy[Jj])[:, None, None]*mm
    A = sp.csr_matrix((E.ravel(), (np.repeat(id_, 9, 1).ravel(), np.tile(id_, (1, 9)).ravel())), (len(X)*nY,)*2); F = np.zeros((len(X)*nY, len(qs)))
    s, t_ = (a+1)/2, (a+1)/2; NN = np.einsum('pa,qb->pqab', N, N).reshape(16, 9); WW = np.outer(wq, wq).ravel(); b = np.flatnonzero(B); px = np.repeat(x[I[b]][:, None]+hx[I[b]][:, None]*s, 4, 1); py = np.tile(y[Jj[b]][:, None]+hy[Jj[b]][:, None]*t_, (1, 4))
    for i, q in enumerate(qs): np.add.at(F[:, i], id_[b], np.einsum('eq,qa->ea', q(np.stack([px, py], 2).reshape(-1, 2)).reshape(px.shape)*WW*(hx[I[b]]*hy[Jj[b]])[:, None], NN))
    g = np.arange(len(X)*nY).reshape(len(X), nY)[1:-1, 1:-1].ravel(); u = sla.spsolve(A[g][:, g].tocsc(), F[g]); u = u.reshape(len(g), -1); return np.einsum('ni,ni->i', F[g], u), len(g)
if __name__ == '__main__':
    case, h = sys.argv[1], float(sys.argv[2]); KS = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else (.01, 1., 100., 1e4); AS = [float(sys.argv[4])] if len(sys.argv) > 4 else (0., 1000.); off = np.array([.37, .21])*h; t0 = time.time(); out = lambda **d: print(json.dumps(dict(case=case, h=h, **d, sec=round(time.time()-t0, 1))), flush=True)
    if case == 'A':
        n = 240; f = math.sqrt(math.sin(2*math.pi/n)/(2*math.pi/n)); R1, R2 = .7*f, 2.2*f; c0 = np.array([.13, .4])
        for k1 in KS:
            sc = dict(room=(ms.disc(0, 0, 2.2, n)+c0).tolist(), open=[], fluid=ms.mat(), bodies=[dict(poly=(ms.disc(0, 0, .7, n)+c0).tolist(), mat=ms.mat())], loads=[], given=[None], drive=[], a=0.)
            s = Heat(sc, h, off).run([1., k1], [0, 0], [lambda X: np.ones(len(X)), lambda X: X[:, 0]-c0[0]]); D = np.linalg.solve([[R1, -(R2**2/R1-R1)], [k1, R2**2/R1**2+1]], [R1**3/8/k1, 3*R1**2/8]); w = [math.pi*R1**4/2*math.log(R2/R1)+math.pi*R1**4/8/k1, math.pi*(D[0]*R1**4/4-R1**6/48/k1)]
            r = np.array([.2, .5, .69, .71, .9, 1.5, 2.1]); th = np.arange(7)*.9; Y = c0+np.stack([r*np.cos(th), r*np.sin(th)], 1); T = np.where(r < R1, D[0]*r-r**3/8/k1, D[1]*(R2**2/r-r))*np.cos(th); To = np.where(r < R1, R1**2/2*math.log(R2/R1)+(R1**2-r*r)/4/k1, R1**2/2*np.log(R2/r)); Z = s.val(Y)
            out(k=k1, work_err_pct=[round(100*(p/q-1), 4) for p, q in zip(s.P, w)], T_err_pct=[round(100*abs(Z[0, :, i]-t).max()/abs(t).max(), 3) for i, t in ((0, To), (1, T))], **s.info)
    if case == 'B':
        for a in AS:
            for k1 in KS:
                L, t, g, x0 = 1.6, .8, .1, 3.; P = np.array(ms.bar(x0, g+t/2, L, t)); sc = ms.scene('B', ms.PLAIN, [(P, ms.mat())], a=a, noload=True); sc['bodies'][0]['mat'] = ms.mat(k1); rt = ms.rot([[1., 0.]], .3)[0]; cb = np.mean(sc['bodies'][0]['poly'], 0); qs = [lambda X: np.ones(len(X)), lambda X: (X-cb)@rt]; q0 = [lambda X: np.ones(len(X)), lambda X: X[:, 0]-x0]
                w1, n1 = box_truth(L, t, x0, g, [1., k1], [a, a], q0, 14); w2, n2 = box_truth(L, t, x0, g, [1., k1], [a, a], q0, 22); s = Heat(sc, h, off).run([1., k1], [a, a], qs); out(k=k1, a=a, work_err_pct=[round(100*(p/q-1), 3) for p, q in zip(s.P, w2)], truth_moves_pct=[round(100*(p/q-1), 4) for p, q in zip(w1, w2)], **s.info)
    if case == 'C':
        for nb in (1, 2):
            for nm in (False, True):
                b = [ms.bar(2., 1.6, 1.4, .5, .2), ms.bar(3.8, 1.75, 1.4, .5, .2)][:nb]; sc = ms.scene('C', ms.PLAIN, [(p, ms.mat()) for p in b], noload=True); s = Heat(sc, h, off); s.norm = nm; s.run([1.]*(nb+1), [0]*(nb+1), [], 1.); Y, _ = ms.points(sc, .2); Z = s.val(Y); out(bodies=nb, norm=nm, T_max_err=float(abs(Z[0, :, -1]-1).max()), T_rms_err=float(np.sqrt(((Z[0, :, -1]-1)**2).mean())), grad_rms=float(np.sqrt((Z[1:, :, -1]**2).sum(0).mean())), **s.info)
