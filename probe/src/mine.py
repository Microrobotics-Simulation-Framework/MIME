"""Own reference: exactly volume-keeping triangles (degree k speeds, broken degree k-1 pressures, every triangle cut in three at its centre).
Every value (speed-power under a load) is a LOWER bound for the given outlines, whatever the mesh: finer meshes can only raise it.
Meshes: thin films are strips of quads whose cross lines join given pairs of facing points; the rest is triangles graded to a size function."""
import numpy as np, scipy.sparse as sp, math
import triangle as tr
from scipy.spatial import cKDTree
def grade(s0, s1, cs, hm, a=.35):
    """places from s0 to s1; spacing min(hm, h_c + a |s - c|) over centres (c, h_c)"""
    h = lambda s: min([hm]+[z+a*abs(s-c) for c, z in cs]); o = [s0]; br = sorted({s0, s1, *[c for c, _ in cs if s0 < c < s1]}); 
    for u, v in zip(br[:-1], br[1:]):
        t = [u]
        while t[-1] < v:
            d = h(t[-1]); d = min(d, h(min(v, t[-1]+d))); t.append(t[-1]+d)
        t = np.array(t); t = u+(t-u)*(v-u)/(t[-1]-u); t[-1] = v; o += list(t[1:])
    return np.array(o)
def inpt(P):                                       # a point inside a polygon (from its own triangulation)
    n = len(P); t = tr.triangulate(dict(vertices=P, segments=np.c_[np.arange(n), (np.arange(n)+1) % n]), 'p'); z = t['vertices'][t['triangles']]; a = abs(np.cross(z[:, 1]-z[:, 0], z[:, 2]-z[:, 0])) if False else abs((z[:, 1, 0]-z[:, 0, 0])*(z[:, 2, 1]-z[:, 0, 1])-(z[:, 1, 1]-z[:, 0, 1])*(z[:, 2, 0]-z[:, 0, 0])); return z[a.argmax()].mean(0)
def mesh(polys, films, crit, room, q=1., nl=2, hi=.45, lo=.12, a=.4):
    """films: list of (A, B) matched points; crit: (x, y, size). q scales every size"""
    cr = np.array(crit, float).reshape(-1, 3); K = cKDTree(np.concatenate([_cap(P, .02) for P in polys]))
    def size(x):
        x = np.atleast_2d(x); s = np.minimum(hi, lo+a*K.query(x)[0])*q
        return np.minimum(s, (q*cr[None, :, 2]+a*np.hypot(x[:, None, 0]-cr[None, :, 0], x[:, None, 1]-cr[None, :, 1])).min(1)) if len(cr) else s
    V = []; tab = {}
    def add(p):
        k = tuple(int(v) for v in np.floor(np.array(p)*2e10))
        for i in (0, -1, 1):
            for j in (0, -1, 1):
                z = tab.get((k[0]+i, k[1]+j))
                if z is not None: return z
        tab[k] = len(V); V.append((float(p[0]), float(p[1]))); return len(V)-1
    Fi = [([add(p) for p in A], [add(p) for p in B]) for A, B in films]; cov = {tuple(sorted(e)) for f in Fi for c in f for e in zip(c[:-1], c[1:])}; allf = np.array(sorted({i for f in Fi for c in f for i in c}), int); S = set(cov)
    for P in [np.array([[0, 0], [room[0], 0], room, [0, room[1]]], float)]+list(polys):
        for u, v in zip(P, np.roll(P, -1, 0)):
            L = np.hypot(*(v-u)); e = (v-u)/L; iu, iv = add(u), add(v); mid = []
            if len(allf): X = np.array(V)[allf]-u; t = X@e; d = abs(X[:, 0]*e[1]-X[:, 1]*e[0]); mid = [(t[k], allf[k]) for k in np.flatnonzero((d < 2e-10) & (t > 1e-10) & (t < L-1e-10))]
            r = [(0., iu)]+sorted(mid)+[(L, iv)]; ex = []
            for x, y, h in cr:                     # a node where a sharp point faces the side, outside films
                t = np.dot((x-u[0], y-u[1]), e); d = abs((x-u[0])*e[1]-(y-u[1])*e[0])
                if d < 30*h and 1e-10 < t < L-1e-10 and all(abs(t-m[0]) > .05*h for m in r+ex):
                    k = [m[0] > t for m in r].index(True)
                    if tuple(sorted((r[k-1][1], r[k][1]))) not in cov: ex.append((t, add(u+e*t)))
            r = sorted(r+ex)
            for (s, i), (t, j) in zip(r[:-1], r[1:]):
                if i == j: continue
                if tuple(sorted((i, j))) in cov: continue
                o = [s]
                while o[-1] < t: h = float(size(u+e*o[-1])[0]); h = min(h, float(size(u+e*min(t, o[-1]+h))[0])); o.append(o[-1]+h)
                o = np.array(o); o = s+(o-s)*(t-s)/(o[-1]-s); z = [i]+[add(u+e*w) for w in o[1:-1]]+[j]; S |= {tuple(sorted(w)) for w in zip(z[:-1], z[1:])}
    H = []; Cs = []
    for (A, B), (ia, ib) in zip(films, Fi):
        n = len(A); C = -np.ones((n, nl+1), int); C[:, 0] = ia; C[:, -1] = ib
        for k in (0, n-1):
            if ia[k] != ib[k]:
                for l in range(1, nl): C[k, l] = add(A[k]+(B[k]-A[k])*l/nl)
                S |= {tuple(sorted((C[k, l], C[k, l+1]))) for l in range(nl)}
        k = n//2; H.append((A[k-1]+A[k]+B[k-1]+B[k])/4); Cs.append(C)
    R = [[1e-3, 1e-3, 1, 0]]+[[*inpt(P), i+2, 0] for i, P in enumerate(polys)]
    d = dict(vertices=np.array(V), segments=np.array(sorted(S)), regions=np.array(R, float))
    if H: d['holes'] = np.array(H)
    nv = len(V); t = tr.triangulate(d, 'pq25AYYa%g' % (hi*q)**2)
    for _ in range(60):
        p, e = t['vertices'], t['triangles']; z = p[e]; ar = _ar(z)/2; w = .5*size(z.mean(1))**2; bad = ar > 1.1*w
        if not bad.any(): break
        n0 = len(e); u = dict(vertices=p, triangles=e, segments=t['segments'], triangle_attributes=t['triangle_attributes'], triangle_max_area=np.where(bad, np.maximum(w, ar/6), -1.)[:, None]); u |= {'holes': d['holes']} if H else {}; t = tr.triangulate(u, 'rpq25AYYa')
        if len(t['triangles']) == n0: break
    p, e = t['vertices'], t['triangles']; lab = np.round(t['triangle_attributes'][:, 0]).astype(int)-1; lab[lab < 0] = 0; assert abs(p[:nv]-np.array(V)).max() < 1e-13; X = [p]; E = [e]; Lb = [lab]; n = len(p)
    for (A, B), C in zip(films, Cs):
        for l in range(1, nl): m = np.flatnonzero(C[:, l] < 0); C[m, l] = n+np.arange(len(m)); n += len(m); X.append((A+(B-A)*l/nl)[m])
        q_ = [C[:-1, :-1], C[1:, :-1], C[:-1, 1:], C[1:, 1:]]; a_, b_, c_, d_ = [z.ravel() for z in q_]; T = np.r_[np.c_[a_, b_, d_], np.c_[a_, d_, c_]]; E.append(T); Lb.append(np.zeros(len(T), int))
    p, e, lab = np.concatenate(X), np.concatenate(E), np.concatenate(Lb); z = p[e]; s = _ar(z, 1); k = s != 0; e, lab, s = e[k], lab[k], s[k]; e[s < 0] = e[s < 0][:, [0, 2, 1]]; assert abs(abs(s).sum()/2/(room[0]*room[1])-1) < 1e-9, abs(s).sum()/2; return p, e, lab
def _ar(z, sg=0): v = (z[:, 1, 0]-z[:, 0, 0])*(z[:, 2, 1]-z[:, 0, 1])-(z[:, 1, 1]-z[:, 0, 1])*(z[:, 2, 0]-z[:, 0, 0]); return v if sg else abs(v)
def _cap(P, m):
    o = []
    for a, b in zip(P, np.roll(P, -1, 0)): n = max(1, int(np.ceil(np.hypot(*(b-a))/m))); o.append(a+(b-a)*np.arange(n)[:, None]/n)
    return np.concatenate(o)
# ---------------------------------------------------------------- elements
DEL = 1e-7; SOL = 'lu'
def lat(k): return np.array([(i, j) for i in range(k+1) for j in range(k+1-i)], float)/max(k, 1)
def mono(k, x): P = [(i, j) for i in range(k+1) for j in range(k+1-i)]; X, Y = x[:, 0], x[:, 1]; pw = lambda z, n: z**n if n > 0 else np.ones_like(z); return np.stack([pw(X, i)*pw(Y, j) for i, j in P], 1), np.stack([i*pw(X, i-1)*pw(Y, j) if i else 0*X for i, j in P], 1), np.stack([j*pw(X, i)*pw(Y, j-1) if j else 0*X for i, j in P], 1)
def rule(n): a, u = np.polynomial.legendre.leggauss(n); a, u = (a+1)/2, u/2; X, Y = np.meshgrid(a, a, indexing='ij'); return np.c_[X.ravel(), (Y*(1-X)).ravel()], (np.outer(u*(1-a), u)).ravel()
class Ref:
    def __init__(s, M, mus, loads, k=3, mu=1., add=None, go=True):
        p, e, lab = M; c = p[e].mean(1); n = len(p); ic = n+np.arange(len(e)); s.V = V = np.r_[p, c]; T = np.concatenate([np.c_[e[:, i], e[:, (i+1) % 3], ic] for i in range(3)]); lab = np.tile(lab, 3); s.T, s.lab, s.k = T, lab, k
        N = lat(k); Lm = np.round(np.c_[1-N.sum(1), N]*k).astype(int); G = np.zeros((len(T), len(N)), int); nn = len(V); Ed = np.sort(np.concatenate([T[:, [i, (i+1) % 3]] for i in range(3)]), 1); U, inv = np.unique(Ed, axis=0, return_inverse=True); inv = inv.reshape(3, -1); ni = 0; fl = lambda i: T[:, i] > T[:, (i+1) % 3]
        for a, l in enumerate(Lm):
            z = np.flatnonzero(l)
            if len(z) == 1: G[:, a] = T[:, z[0]]
            elif len(z) == 2: i = 0 if set(z) == {0, 1} else 1 if set(z) == {1, 2} else 2; w = l[(i+1) % 3]; G[:, a] = nn+inv[i]*(k-1)+np.where(fl(i), k-w, w)-1
            else: G[:, a] = nn+len(U)*(k-1)+np.arange(len(T))+ni*len(T); ni += 1
        s.G, s.N = G, G.max()+1; s.C = np.linalg.inv(mono(k, N)[0]); a = V[T[:, 0]]; J = np.stack([V[T[:, 1]]-a, V[T[:, 2]]-a], 2); dt = J[:, 0, 0]*J[:, 1, 1]-J[:, 0, 1]*J[:, 1, 0]; Ji = np.stack([np.stack([J[:, 1, 1], -J[:, 0, 1]], 1), np.stack([-J[:, 1, 0], J[:, 0, 0]], 1)], 1)/dt[:, None, None]; s.a, s.J, s.Ji, s.dt = a, J, Ji, dt
        x, w = rule(k+1); f, fx, fy = [z@s.C for z in mono(k, x)]; g = np.stack([fx, fy], 1); Q = np.linalg.qr(mono(k-1, x)[0]*np.sqrt(w)[:, None])[0]/np.sqrt(w)[:, None]; m = np.full(len(T), mu)
        for i, z in enumerate(mus): m[lab == i+1] = z
        Dg = np.einsum('qrn,erd->eqdn', g, Ji); W = w[None]*dt[:, None]*m[:, None]; a_ = np.einsum('eq,eqdn,eqfm->edfnm', W, Dg, Dg, optimize=True); lap = a_[:, 0, 0]+a_[:, 1, 1]; b = len(N); np_ = Q.shape[1]; Ke = np.zeros((len(T), 2*b, 2*b))
        for i in range(2):
            for j in range(2): Ke[:, i*b:(i+1)*b, j*b:(j+1)*b] = a_[:, j, i]+(lap if i == j else 0)
        B = np.einsum('q,e,qr,eqdn->erdn', w, dt, Q, Dg, optimize=True).reshape(len(T), np_, 2*b); gd = np.concatenate([G, G+s.N], 1); gp = 2*s.N+np.arange(len(T)*np_).reshape(len(T), np_); I = lambda r, c: (np.repeat(r, c.shape[1], 1).ravel(), np.tile(c, (1, r.shape[1])).ravel()); n2 = 2*s.N; K = sp.csr_matrix((Ke.ravel(), I(gd, gd)), (n2, n2)); B = sp.csr_matrix((B.ravel(), I(gp-n2, gd)), (len(T)*np_, n2)); s.nl_ = 0; K = K+add(s) if add else K; s.K, s.B = K, B
        xr = np.array([V.max(0)]); X = np.zeros((s.N, 2)); X[G] = a[:, None]+np.einsum('nr,edr->end', N, J); s.X = X; bd = (X[:, 0] < 1e-12) | (X[:, 1] < 1e-12) | (X[:, 0] > xr[0, 0]-1e-12) | (X[:, 1] > xr[0, 1]-1e-12); fr = np.flatnonzero(~np.r_[bd, bd]); F = np.zeros((n2, len(loads))); xq, wq = rule(k+3); fq = mono(k, xq)[0]@s.C
        for j, (i, fn) in enumerate(loads):
            t = np.flatnonzero(lab == i+1); y = a[t][:, None]+np.einsum('qr,edr->eqd', xq, J[t]); v = fn(y.reshape(-1, 2)).reshape(len(t), len(xq), 2); r = np.einsum('q,e,eqd,qn->edn', wq, dt[t], v, fq)
            for d in range(2): np.add.at(F[:, j], G[t]+d*s.N, r[:, d])
        s.F = F; s.fr = fr
        if go: s.go(K, F)
    def go(s, K, F):
        fr, B, n2 = s.fr, s.B, 2*s.N; s.F = F; Kf, Bf = K[fr][:, fr], B[1:][:, fr]; d1 = 1/np.sqrt(Kf.diagonal()); d2 = 1/np.sqrt(np.asarray(Bf.power(2)@(d1**2)).ravel()); A = sp.bmat([[sp.diags(d1)@Kf@sp.diags(d1), sp.diags(d1)@Bf.T@sp.diags(d2)], [sp.diags(d2)@Bf@sp.diags(d1), None]]).tocsr(); n_ = A.shape[0]; A0 = A; A = A.tocoo(); A = sp.csr_matrix((np.r_[A.data, np.where(np.arange(n_) < len(fr), 0., -DEL)], (np.r_[A.row, np.arange(n_)], np.r_[A.col, np.arange(n_)])), (n_, n_)); A.sort_indices(); b_ = np.r_[d1[:, None]*F[fr], np.zeros((Bf.shape[0], F.shape[1]))]
        if SOL == 'lu':                            # factors with row exchange: needed where a film is a hundred thousand times longer than thick
            import scipy.sparse.linalg as sl; lu = sl.splu(A0.tocsc(), permc_spec='COLAMD', diag_pivot_thresh=.1); fs = lu.solve; z = fs(b_); A = None
        else:
            import pypardiso; ps = pypardiso.PyPardisoSolver(mtype=11); A.sort_indices(); fs = lambda y: ps.solve(A, y); z = fs(b_)
        for s.it in range(1, 40):
            dz = fs(b_-A0@z); z = z+dz; s.last = float((abs(dz[:len(fr)]).max(0)/abs(z[:len(fr)]).max(0)).max())
            if s.last < 1e-10 or (s.it > 5 and s.last > .5*old): break
            old = s.last
        SOL == 'lu' or ps.free_memory(everything=True); s.u = np.zeros_like(F); s.u[fr] = d1[:, None]*z[:len(fr)]; s.P = F.T@s.u; s.E = s.u.T@(K@s.u); s.dv = np.linalg.norm(B@s.u, axis=0)/np.sqrt(np.diag(s.E)); s.nt = len(s.T)
        s.bad = float(abs(np.diag(s.E)/np.diag(s.P)-1).max())       # work against loss: arithmetic check
    def phi(s, y, body):                           # speeds of one body's side at points y: matrix (points, N) for one component
        t = np.flatnonzero(s.lab == body+1); _, c = cKDTree(s.V[s.T[t]].mean(1)).query(y, min(3000, len(t))); R = np.einsum('eprd,epd->epr', s.Ji[t[c]], y[:, None]-s.a[t[c]]); q = np.minimum(R.min(2), 1-R.sum(2)); k = q.argmax(1); n = np.arange(len(y)); s.off = max(getattr(s, 'off', 0.), float(-q[n, k].min())); e = t[c[n, k]]; f = mono(s.k, R[n, k])[0]@s.C
        return sp.csr_matrix((f.ravel(), (np.repeat(n, f.shape[1]), s.G[e].ravel())), (len(y), s.N))
    def grad(s, y, e):                             # speeds and slopes at points y lying in the uncut triangles e: matrices for one component (value, d/dx, d/dy)
        ne = len(s.T)//3; c = np.stack([e, e+ne, e+2*ne], 1); R = np.einsum('eprd,epd->epr', s.Ji[c], y[:, None]-s.a[c]); q = np.minimum(R.min(2), 1-R.sum(2)); k = q.argmax(1); n = np.arange(len(y)); s.off = max(getattr(s, 'off', 0.), float(-q[n, k].min())); t = c[n, k]; f, fx, fy = [z@s.C for z in mono(s.k, R[n, k])]; J = s.Ji[t]; r = np.repeat(n, f.shape[1]); g = s.G[t].ravel()
        return [sp.csr_matrix((v.ravel(), (r, g)), (len(y), s.N)) for v in (f, fx*J[:, 0, 0, None]+fy*J[:, 1, 0, None], fx*J[:, 0, 1, None]+fy*J[:, 1, 1, None])]
    def at(s, x):                                  # speeds (points, 2, loads)
        V, T = s.V, s.T; _, c = cKDTree(V[T].mean(1)).query(x, 60); o = np.full((len(x), 2, s.u.shape[1]), np.nan)
        for i, y in enumerate(x):
            r = np.einsum('erd,ed->er', s.Ji[c[i]], y-s.a[c[i]]); k = np.argmax(np.minimum(r.min(1), 1-r.sum(1))); e = c[i][k]
            f = (mono(s.k, r[k:k+1])[0]@s.C)[0]; o[i] = [f@s.u[s.G[e]+d*s.N] for d in (0, 1)]
        return o
if __name__ == '__main__':                         # known answers: flat pad and disc held rigid over a floor
    import sys, time
    for g in [float(z) for z in sys.argv[1].split(',')]:
        for q, k in ((1.6, 2), (1., 3), (.7, 3)):
            t0 = time.time(); P = np.array([[3.4, g], [5., g], [5., 1.2+g], [3.4, 1.2+g]]); x = grade(3.4, 5., [(3.4, .3*g), (5., .3*g)], .15*q); F = [(np.c_[x, 0*x], np.c_[x, 0*x+g])]; M = mesh([P], F, [(a, b, .3*g) for a in (3.4, 5.) for b in (0, g)]+[(a, 1.2+g, .01) for a in (3.4, 5.)], (8., 6.), q); A = 1.92
            c = np.array([4.2, .6+g]); L = [(0, lambda x: np.c_[0*x[:, 0], 0*x[:, 0]+1/A]), (0, lambda x: np.c_[0*x[:, 0]+1/A, 0*x[:, 0]]+(.6+g)/(A*(1.6**2+1.2**2)/12)*np.c_[-(x[:, 1]-c[1]), x[:, 0]-c[0]]*(1))]; r = Ref(M, [1e9], L, k); print('pad g%g q%g k%d' % (g, q, k), 'tri', r.nt, 'press/formula %.5f slide/formula %.5f' % (r.P[0, 0]/(g/1.6)**3, r.P[1, 1]/(g/1.6)), 'check %.0e div %.0e' % (r.bad, r.dv.max()), '%.0fs' % (time.time()-t0), flush=True)
            R = .8; th = grade(-np.pi, np.pi, [(0., .3*q*np.sqrt(g/R))], .15*q, .2); P = np.c_[4.2+R*np.sin(th), R+g-R*np.cos(th)][:-1]; m = abs(th) < .45; B = np.c_[4.2+R*np.sin(th[m]), g+2*R*np.sin(th[m]/2)**2]; P[:, 1] = g+2*R*np.sin(th[:-1]/2)**2; Aa = np.c_[B[:, 0], 0*B[:, 0]]; M = mesh([P], [(Aa, B)], [(*z, .3*B[0, 1]) for z in (Aa[0], Aa[-1], B[0], B[-1])], (8., 6.), q); al = math.acosh(1+g/R); r = Ref(M, [1e9], [(0, lambda x: np.c_[0*x[:, 0], 0*x[:, 0]+1/(np.pi*R*R)])], k); print('disc g%g' % g, 'tri', r.nt, 'it', r.it, r.last, 'press/formula %.5f' % (r.P[0, 0]/((al-math.tanh(al))/4/math.pi)), 'check %.0e' % r.bad, flush=True)
