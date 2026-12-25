"""reference: Taylor-Hood on a mesh fitted to every side, pressure broken across the elastic outline; exact sides, graded at corners and narrow places"""
import sys, json, math, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
import triangle, cases
from own import inside
def mesh(c, h0, q=1.):
    """h0 far; at corners down to a hundredth, in a gap g: g/4"""
    pts = []; seg = []; 
    def ring(P):
        n = len(pts); P = np.asarray(P).tolist(); pts.extend(P); seg.extend([[n+i, n+(i+1) % len(P)] for i in range(len(P))])
    if c['kind'] == 'thin': W = cases.slot(c['w'], c['t']); ring(W['rooms'][0]); cor = np.array(W['rooms'][0])[[2, 3, 8, 9]]; reg = []
    else: ring(cases.ROOM); ring(c['V']); cor = np.asarray(c['V']); reg = [[*np.mean(c['V'], 0), 2, 0], [*cases.pl([[.05, LY_-.05]])[0], 1, 0]]
    d = dict(vertices=np.array(pts), segments=np.array(seg)); fl = 'pq28A' if reg else 'pq28'
    if reg: d['regions'] = np.array(reg, float)
    m = triangle.triangulate(d, fl+'a%g' % (h0*h0/2)); g = c['gap']; F = cases.fr
    def size(X):
        r = np.sqrt(((X[:, None]-cor[None])**2).sum(2)).min(1); s = np.minimum(h0, .004*q+.22*q*r); y = F(X)
        if c['kind'] == 'thin': a = np.maximum(abs(y[:, 0]-cases.LX/2)-c['t']/2, 0); b = np.maximum(abs(y[:, 1]-.45*cases.LY)-g/2, 0); return np.minimum(s, g*q/6+.25*np.hypot(a, b))
        a = np.maximum(y[:, 1]-g, 0); b = np.maximum(abs(y[:, 0]-np.clip(y[:, 0], *np.sort(F(np.asarray(c['V'])[np.argsort(F(np.asarray(c['V']))[:, 1])[:2]])[:, 0]))), 0); return np.minimum(s, g*q/4+.25*np.hypot(a, b))
    for _ in range(14):
        P, Tr = m['vertices'], m['triangles']; ce = P[Tr].mean(1); e = P[Tr]; A = abs((e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 2, 0]-e[:, 0, 0])*(e[:, 1, 1]-e[:, 0, 1]))/2; w = size(ce)**2*.45
        if (A <= w).all(): break
        m['triangle_max_area'] = np.maximum(w, A/6)[:, None]; m = triangle.triangulate(m, 'rpq28a'+('A' if reg else ''))
    return m['vertices'], m['triangles'], (m['triangle_attributes'].ravel().round().astype(int) if reg else np.ones(len(m['triangles']), int))
LY_ = cases.LY
def rule():
    x, w = np.polynomial.legendre.leggauss(5); x = (x+1)/2; w = w/2; s, t = np.repeat(x, 5), np.tile(x, 5); return np.stack([1-s, s*(1-t), s*t], 1), np.repeat(w, 5)*np.tile(w, 5)*s*2
LAM, WQ = rule()
def p2(l): a, b, c = l.T; return np.stack([a*(2*a-1), b*(2*b-1), c*(2*c-1), 4*b*c, 4*c*a, 4*a*b], 1), np.stack([np.stack([4*a-1, 0*a, 0*a], 1), np.stack([0*a, 4*b-1, 0*a], 1), np.stack([0*a, 0*a, 4*c-1], 1), np.stack([0*a, 4*c, 4*b], 1), np.stack([4*c, 0*a, 4*a], 1), np.stack([4*b, 4*a, 0*a], 1)], 1)
class FE:
    def __init__(s, c, h0, q=1.):
        s.c = c; P, Tr, at = mesh(c, h0, q); s.P, s.Tr, s.at_ = P, Tr, at; n = len(P); E = np.sort(np.concatenate([Tr[:, [1, 2]], Tr[:, [2, 0]], Tr[:, [0, 1]]]), 1); u, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); s.D = np.hstack([Tr, n+inv.reshape(3, -1).T]); s.nv = n+len(u); s.xy = np.vstack([P, P[u].mean(1)])
        e = P[Tr]; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); s.det = np.linalg.det(J); Ji = np.linalg.inv(J); g = np.stack([-Ji.sum(1), Ji[:, 0], Ji[:, 1]], 1); s.g = g; N, dN = p2(LAM); s.N = N; s.dN = np.einsum('qab,tbd->tqad', dN, g); s.w = abs(s.det)[:, None]/2*WQ[None]; s.X = np.einsum('qa,tad->tqd', LAM, e)
        F = cases.fr(s.xy); t = 1e-9; b = np.zeros(s.nv, bool); bd = np.concatenate([u[cnt == 1].ravel(), n+np.flatnonzero(cnt == 1)]); b[bd] = True
        if c['kind'] == 'thin': b &= ~(((abs(F[:, 0]) < t) | (abs(F[:, 0]-cases.LX) < t)) & (F[:, 1] > t) & (F[:, 1] < cases.LY-t)); s.end = [(u[k], n+k) for k in np.flatnonzero(cnt == 1) if abs(F[u[k], 0]).max() < t]
        s.free = np.flatnonzero(~np.r_[b, b]); key = Tr*4+at[:, None]; v, i = np.unique(key, return_inverse=True); s.pd = i.reshape(Tr.shape); s.npr = len(v)
    def solve(s, mu=None):
        c = s.c; w = s.w; nt = len(w); D = s.D; el = (s.at_ == 2) & (c['kind'] == 'soft'); m = np.ones_like(w) if mu is None else mu; m = np.where(el[:, None], c.get('G', 0), m); x, y = s.dN[..., 0], s.dN[..., 1]; W = w*m; e = lambda a, b, W=W: np.einsum('tq,tqa,tqb->tab', W, a, b); K = [2*e(x, x)+e(y, y), e(y, x), 2*e(y, y)+e(x, x)]
        Nn = np.broadcast_to(s.N, x.shape); X = s.X.reshape(-1, 2); f = np.zeros(2*s.nv); s.c0 = 0.
        if c['kind'] != 'thin':
            if c['kind'] == 'soft': k = np.where(el[:, None], c['kb'], 0)*np.ones_like(w); g = cases.pull(X).reshape(2, nt, -1); 
            else: kp = cases.kpump(X).reshape(nt, -1)*(c['kind'] != 'rig'); k = kp+np.where(s.at_ == 2, c.get('k', 0), 0)[:, None]; g = cases.pump(X).reshape(2, nt, -1)*(kp/np.maximum(k, 1e-300))
            M = np.einsum('tq,qa,qb->tab', w*k, s.N, s.N); K[0] = K[0]+M; K[2] = K[2]+M; s.k = k; s.gg = g
            for d in (0, 1): np.add.at(f, D+d*s.nv, np.einsum('tq,qa->ta', w*k*g[d], s.N)); s.c0 += (w*k*g[d]**2).sum()
        else:
            nr = np.array([math.cos(cases.PH), math.sin(cases.PH)])
            for (a, b), q in s.end:
                L = np.hypot(*(s.xy[a]-s.xy[b]))
                for i, z in ((a, 1/6), (b, 1/6), (q, 2/3)): f[i] += c['P']*L*z*nr[0]; f[i+s.nv] += c['P']*L*z*nr[1]
        if c['kind'] == 'rig': f[:] = 0; s.c0 = 0.
        n = s.nv; I = np.repeat(D, 6, 1).ravel(); Jj = np.tile(D, (1, 6)).ravel(); A = sp.csr_matrix((np.concatenate([K[0].ravel(), K[1].ravel(), K[1].transpose(0, 2, 1).ravel(), K[2].ravel()]), (np.concatenate([I, I, I+n, I+n]), np.concatenate([Jj, Jj+n, Jj, Jj+n]))), (2*n,)*2)
        q = np.einsum('tq,qa,tqb->tab', w, LAM, x), np.einsum('tq,qa,tqb->tab', w, LAM, y); I = np.repeat(s.pd, 6, 1).ravel(); Jj = np.tile(D, (1, 3)).ravel(); B = -sp.csr_matrix((np.concatenate([q[0].ravel(), q[1].ravel()]), (np.r_[I, I], np.r_[Jj, Jj+n])), (s.npr, 2*n)); C = np.einsum('tq,qa,qb->tab', w*(el/max(c.get('lam', 1), 1e-300))[:, None], LAM, LAM); C = sp.csr_matrix((C.ravel(), (np.repeat(s.pd, 3, 1).ravel(), np.tile(s.pd, (1, 3)).ravel())), (s.npr,)*2)
        fix = np.zeros(2*n)
        if c['kind'] == 'rig': q_ = np.unique(D[s.at_ == 2]); s.free = np.setdiff1d(s.free, np.r_[q_, q_+n]); fix[q_] = 1.
        fr = s.free; Z = sp.bmat([[A[fr][:, fr], B[:, fr].T], [B[:, fr], -C-1e-11*sp.eye(s.npr)]]).tocsc(); b = np.r_[f[fr]-(A@fix)[fr], -B@fix]
        try:
            from pypardiso import PyPardisoSolver; S = PyPardisoSolver(mtype=11); S.factorize(Z.tocsr()); sv = lambda b: S.solve(Z.tocsr(), b)
        except Exception: lu = sla.splu(Z); sv = lu.solve
        z = sv(b); z = z+sv(b-Z@z); s.u = fix; s.u[fr] = z[:len(fr)]; s.f = f; s.J = s.c0-f@s.u if c['kind'] != 'rig' else s.u@(A@s.u); u = s.u.reshape(2, -1)[:, D]; gr = np.einsum('dta,tqae->tqde', u, s.dN); s.r2 = 2*gr[..., 0, 0]**2+2*gr[..., 1, 1]**2+(gr[..., 0, 1]+gr[..., 1, 0])**2; s.div = gr[..., 0, 0]+gr[..., 1, 1]; s.v = np.einsum('dta,qa->dtq', u, s.N); s.nun = len(b); return s
    def out(s):
        c = s.c
        if c['kind'] == 'thin': return [s.f@s.u/c['P']]
        m = s.at_ == 2; w = s.w[m]; X = s.X[m]
        if c['kind'] == 'por': F = c['k']*s.v[:, m]*w; return [F[0].sum(), F[1].sum()]
        F = c['kb']*(s.gg[:, m]-s.v[:, m])*w; cen = (w[..., None]*X).sum((0, 1))/w.sum(); y = X-cen; return [F[0].sum(), F[1].sum(), float((F[1]*y[..., 0]-F[0]*y[..., 1]).sum()), float(math.sqrt((w*s.div[m]**2).sum()/w.sum()))]
    def at(s, X):
        from scipy.spatial import cKDTree
        P, Tr = s.P, s.Tr; e = P[Tr]; T = cKDTree(e.mean(1)); o = np.full((len(X), 2), np.nan); todo = np.arange(len(X))
        for k in (12, 60, 400, len(Tr)):
            if not len(todo): break
            _, I = T.query(X[todo], min(k, len(Tr))); l12 = np.einsum('nkab,nkb->nka', s.g[I][:, :, 1:], X[todo][:, None]-e[I][:, :, 0]); l = np.concatenate([1-l12.sum(2, keepdims=True), l12], 2); b = l.min(2); j = b.argmax(1); r = np.arange(len(todo)); ok = b[r, j] > -1e-9
            N, _ = p2(l[r, j][ok]); t = I[r, j][ok]; o[todo[ok]] = np.stack([(s.u[s.D[t]]*N).sum(1), (s.u[s.nv+s.D[t]]*N).sum(1)], 1); todo = todo[~ok]
        return o
def run(name, h0, q=1.):
    c = cases.case(name); s = FE(c, h0, q)
    if c['kind'] == 'thin':
        m = cases.carreau(c['n']); mu = None; last = None
        for it in range(200):
            s.solve(mu); d = 1 if last is None else np.abs(s.u-last).max()/np.abs(s.u).max(); last = s.u
            if d < 1e-7: break
            mu = m(s.r2)
        s.passes = it
    else: s.solve()
    return c, s
if __name__ == '__main__':
    for name in sys.argv[2:]:
        o = []
        for h0, q in ((.2, 1.), (.1, .5)):
            t = time.time(); c, s = run(name, h0, q); A, B = cases.probes(c); o.append((s.out(), s.J, s.at(A), s.at(B), s.nun, time.time()-t)); print(name, h0, s.nun, s.out(), s.J, round(time.time()-t, 1), flush=True)
        rms = lambda v: float(np.sqrt(np.nanmean(v**2))); a, b = o
        r = dict(case=name, out=b[0], J=b[1], self_vel=rms(a[2]-b[2])/rms(b[2]), self_gap=rms(a[3]-b[3])/rms(b[3]), self_out=(np.abs(np.array(a[0])-b[0])/np.abs(b[0]).max()).tolist(), n=b[4]); print(json.dumps(r), flush=True)
        np.savez(sys.argv[1]+name+'.npz', A=b[2], B=b[3], out=np.array(b[0]), J=b[1], self_vel=r['self_vel'], self_gap=r['self_gap'], self_out=np.array(r['self_out']))
