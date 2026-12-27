"""mesh.py with fewer points along polygons that stand for a smooth curve; the same mesh for every other scene"""
"""Fitted mesh (Triangle), curved six-node triangles, points and weights; reference: speed P2 + bubble, pressure in each triangle taken out."""
import math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, triangle as tr
from scene import *
def turn(s, e):
    """turn of the outline at a point where just two straight sides meet, else a large number"""
    L = [f for f in s.F if e in f[1:3]]
    if len(L) != 2 or any(f[0] != 'L' for f in L): return 9.
    d = [np.array(s.P[f[2] if f[1] == e else f[1]])-np.array(s.P[e]) for f in L]; return math.pi-math.acos(max(-1., min(1., d[0]@d[1]/np.hypot(*d[0])/np.hypot(*d[1]))))
def blunt(s, e):
    if not hasattr(s, 'bl'): s.bl = {}
    if e not in s.bl: s.bl[e] = turn(s, e) < .2
    return s.bl[e]
def far(s, f, X):
    """as feature, but sides of one smooth run (blunt points between, less than a third of a turn in all) are no film"""
    if not (blunt(s, f[1]) or blunt(s, f[2])): return feature(s, f, X)
    skip = {id(f)}
    for e0 in f[1:3]:
        e, g, t = e0, f, 0.
        while blunt(s, e):
            t += turn(s, e)
            if t > 1.: break
            g = [q for q in s.F if e in q[1:3] and q is not g][0]; skip.add(id(g)); e = g[2] if g[1] == e else g[1]
    o = [g for g in s.F if id(g) not in skip and not {g[1], g[2]} & {f[1], f[2]}]; return np.min([dist(s, g, X) for g in o], 0) if o else np.full(len(X), 1e9)
def build(s, fine=1., hmax=.5):
    seeds = []; cr = {}
    for f in s.F:
        u = (np.arange(200)+.5)/200; X = xy(s, f, u); q = np.minimum(far(s, f, X), 1e3); seeds += [(X, .7*fine*q)]
        for e in (f[1], f[2]): cr.setdefault(e, []).append(f)
    for e, L in cr.items():
        if all(f[0] == 'A' for f in L): continue
        m = min(min(length(s, f) for f in L), min(feature(s, f, np.array([s.P[e]]))[0] for f in L)); seeds.append((np.array([s.P[e]]), np.array([(.2 if blunt(s, e) else .02)*fine*m])))
    for f in s.F:
        if f[0] == 'A': seeds.append((xy(s, f, u), np.full(200, .35*fine*f[5][2])))
    SX = np.concatenate([a for a, _ in seeds]); SS = np.concatenate([b for _, b in seeds]); ok = SS < hmax*fine; SX, SS = SX[ok], SS[ok]
    def size(X):
        o = np.full(len(X), hmax*fine)
        for i in range(0, len(X), 4000): o[i:i+4000] = np.minimum(o[i:i+4000], (SS[None]+.35*np.hypot(X[i:i+4000, None, 0]-SX[None, :, 0], X[i:i+4000, None, 1]-SX[None, :, 1])).min(1)) if len(SS) else o[i:i+4000]
        return o
    V = list(s.P); E = []; M = []
    for k, f in enumerate(s.F):
        n = 4000; u = (np.arange(n)+.5)/n; w = np.cumsum(length(s, f)/n/size(xy(s, f, u))); m = max(1, int(math.ceil(w[-1]))); uu = np.interp(np.arange(1, m)*w[-1]/m, np.r_[0, w], np.arange(n+1)/n); ids = [f[1]]+list(range(len(V), len(V)+m-1))+[f[2]]; V += [tuple(p) for p in xy(s, f, uu)] if m > 1 else []
        E += list(zip(ids[:-1], ids[1:])); M += [k+10]*m
    d = dict(vertices=np.array(V), segments=np.array(E), segment_markers=np.array(M)[:, None], regions=np.array([[*r['at'], k, 0] for k, r in s.R.items() if r['kind'] != 'rigid'])); H = [r['at'] for r in s.R.values() if r['kind'] == 'rigid']
    if H: d['holes'] = np.array(H)
    m = tr.triangulate(d, 'pq28Ae')
    for it in range(12):
        T = m['vertices'][m['triangles']]; ar = .5*np.abs((T[:, 1, 0]-T[:, 0, 0])*(T[:, 2, 1]-T[:, 0, 1])-(T[:, 2, 0]-T[:, 0, 0])*(T[:, 1, 1]-T[:, 0, 1])); z = size(T.mean(1)); lim = .5*z*z
        if (ar <= lim*1.0001).all(): break
        m['triangle_max_area'] = lim[:, None]; m = tr.triangulate({k: m[k] for k in ('vertices', 'triangles', 'segments', 'segment_markers', 'triangle_attributes', 'triangle_max_area') if k in m}, 'prq28aAe')
    P = m['vertices'].copy(); T = m['triangles']; reg = np.rint(m['triangle_attributes'][:, 0]).astype(int); ed = {}; mid = np.zeros((len(T), 3), int); X = [tuple(p) for p in P]; seg = {tuple(sorted(e)): int(q)-10 for e, q in zip(m['segments'], m['segment_markers'][:, 0])}; X = list(P)
    def proj(k, p): a = s.F[k][5]; v = p-np.array(a[:2]); return np.array(a[:2])+v*a[2]/np.hypot(*v)
    for e, k in seg.items():
        if k >= 0 and s.F[k][0] == 'A':
            for i in e: X[i] = proj(k, X[i])
    for t in range(len(T)):
        for q, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
            e = tuple(sorted((T[t, a], T[t, b])))
            if e not in ed:
                p = (X[e[0]]+X[e[1]])/2; k = seg.get(e, -1)
                if k >= 0 and s.F[k][0] == 'A': p = proj(k, p)
                ed[e] = len(X); X.append(p)
            mid[t, q] = ed[e]
    X = np.array(X); on = {}                                                 # node -> faces
    for e, k in seg.items():
        for i in (*e, ed[e]): on.setdefault(i, set()).add(k)
    return X, np.c_[T, mid], reg, on
def rule(d):
    """points of a triangle by collapsed Gauss, exact to degree 2 d - 2 and symmetric enough"""
    g, w = np.polynomial.legendre.leggauss(d); g = (g+1)/2; w = w/2; A, B = np.meshgrid(g, g, indexing='ij'); return np.c_[A.ravel(), (B*(1-A)).ravel()], (np.outer(w, w)*(1-A)).ravel()
def shp(q):
    x, y = q.T; l = 1-x-y; N = np.stack([l*(2*l-1), x*(2*x-1), y*(2*y-1), 4*l*x, 4*x*y, 4*l*y], 1); a = 4*l-1; z = 0*x
    return N, np.stack([np.stack([-a, 4*x-1, z, 4*(l-x), 4*y, -4*y], 1), np.stack([-a, z, 4*y-1, -4*x, 4*x, 4*(l-y)], 1)], 1)
def points(X, T, d):
    q, w = rule(d); N, dN = shp(q); C = X[T]; x = np.einsum('qa,tax->tqx', N, C); J = np.einsum('qia,tax->tqix', dN, C); D = J[..., 0, 0]*J[..., 1, 1]-J[..., 0, 1]*J[..., 1, 0]; return q, x, np.abs(D)*w, J, D
def solve(s, X, T, reg, on, Kf=1e8, visc=None, d=5):
    """power of the load, speed at the points of rule d; visc: viscosity at the points (else the region's)"""
    q, x, w, J, D = points(X, T, d); N, dN = shp(q); l = 1-q.sum(1); bb = 27*l*q[:, 0]*q[:, 1]; db = 27*np.stack([q[:, 1]*(l-q[:, 0]), q[:, 0]*(l-q[:, 1])], 1)
    N = np.c_[N, bb]; dN = np.concatenate([dN, db[:, :, None]], 2); inv = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1), np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2)/D[..., None, None]; G = np.einsum('tqxi,qia->tqxa', inv, dN); nt = len(T); nn = len(X); dof = np.c_[T, nn+np.arange(nt)]; ntot = nn+nt
    R = s.R; mu = np.array([R[k]['mu'] for k in reg])[:, None]*np.ones_like(w) if visc is None else visc; al = np.array([R[k]['al'] for k in reg]); kk = np.array([R[k]['K'] if R[k]['kind'] == 'swell' else Kf*max(1., R[k]['mu']) for k in reg])
    Gx, Gy = G[:, :, 0], G[:, :, 1]; W = w*mu; XX = np.einsum('tq,tqa,tqb->tab', W, Gx, Gx); YY = np.einsum('tq,tqa,tqb->tab', W, Gy, Gy); XY = np.einsum('tq,tqa,tqb->tab', W, Gy, Gx); MM = np.einsum('tq,qa,qb->tab', w, N, N)*al[:, None, None]
    pb = np.stack([np.ones_like(x[..., 0]), x[..., 0]-x[..., 0].mean(1)[:, None], x[..., 1]-x[..., 1].mean(1)[:, None]], 2); pb[..., 1:] /= np.sqrt(w.sum(1))[:, None, None]; Mp = np.einsum('tq,tqi,tqj->tij', w, pb, pb); B = np.concatenate([np.einsum('tq,tqi,tqa->tia', w, pb, Gx), np.einsum('tq,tqi,tqa->tia', w, pb, Gy)], 2); S = np.einsum('tia,tij,tjb->tab', B, np.linalg.inv(Mp), B)*kk[:, None, None]
    A = np.concatenate([np.concatenate([2*XX+YY+MM, XY], 2), np.concatenate([XY.transpose(0, 2, 1), 2*YY+XX+MM], 2)], 1)+S; dd = np.c_[dof, dof+ntot]; K = sp.csr_matrix((A.ravel(), (np.repeat(dd, 14, 1).ravel(), np.tile(dd, (1, 14)).ravel())), (2*ntot, 2*ntot))
    fx = np.array([R[k]['f'][0] for k in reg]); fy = np.array([R[k]['f'][1] for k in reg]); p0 = np.stack([np.full(len(q), R[k]['p']) if R[k]['pf'] is None else R[k]['pf'](x[t]) for t, k in enumerate(reg)]); b = np.zeros(2*ntot)
    np.add.at(b, dof, np.einsum('t,tq,qa->ta', fx, w, N)+np.einsum('tq,tq,tqa->ta', w, p0, Gx)); np.add.at(b, dof+ntot, np.einsum('t,tq,qa->ta', fy, w, N)+np.einsum('tq,tq,tqa->ta', w, p0, Gy))
    rig = [k for k, r in R.items() if r['kind'] == 'rigid' and not r['held']]; fix = {}; free = np.ones(ntot, bool); I, Jj, V = [], [], []
    for n, F in on.items():
        for f in F:
            for k in s.F[f][3:5]:
                if not wet(s, k): fix[n] = max(k, fix.get(n, -1)) if n in fix else k
    for n, k in fix.items():
        free[n] = False
        if k in rig: c = R[k]['c']; m = rig.index(k); I += [n, n+ntot, n, n+ntot]; Jj += [3*m, 3*m+1, 3*m+2, 3*m+2]; V += [1., 1., -(X[n, 1]-c[1]), X[n, 0]-c[0]]
    fr = np.nonzero(np.r_[free, free])[0]; nf = len(fr); Tm = sp.csr_matrix((np.r_[np.ones(nf), V], (np.r_[fr, np.array(I, int)], np.r_[np.arange(nf), nf+np.array(Jj, int)])), (2*ntot, nf+3*len(rig))); bb = Tm.T@b
    for m, k in enumerate(rig): bb[nf+3*m:nf+3*m+3] += R[k]['F']
    KK = (Tm.T@K@Tm).tocsc(); lu = sla.splu(KK, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); y = lu.solve(bb); y += lu.solve(bb-KK@y); z = Tm@y; u = np.stack([np.einsum('qa,ta->tq', N, z[dof]), np.einsum('qa,ta->tq', N, z[dof+ntot])], -1)
    ux, uy, vx, vy = [np.einsum('tqa,ta->tq', g, z[dd]) for g, dd in ((Gx, dof), (Gy, dof), (Gx, dof+ntot), (Gy, dof+ntot))]
    return dict(P=float(bb@y), u=u, x=x, w=w, rig=y[nf:], g=np.sqrt(2*ux**2+2*vy**2+(uy+vx)**2), n=nf)
