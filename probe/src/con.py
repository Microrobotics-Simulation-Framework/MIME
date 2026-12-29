"""Touching and holes in form "foot" (seat R7CON). Meshes that carry a gap of any size, down to 0, as strips; loads that press, slide and roll two faces against each other; the solve by factors of the rows (QR) beside the usual one.
python con.py OUT key=val,... scene ...
scenes: pads:g:mu[:shift]  floor:g:mu  disc:g:mu  short:l:g:mu (two boxes meeting over length l)  ring:g:mu (bent bar, its two ends facing)  tilt:th:g:mu (box over floor standing on a corner)"""
import sys, json, time
from foot import *
from core import _inpoint
from scipy.spatial import cKDTree
ROOM = (8., 6.)
# ------------------------------------------------------------------ meshes
def line(x0, x1, h):                               # places from x0 to x1, spacing h(x)
    o = [x0]
    while o[-1] < x1:
        s = h(o[-1]); s = min(s, h(min(x1, o[-1]+s))*1.5); o.append(o[-1]+s)
    o = np.array(o); return x0+(o-x0)*(x1-x0)/(o[-1]-x0)
def strip_mesh(polys, films, crit, q=1., hi=.5, lo=.05, a=.35, nl=3, hf=.1, room=ROOM):
    """films: list of (A, B): facing points (K, 2) of two faces; crit: list of (point, size there)"""
    import triangle as tr
    cp = np.array([p for p, _ in crit]); cs = np.array([s for _, s in crit]); T = cKDTree(np.concatenate([cap(P, .01) for P in polys]))
    def size(x):
        s = np.minimum(hi*q, lo*q+a*T.query(x)[0])
        return np.minimum(s, (cs[None]*q+a*np.hypot(x[:, None, 0]-cp[None, :, 0], x[:, None, 1]-cp[None, :, 1])).min(1)) if len(cp) else s
    V, S = [], []; key = {}
    def add(p):
        k = (round(p[0]*1e10), round(p[1]*1e10))
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if (k[0]+i, k[1]+j) in key: return key[k[0]+i, k[1]+j]
        key[k] = len(V); V.append(np.array(p, float)); return key[k]
    seg = lambda i, j: S.append((min(i, j), max(i, j))) if i != j else None
    pre = np.concatenate([np.concatenate(f) for f in films]) if films else np.zeros((0, 2)); cov = [np.stack([f[k][:-1], f[k][1:]], 1) for f in films for k in (0, 1)]; cov = np.concatenate(cov) if cov else np.zeros((0, 2, 2))
    def outline(P):
        for p, r in zip(P, np.roll(P, -1, 0)):
            L = np.hypot(*(r-p)); e = (r-p)/L; n = np.array([-e[1], e[0]]); t = (pre-p)@e; d = abs((pre-p)@n); t = t[(d < 1e-10) & (t > 1e-10) & (t < L-1e-10)]; mc = cov.mean(1); on = (abs((mc-p)@n) < 1e-10); tc = np.sort((mc[on]-p)@e); old = add(p)
            if len(cp):                                # a node where a sharp point faces the middle of a side (else the fine nodes land beside it)
                z = (cp-p)@e; z = z[(abs((cp-p)@n) < .2) & (z > 1e-10) & (z < L-1e-10)]; ts = np.sort(t); z = [v for v in z if not (len(ts) and (abs(ts-v).min() < 1e-10 or ts[0] < v < ts[-1]))]; t = np.r_[t, z]
            t = np.r_[0, np.sort(t), L]; t = t[np.r_[True, np.diff(t) > 1e-10]]
            for u, v in zip(t[:-1], t[1:]):
                mid = (u+v)/2; inn = len(tc) and abs(tc-mid).min() < 1e-9+1e-6*(v-u)
                if not inn:
                    w = line(u, v, lambda z: float(size((p+e*z)[None])[0]))
                    for z in w[1:-1]: k = add(p+e*z); seg(old, k); old = k
                k = add(p+e*v) if v < L else add(r); seg(old, k); old = k
    outline(np.array([[0, 0], [room[0], 0], room, [0, room[1]]], float))
    for P in polys: outline(P)
    H = []; Q = []
    for A, B in films:
        ia = [add(p) for p in A]; ib = [add(p) for p in B]
        g = np.hypot(*(B-A).T)
        if g.max() < 1e-9: continue
        C = []
        for k in range(len(A)):
            C.append([ia[k]]+[None]*(nl-1)+[ib[k]])
        def sidepts(k): 
            for l in range(1, nl): C[k][l] = add(A[k]+(B[k]-A[k])*l/nl)
        for k in (0, len(A)-1):
            sidepts(k)
            for l in range(nl): seg(C[k][l], C[k][l+1])
        k = len(A)//2; H.append((A[k-1]+A[k]+B[k-1]+B[k])/4); Q.append((C, A, B))
    R = [[1e-3, 1e-3, 1, 0]]
    for i, P in enumerate(polys): R.append([*_inpoint(P), i+2, 0])
    d = dict(vertices=np.array(V), segments=np.array(sorted(set(S))), regions=np.array(R, float))
    if H: d['holes'] = np.array(H)
    nv = len(V); t = tr.triangulate(d, 'pq28AYYa%g' % (hi*q)**2)
    for _ in range(40):
        p, e = t['vertices'], t['triangles']; z = p[e]; ar = abs((z[:, 1, 0]-z[:, 0, 0])*(z[:, 2, 1]-z[:, 0, 1])-(z[:, 1, 1]-z[:, 0, 1])*(z[:, 2, 0]-z[:, 0, 0]))/2; want = .45*size(z.mean(1))**2; bad = (ar > 1.05*want)
        eb = np.sort(e, 1)
        if not bad.any(): break
        n0 = len(e); t = dict(vertices=p, triangles=e, segments=t['segments'], triangle_attributes=t['triangle_attributes'], triangle_max_area=np.where(bad, np.maximum(want, ar/8), -1.)[:, None], **({'holes': d['holes']} if H else {})); t = tr.triangulate(t, 'rpq28AYYa')
        if len(t['triangles']) == n0: break
    p, e = t['vertices'], t['triangles']; lab = np.round(t['triangle_attributes'][:, 0]).astype(int)-1; lab[lab < 0] = 0; X = [p]; E = [e]; Lb = [lab]; n = len(p); new = []
    assert abs(p[:nv]-np.array(V)).max() < 1e-13
    for C, A, B in Q:
        for k in range(1, len(A)-1):
            for l in range(1, nl): C[k][l] = n+len(new); new.append(A[k]+(B[k]-A[k])*l/nl)
        c = np.array(C); i00, i10, i01, i11 = c[:-1, :-1].ravel(), c[1:, :-1].ravel(), c[:-1, 1:].ravel(), c[1:, 1:].ravel(); t_ = np.r_[np.c_[i00, i10, i11], np.c_[i00, i11, i01]]; E.append(t_); Lb.append(np.zeros(len(t_), int))
    p = np.r_[p, np.array(new)] if new else p; e = np.concatenate(E); lab = np.concatenate(Lb); z = p[e]; dt = (z[:, 1, 0]-z[:, 0, 0])*(z[:, 2, 1]-z[:, 0, 1])-(z[:, 1, 1]-z[:, 0, 1])*(z[:, 2, 0]-z[:, 0, 0]); k = dt != 0; e, lab, dt = e[k], lab[k], dt[k]; e[dt < 0] = e[dt < 0][:, [0, 2, 1]]
    ar = abs(dt).sum()/2; assert abs(ar/(room[0]*room[1])-1) < 1e-9, ('area', ar); return p, e, lab
# ------------------------------------------------------------------ scenes: bodies, films(q), critical points
class Sc: pass
def real(P): a, b = P-np.roll(P, 1, 0), np.roll(P, -1, 0)-P; t = np.abs(np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))); return P[t > .3]
def build(t, f, o):
    k, *a = t.split(':'); a = [float(z) for z in a]; g_ = lambda k_, z, c=float: c(o.get(k_, z)); r = Sc(); r.name = t; r.pair = []; r.crit = []
    kw = dict(hb=g_('hb', .5)*f, w=g_('w', 1), fine=g_('fine', 4, int), loc=g_('loc', 1)*f, part=g_('part', 2), rigid=bool(g_('rig', 0, int))); B = lambda s, c, th=0., mu=1e6, **q: Foot(s, Rigid(c, th), mu, **{**kw, **q})
    mouth = lambda x0, x1, gap, q: lambda x: q*min(.1, .3*gap(x)+.3*min(x-x0, x1-x) if gap(x) > 0 else min(1e-3, .05*(x1-x0))+.3*min(x-x0, x1-x))
    def flat(x0, x1, ya, yb, m0=1, m1=1):          # yb: function
        gap = lambda x: yb(x)-ya
        def F(q): x = line(x0, x1, mouth(x0, x1, gap, q)); return np.c_[x, 0*x+ya], np.c_[x, [yb(z) for z in x]]
        for x in (x0, x1): r.crit += [((x, ya), max(.3*gap(x), min(1e-3, .05*(x1-x0)) if gap(x) == 0 else 0)), ((x, yb(x)), max(.3*gap(x), min(1e-3, .05*(x1-x0)) if gap(x) == 0 else 0))]
        return F
    if k == 'pads': g, mu = a[:2]; s = a[2] if len(a) > 2 else 0.; b = [B(boxshape(1.6, 1.2), (4.2, 3.-.6), mu=mu), B(boxshape(1.6, 1.2), (4.2+s, 3.+g+.6), mu=mu)]; r.films = [flat(4.2-.8+max(s, 0.), 4.2+.8+min(s, 0.), 3., lambda x: 3.+g)]; r.pair = [(0, 1)]; r.c = (4.2+s/2, 3.+g/2)
    elif k == 'floor': g, mu = a; b = [B(boxshape(1.6, 1.2), (4.2, g+.6), mu=mu)]; r.films = [flat(3.4, 5., 0., lambda x: g)]; r.pair = [(0, None)]; r.c = (4.2, 0.)
    elif k == 'tilt':
        th, g, mu = a; c = np.array([4.2, 0.]); cn = Rigid((0, 0), th).fwd(np.array([[-.8, -.6]]))[0]; ctr = c-cn+np.array([-.8, g]); b = [B(boxshape(1.6, 1.2), ctr, th, mu=mu)]; x0 = c[0]-.8; x1 = x0+1.6*math.cos(th); r.films = [flat(x0, x1, 0., lambda x: g+(x-x0)*math.tan(th))]; r.pair = [(0, None)]; r.c = (4.2, 0.)
    elif k == 'disc':
        g, mu = a; R = .8; th = line(0., np.pi, lambda z: min(np.pi/40, .1*math.hypot(math.sqrt(g/R), z))); th = np.r_[-th[1:-1][::-1], th]; P = np.stack([R*np.sin(th), -R*np.cos(th)], 1); sh = Shape(P, box=[[-R, -R], [R, R]], curved=True); C = np.array([4.2, R+g]); b = [B(sh, C, mu=mu)]; m = abs(th) < .45; A = P[m]+C; yb = A.copy(); wl = np.c_[A[:, 0], 0*A[:, 0]]
        def F(q): return wl, yb
        r.films = [F]; r.crit = [((*p,), .3*yb[i, 1]) for i in (0, -1) for p in (wl[i], yb[i])]; r.pair = [(0, None)]; r.c = (4.2, 0.)
    elif k in ('discs', 'discb'):                  # round on round (stiffness mu above, m2 below), round on the middle of a block's face
        g, mu = a[:2]; m2 = a[2] if len(a) > 2 else mu; R = .8; R2 = .8 if k == 'discs' else 1e9; th = line(0., np.pi, lambda z: min(np.pi/40, .1*math.hypot(math.sqrt(g/R), z))); th = np.r_[-th[1:-1][::-1], th]; P = np.stack([R*np.sin(th), -R*np.cos(th)], 1); D = lambda P: Shape(P, box=[[-R, -R], [R, R]], curved=True); y0 = 2.6; m = abs(th) < .4; A = P[m]+[4.2, y0+g+R]
        b = [B(D(P), (4.2, y0+g+R), mu=mu), B(D(-P), (4.2, y0-R), mu=m2) if k == 'discs' else B(boxshape(2., 1.2), (4.3, y0-.6), mu=m2)]; lo_ = np.c_[A[:, 0], y0-R+np.sqrt(R*R-(A[:, 0]-4.2)**2)] if k == 'discs' else np.c_[A[:, 0], 0*A[:, 0]+y0]
        if k == 'discs': lo_ = np.stack([4.2+P[m][:, 0], y0-R-P[m][:, 1]], 1)
        F = lambda q: (lo_, A); r.films = [F]; r.crit = [((*p,), .3*(A-lo_)[i, 1]) for i in (0, -1) for p in (lo_[i], A[i])]; r.pair = [(1, 0)]; r.c = (4.2, y0)
    elif k == 'post': g, mu = a; y0 = 2.6; b = [B(boxshape(1.6, 1.2), (4.2, y0-.6), mu=mu), B(boxshape(.3, 1.), (4.33, y0+g+.5))]; r.films = [flat(4.18, 4.48, y0, lambda x: y0+g)]; r.pair = [(0, 1)]; r.c = (4.33, y0)
    elif k == 'corner':                            # a box standing on one corner on the middle of a soft block's face
        th, g, mu = a[:3]; m2 = a[3] if len(a) > 3 else mu; y0 = 2.; cn = Rigid((0, 0), th).fwd(np.array([[-.5, -.4]]))[0]; b = [B(boxshape(1.6, 1.2), (4.2, y0-.6), mu=mu), B(boxshape(1., .8), np.array([4.1, y0+g])-cn, th, mu=m2)]; r.films = []; r.crit = [((4.1, y0), .3*g), ((4.1, y0+g), .3*g)]; r.pair = [(0, 1)]; r.c = (4.1, y0)
    elif k == 'short': l, g, mu = a; b = [B(boxshape(1.6, 1.2), (4.-.8+l/2, 3.-.6), mu=mu), B(boxshape(1.6, 1.2), (4.+.8-l/2, 3.+g+.6), mu=mu)]; r.films = [flat(4.-l/2, 4.+l/2, 3., lambda x: 3.+g)] if l > 1e-9 else []; r.crit += [] if l > 1e-9 else [((4.+l/2, 3.), .3*math.hypot(l, g)), ((4.-l/2, 3.+g), .3*math.hypot(l, g))]; r.pair = [(0, 1)]; r.c = (4., 3.+g/2)
    elif k == 'ring':                              # the gap is that at the middle of the two ends
        g, mu = a; A, H = 4., .5; cv = 2*np.pi/(A+g); sh = boxshape(A, H); b = [Foot(sh, Bend((4.2, 2.4), .2, cv), mu, seg=.08, **kw)]; mp = b[0].mp
        def F(q): y = line(-H/2, H/2, lambda y: q*min(.1, .3*g+.3*min(y+H/2, H/2-y) if g > 0 else 1e-3+.3*min(y+H/2, H/2-y))); return mp.fwd(np.c_[0*y-A/2, y]), mp.fwd(np.c_[0*y+A/2, y])
        for y in (-H/2, H/2): r.crit += [((*mp.fwd(np.array([[x, y]]))[0],), max(.3*g, 1e-3*(g == 0))) for x in (-A/2, A/2)]
        r.films = [F]; r.ends = 1
    q = {k_: (tuple(float(z) for z in o[k_].split('/')) if o[k_] else ()) for k_ in ('Ls', 'pose', 'marks') if k_ in o}; q |= {k_: int(o[k_]) for k_ in ('phi',) if k_ in o}
    r.sc = FScene(b, h=f, **q); r.sc.gd = g_('gd', 100.); r.W = [z.world() for z in b]; r.g = g
    for P in r.W: r.crit += [((*p,), .0045) for p in real(P)]
    return r
def msh(r, q, nl): return strip_mesh(r.W, [F(q) for F in r.films], r.crit, q, nl=nl)
# ------------------------------------------------------------------ loads: singles as before, then press, slide, roll of one body against the other (or the floor), each with no moment about the contact
def lds(r):
    b = r.sc.b; o = [l for i, z in enumerate(b) for l in loads(z, i, z.mu < 1e5)]; r.names = [f'{i}{n}' for i, z in enumerate(b) for n in ('x', 'y', 't', 's', 'b')[:5 if z.mu < 1e5 else 3]]; r.ns = len(o)
    if getattr(r, 'ends', 0):
        z = b[0]; h = z.sh.box[1][0]
        def end(k):
            def f(x): X, Y = z.mp.inv(x); v = np.sign(X[0])*np.clip((abs(X[0])-.7*h)/(.3*h), 0, 1); n = np.stack([X[1], X[2]] if k == 0 else [Y[1], Y[2]], 1); return n/np.hypot(*n.T)[:, None]*v[:, None]*(1. if k == 0 else np.sign(X[0])[:, None]**2)
            return f
        o += [(0, end(0)), (0, end(1))]; r.names += ['open', 'shear']; r.ns = len(o)
    r.multi = []
    def wrench(i, fx, fy, m):
        P = r.W[i]; Q = np.roll(P, -1, 0); k = P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]; A = k.sum()/2; c = ((P+Q)*k[:, None]).sum(0)/(6*A); p, q = P-c, Q-c; k = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]; J = (k*((p*p).sum(1)+(p*q).sum(1)+(q*q).sum(1))).sum()/12; m = m-((c[0]-r.c[0])*fy-(c[1]-r.c[1])*fx); return (i, lambda x: np.stack([fx/A-m/J*(x[:, 1]-c[1]), fy/A+m/J*(x[:, 0]-c[0])], 1))
    for i, j in r.pair:
        for n, v in (('press', (0, 1, 0)), ('slide', (1, 0, 0)), ('roll', (0, 0, 1))):
            m = [wrench(i, *[-z for z in v])]+([wrench(j, *v)] if j is not None else []); r.names.append(n); r.multi.append((len(o), len(m))); o += m
    return o
def comb(r, F):                                    # loads that act on two bodies are summed
    return np.stack([F[:, j] for j in range(r.ns)]+[F[:, a:a+n].sum(1) for a, n in r.multi], 1)
def truth(r, L, q, nl):
    M = msh(r, q, nl); f = FEM(r.sc, M, L); T = np.eye(len(L))[:, :r.ns]; T = np.c_[T, np.stack([np.isin(np.arange(len(L)), np.arange(a, a+n)).astype(float) for a, n in r.multi], 1)] if r.multi else T; f.P = T.T@f.P@T; f.z = f.z@T; f.nt = len(M[1]); return f
def flux(r, vel, A, B):                            # flow through the gap: across the line A-B
    x, w = np.polynomial.legendre.leggauss(6); t = (x+1)/2; d = B-A; u = vel(A+d*t[:, None]); return np.einsum('q,qdl,d->l', w/2, u, np.array([d[1], -d[0]]))
def femvel(f):
    from truth import at
    return lambda x: at(f, x)
# ------------------------------------------------------------------ the form: rows factored, never squared
def solve(r, x, w, lab, L, delta=1e-12, chunk=4000, chol=True):
    s = r.sc; R = np.zeros((0, s.N)); K = 0.; F = np.zeros((s.N, len(L)))
    for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
        gx, gy, xx, xy, yy, _ = s.rows(x[q], lab[q]); mu = np.full(len(q), s.mu)
        for i, b in enumerate(s.b): mu[lab[q] == i+1] = b.mu
        a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]).tocsr(); c = np.flatnonzero(np.diff(A.tocsc().indptr)); D = A[:, c].toarray()
        if chol: K = K+(A.T@A).toarray()
        D = la.qr(D, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)] if len(D) > len(c) else D; E = np.zeros((len(D), s.N)); E[:, c] = D; R = np.r_[R, E]
        if len(R) > 3*s.N: R = la.qr(R, mode='r', overwrite_a=True, check_finite=False)[0][:s.N]
        for j, (i, f) in enumerate(L):
            t = lab[q] == i+1
            if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
    F = comb(r, F); dg = np.sqrt((R**2).sum(0)); i = np.flatnonzero(~s.dead_ & (dg > 1e-13*dg.max())); d = 1/dg[i]; n = len(i); U = la.qr(np.r_[R[:, i]*d, delta*np.eye(n)], mode='r', check_finite=False)[0][:n]; b = d[:, None]*F[i]; y = la.solve_triangular(U, b, trans='T'); z = la.solve_triangular(U, y)
    o = Sc(); o.P = y.T@y; o.n = n; o.c = np.zeros((s.N, F.shape[1])); o.c[i] = d[:, None]*z; o.small = float(abs(np.diag(U)).min()); o.big = float(abs(z).max()); o.Pc = None
    if chol:
        A = K[np.ix_(i, i)]*d[:, None]*d
        try:
            C = la.cho_factor(A+1e-13*np.eye(n), lower=True, check_finite=False); z = la.cho_solve(C, b)
            for _ in range(8): z += la.cho_solve(C, b-A@z)
            o.Pc = b.T@z
        except Exception: pass
    return o
def mixt(P, Q, n):                                 # worst mixture; those weaker than 1e-7 of the strongest are left out (rule of seat R7SCS)
    P, Q = P[:n, :n], Q[:n, :n]; d = 1/np.sqrt(np.diag(Q)); w, V = np.linalg.eigh((Q+Q.T)/2*d*d[:, None]); k = w > 1e-7*w.max(); V = V[:, k]/np.sqrt(w[k]); e = 100*np.linalg.eigvalsh(V.T@((P+P.T)/2*d*d[:, None])@V)-100; return [round(float(e[0]), 2), round(float(e[-1]), 2)]
def dp(P, Q): return (100*np.diag(P)/np.diag(Q)-100)
def t0(t, o):                                      # g0: the judge has this gap instead (0: the two are one piece)
    if 'g0' not in o: return t
    k = t.split(':'); k[{'pads': 1, 'floor': 1, 'disc': 1, 'ring': 1, 'short': 2, 'tilt': 2}[k[0]]] = o['g0']; return ':'.join(k)
def theory(r):                                     # stiff limit, film formulas: speed under unit push / slide / roll
    k, *a = r.name.split(':'); g = r.g
    if k in ('pads', 'floor') and (k == 'floor' or len(a) < 3): return [g**3/1.6**3, g/1.6, 60*g**3/1.6**5]
    if k == 'disc': al = math.acosh(1+g/.8); return [(al-math.tanh(al))/4/math.pi, None, None]
def run(t, f, o, ref=None):
    s0 = time.time(); r = build(t, f, o); L = lds(r); q = float(o.get('q', 1)); nl = int(o.get('nl', 3))
    if ref is None: rt = build(t0(t, o), f, o); Lt = lds(rt); a, ref = truth(rt, Lt, 1.4*q, nl), truth(rt, Lt, .8*q, nl+1); ref.own = dp(a.P, ref.P); ref.ownm = mixt(a.P, ref.P, r.ns)
    s1 = time.time(); M = msh(r, float(o.get('qp', 1.4)), int(o.get('np', 1))); x, w, lab = mpts(M, int(o.get('ng', 6))); u = solve(r, x, w, lab, L, float(o.get('delta', 1e-12))); 
    d = dict(task=t, set=o, cell=f, names=r.names, err=dp(u.P, ref.P).round(2).tolist(), mix=mixt(u.P, ref.P, r.ns), errc=None if u.Pc is None else dp(u.Pc, ref.P).round(2).tolist(), own=ref.own.round(2).tolist(), ownm=ref.ownm, T=np.diag(ref.P).tolist(), P=np.diag(u.P).tolist(), n=u.n, pts=len(x), tri=ref.nt, small=u.small, big=u.big, sec=[round(s1-s0), round(time.time()-s1)])
    d['th'] = theory(r)
    if r.g > 0 and r.films and 'g0' not in o:
        A, B = r.films[0](1.); k = len(A)//2; A, B = A[k], B[k]
        e_ = 1e-3*(B-A); z = r.sc.rows(np.array([B-e_, A+e_]), np.array([0, 0])); q_ = z[5]@u.c; d['Q'] = (q_[0]-q_[1]).tolist()
        try: d['Qt'] = flux(r, femvel(ref), A, B).tolist()
        except Exception as e: d['Qt'] = repr(e)[:80]
    return d, ref
def show(d): print(d['task'], 'f%g' % d['cell'], {k: v for k, v in d['set'].items() if k != 'f'}, 'n%d pts%d tri%d' % (d['n'], d['pts'], d['tri']), 'sec', d['sec'], 'mix', d['mix'], 'own', max(map(abs, d['own'])), d['ownm'], 'small %.0e big %.0e' % (d['small'], d['big'])); print('   ', ' '.join('%s %.2f%s' % (n, e, '' if d['errc'] is None or abs(c-e) < .05 else '(%.1f)' % c) for n, e, c in zip(d['names'], d['err'], d['errc'] or d['err'])), flush=True)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); o = dict(z.split('=') for z in sys.argv[2].split(',') if z)
    for t in sys.argv[3:]:
        ref = None
        for f in [float(z) for z in o.get('f', '1').split('/')]:
            try: d, ref = run(t, f, o, ref)
            except Exception as e:
                import traceback; traceback.print_exc(); d = dict(task=t, set=o, cell=f, fail=repr(e)[:200]); print(t, f, 'FAIL', d['fail'], flush=True); out.write(json.dumps(d)+'\n'); continue
            show(d); out.write(json.dumps(d)+'\n'); out.flush()
