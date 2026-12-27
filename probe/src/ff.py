"""Form F: numbers on faces, one average, a lattice field a material. One instant."""
import math, time, numpy as np, scipy.sparse as sp, scipy.linalg as la
import fill as F, mesh as ME
from scene import *
DEG = 4
def bs(t, h, o):
    """degree-4 splines at t: first index, values and three derivatives (4, n, 5)"""
    x = (t-o)/h; i = np.floor(x).astype(int); u = x-i; N = [np.ones((len(t), 1))]
    for p in range(1, DEG+1):
        A = np.zeros((len(t), p+1))
        for j in range(p): A[:, j] += (j+1-u)*N[-1][:, j]/p; A[:, j+1] += (u+p-1-j)*N[-1][:, j]/p
        N.append(A)
    out = [N[4]]
    for d in (1, 2, 3):
        A = N[4-d]
        for _ in range(d): A = np.pad(A, ((0, 0), (1, 0)))-np.pad(A, ((0, 0), (0, 1)))
        out.append(A/h**d)
    return i, np.stack(out)
def lat(X, h, off):
    """local splines (n, 25, 10) for points of one lattice cell and their integer names"""
    i, A = bs(X[:, 0], h, off[0]); j, B = bs(X[:, 1], h, off[1]); L = np.stack([np.einsum('na,nb->nab', A[a], B[b]).reshape(len(X), 25) for a, b in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))], 2); return L, [(i[0]+a, j[0]+b) for a in range(5) for b in range(5)]
class Src:
    """flow of a unit source spread over region k: speed (n, 2) and slopes (ux, uy, vx, vy)"""
    def __init__(s, sc, k):
        s.fs = [(f, 1. if f[3] == k else -1.) for f in sc.F if k in (f[3], f[4])]; s.sc = sc; s.disc = s.fs[0][0][5][:3] if s.fs[0][0][0] == 'A' else None
        if s.disc: s.A = math.pi*s.disc[2]**2
        else: s.A = sum(o*.5*(sc.P[f[1]][0]*sc.P[f[2]][1]-sc.P[f[2]][0]*sc.P[f[1]][1]) for f, o in s.fs)
    def __call__(s, X):
        if s.disc:
            y = X-np.array(s.disc[:2]); r2 = (y*y).sum(1); a2 = s.disc[2]**2; m = np.maximum(r2, a2); o = (r2 > a2)*1.; c = 1/(2*math.pi*m); return y*c[:, None], np.stack([c*(1-o*2*y[:, 0]**2/m), -c*o*2*y[:, 0]*y[:, 1]/m, -c*o*2*y[:, 0]*y[:, 1]/m, c*(1-o*2*y[:, 1]**2/m)], 1)
        V = np.zeros((len(X), 2)); G = np.zeros((len(X), 4)); k = -1/(2*math.pi*s.A)
        for f, o in s.fs:
            p, q = np.array(s.sc.P[f[1]]), np.array(s.sc.P[f[2]]); L = math.dist(p, q); t = (q-p)/L; n = np.array([t[1], -t[0]])*o; a = (p-X)@t; b = a+L; d = (X-p)@np.array([-t[1], t[0]]); ra, rb = np.maximum(a*a+d*d, 1e-300), np.maximum(b*b+d*d, 1e-300)
            at = np.arctan2(b*np.abs(d), d*d+0*b)-np.arctan2(a*np.abs(d), d*d+0*a) if False else np.arctan2(d*L, d*d+a*b); I = .5*(b*np.log(rb)-a*np.log(ra))-L+d*at
            It = -.5*(np.log(rb)-np.log(ra)); In = at                                  # slope of the integral of ln along t and along the left normal
            V += k*I[:, None]*n; g = It[:, None]*t+In[:, None]*np.array([-t[1], t[0]]); G += k*np.stack([n[0]*g[:, 0], n[0]*g[:, 1], n[1]*g[:, 0], n[1]*g[:, 1]], 1)
        return V, G
def cores(sc, k):
    """inverse maps of the opaque cores of all other bodies"""
    o = []
    for j, r in sc.R.items():
        if j in (k, 0): continue
        fs = [f for f in sc.F if j in f[3:5]]
        if fs[0][0] == 'A': c = fs[0][5]; o.append([1/c[2], 0, 0, 1/c[2], c[0], c[1]]); continue
        V = sorted({i for f in fs for i in f[1:3]}); P = np.array([sc.P[i] for i in V]); c = P.mean(0); a = np.arctan2(*(P-c).T[::-1]); P = P[np.argsort(a)]; e1, e2 = (P[1]-P[0])/2, (P[2]-P[1])/2; A = np.linalg.inv(np.c_[e1, e2]); o.append([A[0, 0], A[0, 1], A[1, 0], A[1, 1], *c])
    return np.array(o).reshape(-1, 6)
class Form:
    def __init__(s, sc, h=1., off=(.137, .291), hs=None, faces=True, reach=2., rs=1., nb=2, sd=1, pull=1, near=7):
        s.NB, s.SD, s.pull = nb, sd, pull
        s.sc, s.h, s.off, s.D = sc, h, off, reach*h; hs = h/2*rs if hs is None else hs; s.col = {}; s.n = 0; s.faces = faces
        s.oc = {k: cores(sc, k) for k in sc.R}
        nets = [k for k, r in sc.R.items() if r['net']]; s.pair = [(a, nets[-1]) for a in nets[:-1]]; s.src = {k: Src(sc, k) for k in nets}; s.Q = [s.new(('Q', k)) for k, _ in s.pair]
        s.mot = {k: [s.new(('M', k, i)) for i in range(4)] for k, r in sc.R.items() if r['kind'] == 'rigid'}
        # elements of faces
        node = {}; s.nd = []; el, eg, lr, rg = [], [], [], []; own = {}
        def nod(p, key):
            if key not in node: node[key] = len(s.nd); s.nd.append(p)
            return node[key]
        rig_face = lambda f: not (wet(sc, f[3]) and wet(sc, f[4]))
        for fi, f in enumerate(sc.F):
            L = length(sc, f); r = rig_face(f); g = np.linspace(0, 1, 4001); X = xy(sc, f, (g[1:]+g[:-1])/2)
            body = max(f[3:5]) > 0; z = np.full(4000, hs if body else h/4)
            if body and pull and f[0] == 'L': q = (g[1:]+g[:-1])/2*L; z = np.minimum(z, np.maximum(.7*np.minimum(q, L-q), hs*.5**near))
            if r:
                for k in nets: z = np.minimum(z, np.maximum(.02*h*0+1e-3, .3*np.min([dist(sc, e, X) for e, _ in s.src[k].fs], 0)))
            if f[0] == 'A': z = np.minimum(z, f[5][2]*(math.pi/16 if r else math.pi/6))
            w = np.r_[0, np.cumsum(L/4000/z)]; m = max(1 if f[0] == 'L' else 2, int(math.ceil(w[-1]-1e-9))); u = np.interp(np.arange(m+1)*w[-1]/m, w, g); u[0], u[-1] = 0, 1; P = xy(sc, f, u); P[0], P[-1] = sc.P[f[1]], sc.P[f[2]]; ids = [nod(P[0], ('p', f[1]))]+[nod(P[i], (fi, i)) for i in range(1, m)]+[nod(P[-1], ('p', f[2]))]
            for i in range(m):
                e = len(el); a = f[5]; el.append([0, *P[i], *P[i+1], 0] if f[0] == 'L' else [1, a[0], a[1], a[2], a[3]+(a[4]-a[3])*u[i], a[3]+(a[4]-a[3])*u[i+1]]); eg.append((ids[i], ids[i+1])); lr.append((f[3], f[4])); rg.append(r)
                if r:
                    k = [q for q in f[3:5] if not wet(sc, q)]; k = max(k)
                    for q in ids[i:i+2]: own[q] = max(k, own.get(q, -1)) if q in own else k
        s.nd = np.array(s.nd); nn = len(s.nd); s.el = np.array(el, float); s.eg = np.array(eg); s.lr = np.array(lr); s.nn = nn; ne = len(el); s.own = own
        # potential of the net flows along the outlines of rigid things
        nQ = len(s.Q); Th = np.zeros((nn, nQ)); V = np.zeros((nn, nQ, 2)); tmid = np.zeros((ne, nQ))
        s.V = lambda X: [tuple(a-b for a, b in zip(s.src[p](X), s.src[q](X))) for p, q in s.pair]
        if nQ:
            for q, (v, _) in enumerate(s.V(s.nd)): V[:, q] = v
            gx, gw = np.polynomial.legendre.leggauss(12); adj = {}; ed = {}
            for e in np.nonzero(rg)[0]:
                E = s.el[e]; u = (gx+1)/2
                if E[0] == 0: p, r = E[1:3], E[3:5]; X = p+(r-p)*u[:, None]; T = np.tile((r-p), (12, 1)); Xm = (p+r)/2; tm = (r-p)/np.hypot(*(r-p))
                else: t = E[4]+(E[5]-E[4])*u; X = E[1:3]+E[3]*np.c_[np.cos(t), np.sin(t)]; T = E[3]*(E[5]-E[4])*np.c_[-np.sin(t), np.cos(t)]; t = (E[4]+E[5])/2; Xm = E[1:3]+E[3]*np.array([math.cos(t), math.sin(t)]); tm = np.array([-math.sin(t), math.cos(t)])*np.sign(E[5]-E[4])
                for q, (v, _) in enumerate(s.V(np.r_[X, Xm[None]])):          # dpsi = grad psi . T = -v Tx + u Ty
                    ed.setdefault(e, []).append((gw/2)@(v[:-1, 0]*T[:, 1]-v[:-1, 1]*T[:, 0]))
                    t0, t1 = (tm, tm) if E[0] == 0 else [np.array([-math.sin(t), math.cos(t)])*np.sign(E[5]-E[4]) for t in E[4:6]]; cm = 1. if E[0] == 0 else 1/math.cos((E[5]-E[4])/2); tmid[e, q] = v[-1]@tm-.5*cm*(V[s.eg[e, 0], q]@t0+V[s.eg[e, 1], q]@t1)
                a, b = s.eg[e]; adj.setdefault(a, []).append((b, e, 1.)); adj.setdefault(b, []).append((a, e, -1.))
            seen = set()
            for a0 in adj:
                if a0 in seen: continue
                seen.add(a0); st = [a0]
                while st:
                    a = st.pop()
                    for b, e, o in adj[a]:
                        if b not in seen: seen.add(b); Th[b] = Th[a]+o*np.array(ed[e]); st.append(b)
        # data numbers (3 a node, 1 an element) from unknowns
        I, J, W = [], [], []; add = lambda i, j, w: (I.append(i), J.append(j), W.append(w)); dom = {}
        for (a, b), (l, r) in zip(s.eg, s.lr):
            for n in (a, b): dom.setdefault(n, set()).update((l, r))
        def body(p):                                                       # control: soft faces read one lattice field of the body
            L, nm = lat(p[None], h, off); return L[0], nm
        for n in range(nn):
            p = s.nd[n]
            if n in own:
                k = own[n]
                if k in s.mot:
                    c = sc.R[k]['c']; m = s.mot[k]; x, y = p[0]-c[0], p[1]-c[1]
                    for j, (f, u, v) in enumerate(((y, 1, 0), (-x, 0, 1), (-(x*x+y*y)/2, -y, x), (1., 0, 0))): add(3*n, m[j], f); add(3*n+1, m[j], u); add(3*n+2, m[j], v)
                for q in range(nQ): add(3*n, s.Q[q], -Th[n, q]); add(3*n+1, s.Q[q], -V[n, q, 0]); add(3*n+2, s.Q[q], -V[n, q, 1])
            elif faces:
                for j in range(3): add(3*n+j, s.new(('n', n, j)), 1.)
            else:
                k = max(dom[n]); L, nm = body(p)
                for a, z in enumerate(nm):
                    c = s.new(('B', k, z)); add(3*n, c, L[a, 0]); add(3*n+1, c, L[a, 2]); add(3*n+2, c, -L[a, 1])
        for e in range(ne):
            if rg[e]:
                k = max(q for q in s.lr[e] if not wet(sc, q)); E = s.el[e]
                if k in s.mot and E[0]: rg_c = sc.R[k]['c']; sg_ = np.sign(E[5]-E[4]); add(3*nn+e, s.mot[k][2], sg_*E[3]*(1-1/math.cos((E[5]-E[4])/2)))
                for q in range(nQ): add(3*nn+e, s.Q[q], -tmid[e, q])
            elif faces: add(3*nn+e, s.new(('b', e)), 1.)
            else:
                E = s.el[e]; k = max(s.lr[e]); cm = 1. if E[0] == 0 else 1/math.cos((E[5]-E[4])/2)
                if E[0] == 0: Xm = (E[1:3]+E[3:5])/2; tm = E[3:5]-E[1:3]; tm = tm/np.hypot(*tm); t0 = t1 = tm
                else: tt = lambda t: np.array([-math.sin(t), math.cos(t)])*np.sign(E[5]-E[4]); t = (E[4]+E[5])/2; Xm = E[1:3]+E[3]*np.array([math.cos(t), math.sin(t)]); tm, t0, t1 = tt(t), tt(E[4]), tt(E[5])
                for p, w, t in ((Xm, 1., tm), (s.nd[s.eg[e, 0]], -.5*cm, t0), (s.nd[s.eg[e, 1]], -.5*cm, t1)):
                    L, nm = body(p)
                    for a, z in enumerate(nm): add(3*nn+e, s.new(('B', k, z)), w*(L[a, 2]*t[0]-L[a, 1]*t[1]))
        s.Ti, s.Tj, s.Tw = I, J, W; s.nd3 = 3*nn+ne; s.rg = np.array(rg)
        el_box = np.array([[min(E[1], E[3]), min(E[2], E[4]), max(E[1], E[3]), max(E[2], E[4])] if E[0] == 0 else [E[1]-E[3], E[2]-E[3], E[1]+E[3], E[2]+E[3]] for E in s.el]); s.box = el_box
    def new(s, key):
        if key not in s.col: s.col[key] = s.n; s.n += 1
        return s.col[key]
    def cols(s, k, X):
        """speed and slopes of all local unknowns at points of one lattice cell in region k: names, (n, m, 6): u, v, ux, uy, vx, vy"""
        sc = s.sc; beam = sc.R[k]['kind'] == 'keep'; lo, hi = X.min(0)-s.D, X.max(0)+s.D; b = s.box; m = ((s.lr[:, 0] == k) | (s.lr[:, 1] == k)) & (b[:, 0] < hi[0]) & (b[:, 2] > lo[0]) & (b[:, 1] < hi[1]) & (b[:, 3] > lo[1]); E = np.nonzero(m)[0]
        sg = np.where(s.lr[E, 0] == k, 1., -1.); a, c = s.eg[E].T if len(E) else (np.zeros(0, int),)*2; D3 = np.stack([3*a, 3*a+1, 3*a+2, 3*c, 3*c+1, 3*c+2, 3*s.nn+E], 1); dof, inv = np.unique(D3, return_inverse=True); inv = inv.reshape(D3.shape)
        L, nm = lat(X, s.h, s.off); el = np.ascontiguousarray(np.c_[s.el[E], np.zeros((len(E), 3))]); pk = np.where((s.lr[E].max(1) > 0)[:, None], np.stack([a, c], 1), -1) if s.pull and beam else np.full((len(E), 2), -1); pn, pi = np.unique(pk, return_inverse=True); pi = pi.reshape(pk.shape)-(1 if len(pn) and pn[0] < 0 else 0); pn = pn[pn >= 0]; pi = np.where(pk < 0, -1, pi)
        Mo, R, Hp = F.sums(X, beam, s.D, el, np.ascontiguousarray(inv.astype(np.int64)), sg, len(dof), F.GX, F.GW, F.GM, s.oc[k], np.ascontiguousarray(pi.astype(np.int64)), len(pn)); O, P, G, Hp = F.close(Mo, R, np.ascontiguousarray(L), beam, s.D, F.K3, F.K1, s.NB, s.SD, Hp)
        if not hasattr(s, 'T'): s.T = sp.csr_matrix((s.Tw, (s.Ti, s.Tj)), (s.nd3, 100000)).tocsr()
        T = s.T[dof]; cu = np.unique(T.indices); T = T[:, cu].toarray() if len(cu) else np.zeros((len(dof), 0)); O = np.einsum('nqrk,qc->ncrk', O, T, optimize=True)
        def curl(J): return np.stack([J[..., 2], -J[..., 1], J[..., 4], J[..., 5], -J[..., 3], -J[..., 4]], -1)
        if beam: out = [curl(O[:, :, 0]), curl(P), curl(G), curl(Hp)]; name = list(cu)+[s.new(('P', k, z)) for z in nm]+[s.new(('G', k, z, r)) for r in range(s.NB+2*s.SD) for z in nm]+[s.new(('H', k, n)) for n in pn]
        else:
            z = np.zeros_like(P[..., 0]); U = np.stack([P[..., 0], z, P[..., 1], P[..., 2], z, z], -1); V_ = np.stack([z, P[..., 0], z, z, P[..., 1], P[..., 2]], -1); out = [np.stack([O[..., 0, 0], O[..., 1, 0], O[..., 0, 1], O[..., 0, 2], O[..., 1, 1], O[..., 1, 2]], -1), U, V_]; name = list(cu)+[s.new(('U', k, z)) for z in nm]+[s.new(('V', k, z)) for z in nm]
        if s.Q:
            q = np.zeros((len(X), len(s.Q), 6))
            for i, (v, g) in enumerate(s.V(X)): q[:, i, :2] = v; q[:, i, 2:] = g
            if not beam:                                                    # the filled part starts from the total speed of the face
                qf = s.netfill(k, X, E, sg)
                q = qf
            out.append(q); name += s.Q
        A = np.concatenate(out, 1); un, ix = np.unique(name, return_inverse=True)
        if len(un) < len(name): B = np.zeros((A.shape[0], len(un), 6)); np.add.at(B, (slice(None), ix), A); return un, B
        o = np.argsort(name); return np.array(name)[o], A[:, o]
    def netfill(s, k, X, E, sg):
        """in a material that may change volume the speed of the net flow on its faces is filled by the same average (it is a plain function of the place: taken whole, no average needed inside)"""
        q = np.zeros((len(X), len(s.Q), 6))
        for i, (v, g) in enumerate(s.V(X)): q[:, i, :2] = v; q[:, i, 2:] = g
        return q
    def _put(s, H, ent):
        n = s.n; G = np.zeros((n, n)); m = len(H); G[:m, :m] = H
        for nm, A in ent: G[np.ix_(nm, nm)] += A
        ent.clear(); return G
    def solve(s, X, T, reg, d=4, mu=None, cut=1e-11, extra=None):
        t0 = time.time(); _, x, w, _, _ = ME.points(X, T, d); sc = s.sc; nq = x.shape[1]; P = x.reshape(-1, 2); W = w.ravel(); K = np.repeat(reg, nq); cell = np.floor((P-np.array(s.off))/s.h).astype(int); key = np.lexsort((cell[:, 1], cell[:, 0], K)); lots = []; q = np.c_[K, cell][key]; b = np.r_[0, np.nonzero((np.diff(q, axis=0) != 0).any(1))[0]+1, len(key)]; s.blocks = []
        H = np.zeros((s.n+20000,)*2, dtype=np.float32) if False else {}; ent = []; rhs = {}; Hs = np.zeros((0, 0))
        for a, e in zip(b[:-1], b[1:]):
            for i in range(a, e, 400):
                j = key[i:min(i+400, e)]; k = K[j[0]]; r = sc.R[k]; nm, U = s.cols(k, P[j]); m_ = r['mu'] if mu is None else mu[j]; ww = W[j]; sq = np.sqrt(ww*m_); rows = [np.sqrt(2)*sq[:, None]*U[..., 2], np.sqrt(2)*sq[:, None]*U[..., 5], sq[:, None]*(U[..., 3]+U[..., 4])]
                if r['kind'] == 'swell': rows.append(np.sqrt(ww*r['K'])[:, None]*(U[..., 2]+U[..., 5]))
                if r['al']: rows += [np.sqrt(ww*r['al'])[:, None]*U[..., 0], np.sqrt(ww*r['al'])[:, None]*U[..., 1]]
                A = np.concatenate(rows); ent.append((nm, A.T@A)); l = (ww*r['f'][0])@U[..., 0]+(ww*r['f'][1])@U[..., 1]
                if r['kind'] == 'swell': p = np.full(len(j), r['p']) if r['pf'] is None else r['pf'](P[j]); l = l+(ww*p)@(U[..., 2]+U[..., 5])
                rhs.setdefault('l', []).append((nm, l))
                if len(ent) >= 200: Hs = s._put(Hs, ent)
                s.blocks.append((j, k))
        H = s._put(Hs, ent); n = s.n; f = np.zeros(n)
        for nm, l in rhs['l']: f[nm] += l
        for k, m in s.mot.items(): f[m[:3]] += np.array(sc.R[k]['F'])
        ent.clear(); d_ = np.sqrt(np.diag(H)); keep = d_ > 1e-12*d_.max(); 
        for k, m in s.mot.items():
            if sc.R[k]['held']: keep[m[:3]] = False
        ix = np.nonzero(keep)[0]; A = H[np.ix_(ix, ix)]/d_[ix]/d_[ix][:, None]; ev, Z = np.linalg.eigh(A); a = Z.T@(f[ix]/d_[ix]); g = ev > cut*ev[-1]; g2 = ev > 1e-10*ev[-1]; y = np.zeros(n); y[ix] = Z[:, g]@(a[g]/ev[g])/d_[ix]; s.y = y; s.H = H; s.f = f
        u = np.zeros((len(P), 2)); gr = np.zeros(len(P))
        for j, k in s.blocks:
            nm, U = s.cols(k, P[j]); z = np.einsum('nmk,m->nk', U, y[nm]); u[j] = z[:, :2]; gr[j] = np.sqrt(2*z[:, 2]**2+2*z[:, 5]**2+(z[:, 3]+z[:, 4])**2)
        s.blocks = []; return dict(P=float(f@y), P2=float((a[g2]**2/ev[g2]).sum()), u=u.reshape(-1, nq, 2), n=len(ix), drop=int((~g).sum()), cond=float(ev[-1]/max(ev[0], 1e-300)), rig={k: y[m[:3]] for k, m in s.mot.items()}, g=gr.reshape(-1, nq), t=time.time()-t0, Q=y[s.Q])
