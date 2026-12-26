"""Plane flow on a graded square lattice not fitted to the solids.
u = sum of (weight x 9-node functions, a copy for each connected side) + functions of a cut piece's own + rigid motions lifted.
A solid is one or several convex parts (rid: which rigid body a part belongs to). Cells come from one rule; a cell the rule nearly asks for is
split at part strength v, a flat ramp of the asked size: detail, rows, own functions and joins of its children enter by v, those of the whole cell leave."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from geo import *
import lcore, smoothtie
from pqm import allpoints
from join import parts, whichpart, overlap, clipcell
from lcore import Tree, edgept, q2, whichsolid
flat = lambda x: 0. if x <= 1e-3 else 1. if x >= 1 else float(1/(1+np.exp(np.clip(1/x-1/(1-x), -700, 700))))
BETA = .7; REACH = .5; CT = .1; RAMP = 1.25; VMIN = 1e-7; TIE = 1; IMP = 1; LOT = 150000; REF = 10; GD = 0.; MD = 0.; LP = 0; SMOOTH = 0; OWN = 1; ELL = 0; ROWS = 'all'; FULL = 0

class Src:
    """a place that asks for cells of size s: a body, or a point"""
    def __init__(k, s, body=None, p=None): k.s = s; k.b = body; k.p = p
    def d(k, X):
        if k.p is not None: D = X-k.p; r = np.maximum(np.hypot(*D.T), 1e-12); return r, D/r[:, None]
        b = k.b
        if isinstance(b, Disc): D = X-b.c; r = np.maximum(np.hypot(*D.T), 1e-12); q = np.maximum(r-b.a, 0); return q, np.where(q > 0, 1, 0)[:, None]*D/r[:, None]
        best = np.full(len(X), np.inf); g = np.zeros((len(X), 2)); ins = np.all([(X-V)@N < 0 for V, N in zip(b.V, b.N)], 0)
        for P, T, L in zip(b.V, b.T, b.L):
            u = np.clip((X-P)@T, 0, L); D = X-P-u[:, None]*T; r = np.hypot(*D.T); m = r < best; best[m] = r[m]; g[m] = D[m]/np.maximum(r[m], 1e-300)[:, None]
        best[ins] = 0; g[ins] = 0; return best, g
def sizefun(src, h):
    """l = 1/(1/h + sum 1/(s + beta d)): a function of the pose only"""
    def S(X):
        v = np.full(len(X), 1/h); g = np.zeros((len(X), 2))
        for k in src: d, n = k.d(X); q = k.s+BETA*d; v += 1/q; g += (BETA/q**2)[:, None]*n
        return 1/v, g/(v**2)[:, None]
    return S
def ival(P, d, s, b):
    """part of a side inside a convex body (or inside the container's fluid)"""
    if isinstance(b, Disc):
        D = P-b.c; B = D@d; q = B*B-(D@D-b.a**2)
        if q <= 0: return None
        lo, hi = -B-np.sqrt(q), -B+np.sqrt(q)
    else:
        lo, hi = -np.inf, np.inf
        for V, N in zip(b.V, b.N*(-1 if b.outer else 1)):
            h = (V-P)@N; c = d@N
            if abs(c) < 1e-15:
                if h < 0: return None
            elif c > 0: hi = min(hi, h/c)
            else: lo = max(lo, h/c)
    lo, hi = max(lo, 0), min(hi, s)
    return (lo, hi) if hi > lo else None
SIDES = (((0, 0), (1, 0)), ((1, 0), (0, 1)), ((1, 1), (-1, 0)), ((0, 1), (0, -1)))
def merge(iv, s):
    iv = sorted(iv); m = [list(iv[0])]
    for q in iv[1:]:
        if q[0] <= m[-1][1]+1e-13*s: m[-1][1] = max(m[-1][1], q[1])
        else: m.append(list(q))
    if len(m) > 1 and m[0][0] <= 1e-13*s and m[-1][1] >= 4*s*(1-1e-14): m[0][0] = m[-1][0]-4*s; m.pop()
    return m

def foot(B, X):
    if isinstance(B, Disc): D = X-B.c; return B.c+B.a*D/np.maximum(np.hypot(*D.T), 1e-300)[:, None]
    best = np.full(len(X), np.inf); F = X.copy()
    for V, T, L in zip(B.V, B.T, B.L): Y = V+np.clip((X-V)@T, 0, L)[:, None]*T; r = np.hypot(*(X-Y).T); m = r < best; best[m] = r[m]; F[m] = Y[m]
    return F
class Space:
    flat = staticmethod(flat)
    def __init__(s, src, bodies, rat, o, n, h=1., old=None, mu=1., rho=0., ng=9, ramp=None, dt=None):
        s.dt = dt
        s.bodies = bodies; s.src = src; s.mu, s.rho = mu, rho; s.nb = len(bodies); om = RAMP if ramp is None else ramp
        s.tree = t = Tree(o, n, h, lambda X, H: rat(X, H) > 1/om); s.ell = sizefun(src, h) if not ELL else (lambda X: (np.full(len(X), ELL*h), np.zeros((len(X), 2)))); s.rigid()
        s.cutgeo(); ob = old.bodies if old else (); ot = old.tree if old and old.tree.L != t.L else None; s.corners = rat.corners(); oc = old.corners*np.array([1, 1, 5.]) if old else None
        t0 = Tree(o, n, h, lambda X, H: rat(X, H) > 1) if om > 1 else t; s.ramp(t0, rat, om)
        pts = allpoints(t, bodies, ob, ot, ng, corners=s.corners, oldcorners=oc); s.setpts(pts); s.links(); s.moments(); s.ownset()
        c = None
        if s.P: c = s.co = Space.__new__(Space); s.coarse(c, t0)
        s.bx += [dict(b, pen=min(b['pen']/max(1-s.v0[c.leaf[b['p']]], 1e-9), 1e7), set=np.where(np.isin(s.p0, b['set']) & s.has)[0]) for b in (c.bx if c else [])]
        cut = [Poly(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*2*b['a']+b['c'], t=1e3) for b in s.bx]
        pts = allpoints(t, bodies, ob, ot, ng, corners=s.corners, oldcorners=oc, cut=cut); s.setpts(pts); s.dofs()
        if c: c.setpts((s.X, s.W, s.l0[s.a])); s.detail()
    def imp(s, H, bit):
        """what one step sets against a flow over a length H: viscosity plus inertia"""
        return s.mu+(s.rho*H*H/s.dt if s.dt and IMP & bit else 0)
    def rigid(s):
        """parts of one solid (same rid) are one; the moving ones share a motion about its centre, fixed ones have none"""
        k = {}; g = {}; s.rid = np.full(s.nb, -1); s.grp = np.zeros(s.nb, int); s.cen = []
        for b, B in enumerate(s.bodies):
            q = getattr(B, 'rid', None); q = ('one', b) if q is None else q; s.grp[b] = g.setdefault(q, len(g))
            if B.outer or getattr(B, 'fixed', False): continue
            if q not in k: k[q] = len(k); s.cen.append(np.array(getattr(B, 'cen', B.c), float))
            s.rid[b] = k[q]
        s.nm = 3*len(k)
    def ramp(s, t0, rat, om):
        """leaves of the plain rule's tree that are split at part strength: strength v of each; the plain leaf of every leaf"""
        t = s.tree; s.t0 = t0; s.l0 = t0.find(t.X+t.H[:, None]/2); s.v0 = np.ones(len(t0.L)); m = np.array([c not in t.id for c in t0.L], bool)
        s.P = {}; s.vl = np.ones(len(t.L))
        if not m.any(): return
        w = np.where(m)[0]; q = rat(t0.X[w], t0.H[w]); s.v0[w] = [max(flat((z-1/om)/(1-1/om)), VMIN) for z in q]; s.vl = np.where(m[s.l0], s.v0[s.l0], 1.); s.P = {int(i): np.where(s.l0 == i)[0] for i in w}
        s.odd = sum(len(c) != 4 for c in s.P.values())
    def coarse(s, c, t0):
        """pieces, joins and own functions of the plain rule's tree, for the leaves of part strength"""
        c.bodies = s.bodies; c.nb = s.nb; c.src = s.src; c.mu = s.mu; c.rho = s.rho; c.tree = t0; c.ell = s.ell; c.nm = s.nm; c.P = {}; c.vl = np.ones(len(t0.L)); c.rid = s.rid; c.grp = s.grp
        c.cutgeo(); c.setpts((s.X, s.W, s.l0[s.a])); c.links(); c.moments(); c.ownset(s.P)
        s.p0 = np.full(s.npc, -1); s.p0[s.pc] = c.pc
    # ---- geometry
    def cutgeo(s):
        t = s.tree; n = len(t.L); ce = t.X+t.H[:, None]/2; s.arc = {}; s.sect = {}; s.joint = {}; nb_ = {}
        for ib, b in enumerate(s.bodies):
            if isinstance(b, Disc) or b.outer: near = np.abs(b.dist(ce)) < .8*t.H
            else: near = b.dist(ce) < .8*t.H; near |= np.all([(ce-V)@N < 0 for V, N in zip(b.V, b.N)], 0)
            for i in np.where(near)[0]:
                nb_.setdefault(i, []).append(ib)
                x0, h = t.X[i], t.H[i]; iv = []
                for e, (p, d) in enumerate(SIDES):
                    r = ival(x0+h*np.array(p), np.array(d, float), h, b)
                    if b.outer:
                        r = r or (0, 0)
                        if r[0] > 0: iv.append((e*h, e*h+r[0]))
                        if r[1] < h: iv.append((e*h+r[1], (e+1)*h))
                    elif r: iv.append((e*h+r[0], e*h+r[1]))
                if not iv: continue
                m = merge(iv, h); s.arc.setdefault(i, []).append((ib, m))
                if len(m) > 1 and not b.outer: s.sect.setdefault(i, []).append((ib, m))
        for i, bs in nb_.items():
            if len(bs) < 2: continue
            Q = [clipcell(s.bodies[b], t.X[i], t.H[i]) for b in bs]
            if any((s.grp[bs[x]] == s.grp[bs[y]] and Q[x] and Q[y]) or overlap(Q[x], Q[y], t.H[i]) for x in range(len(bs)) for y in range(x)): s.joint[i] = parts([s.bodies[b] for b in bs], t.X[i], t.H[i])
        s.wet = {}; s.lab = {}; s.cnt = np.ones(n, int)
        for i, per in s.arc.items():
            h = t.H[i]; iv = [(a, b) if a >= 0 else None for _, m in per for a, b in m]; L = []
            for _, m in per:
                for a, b in m: L += [(a, b)] if a >= 0 else [(a+4*h, 4*h), (0, b)]
            m = merge(L, h); w = [(m[k][1], m[k+1][0] if k+1 < len(m) else m[0][0]+4*h) for k in range(len(m))]
            w = [q for q in w if q[1]-q[0] > 1e-13*h]; out = []; lb = {}
            for q in w: k = s.key(i, np.array([.5*(q[0]+q[1])]))[0]; out.append((lb.setdefault(k, len(lb)), *q))
            if i in s.joint:
                for z in np.unique(s.joint[i][1]): lb.setdefault((int(z),), len(lb))
            s.wet[i] = out; s.lab[i] = lb; s.cnt[i] = max(len(lb), 1)
        s.off = np.concatenate([[0], np.cumsum(s.cnt)]); s.npc = s.off[-1]; s.leaf = np.repeat(np.arange(n), s.cnt)
    def key(s, i, z):
        """which side of every body that cuts the leaf through, for places on the leaf's rim"""
        h = s.tree.H[i]; K = [()]*len(z)
        if i in s.joint: return [(int(q),) for q in whichpart(s.joint[i], np.array([edgept(s.tree.X[i], h, x % (4*h)) for x in z]))]
        for ib, m in s.sect.get(i, []):
            for a in range(len(z)):
                for k in range(len(m)):
                    lo = m[k][1]; hi = m[k+1][0] if k+1 < len(m) else m[0][0]+4*h
                    if (z[a]-lo) % (4*h) <= hi-lo: K[a] = K[a]+((ib, k),); break
        return K
    def piece(s, X, a):
        """piece number of fluid points"""
        k = np.zeros(len(X), int); t = s.tree
        if s.sect or s.joint:
            o = np.argsort(a, kind='stable'); lo = np.searchsorted(a[o], np.arange(len(t.L)+1))
            for i, J in s.joint.items():
                idx = o[lo[i]:lo[i+1]]
                if len(idx): u, inv = np.unique(whichpart(J, X[idx]), return_inverse=True); k[idx] = np.array([s.lab[i].get((int(q),), 0) for q in u])[inv.ravel()]
            for i, per in s.sect.items():
                if i in s.joint: continue
                idx = o[lo[i]:lo[i+1]]
                if not len(idx): continue
                x0, h = t.X[i], t.H[i]; code = np.zeros((len(idx), len(per)), int)
                for j, (ib, m) in enumerate(per):
                    mid = np.array([np.mean([edgept(x0, h, q[0] % (4*h)), edgept(x0, h, q[1] % (4*h))], 0) for q in m]).mean(0); D = X[idx]-mid
                    with np.errstate(divide='ignore', invalid='ignore'):
                        tx = np.where(D[:, 0] > 0, (x0[0]+h-mid[0])/D[:, 0], np.where(D[:, 0] < 0, (x0[0]-mid[0])/D[:, 0], np.inf))
                        ty = np.where(D[:, 1] > 0, (x0[1]+h-mid[1])/D[:, 1], np.where(D[:, 1] < 0, (x0[1]-mid[1])/D[:, 1], np.inf))
                    P = mid+np.minimum(tx, ty)[:, None]*D-x0
                    ed = np.where(ty < tx, np.where(D[:, 1] > 0, 3*h-P[:, 0], P[:, 0]), np.where(D[:, 0] > 0, h+P[:, 1], 4*h-P[:, 1]))
                    for q in range(len(m)):
                        a0 = m[q][1]; b0 = m[q+1][0] if q+1 < len(m) else m[0][0]+4*h; code[(ed-a0) % (4*h) <= b0-a0, j] = q
                u, inv = np.unique(code, axis=0, return_inverse=True); inv = inv.ravel()
                for r, row in enumerate(u):
                    kk = tuple((per[j][0], int(row[j])) for j in range(len(per))); k[idx[inv == r]] = s.lab[i].get(kk, 0)
        return s.off[a]+k
    def setpts(s, pts):
        s.X, s.W, s.a = pts; s.pc = s.piece(s.X, s.a); s.area = np.bincount(s.pc, s.W, s.npc); s.has = s.area > 0
    def segs(s, i):
        h = s.tree.H[i]; x = s.tree.X[i]; r = []
        for k, a, b in (s.wet[i] if i in s.wet else [(0, 0., 4*h)]):
            for e in range(8):
                lo, hi = max(a, e*h), min(b, (e+1)*h)
                if hi-lo <= 1e-13*h: continue
                p, q = lo-e*h, hi-e*h; f = e % 4; g = s.off[i]+k
                r.append((g, 0, x[1], x[0]+p, x[0]+q) if f == 0 else (g, 1, x[0]+h, x[1]+p, x[1]+q) if f == 1 else (g, 0, x[1]+h, x[0]+h-q, x[0]+h-p) if f == 2 else (g, 1, x[0], x[1]+h-q, x[1]+h-p))
        return r
    def links(s):
        """wet sides shared by pieces of neighbour leaves; connected regions of the fluid"""
        t = s.tree; inc = {}; s.lk = {}; s.nbr = {}
        for i in range(len(t.L)):
            for m in t.ln[i]: inc.setdefault(m, []).append(i)
        cn = {}
        for S in inc.values():
            for x in range(len(S)):
                for y in range(x): k = (S[y], S[x]); cn[k] = cn.get(k, 0)+1
        sg = {}
        for (i, j), c in cn.items():
            if c < 2: continue
            for k in (i, j):
                if k not in sg: sg[k] = s.segs(k)
            tol = 1e-9*min(t.H[i], t.H[j])
            for g, f, z, a, b in sg[i]:
                for g2, f2, z2, a2, b2 in sg[j]:
                    if f == f2 and abs(z-z2) < tol and min(b, b2)-max(a, a2) > 1e-13*tol*1e9 and s.has[g] and s.has[g2]:
                        q = (f, z, max(a, a2), min(b, b2)); s.lk.setdefault((i, j), []).append((g, g2)); s.nbr.setdefault(g, []).append((g2, q)); s.nbr.setdefault(g2, []).append((g, q))
        I = [g for v in s.lk.values() for g, _ in v]; J = [g for v in s.lk.values() for _, g in v]
        s.nreg, s.reg = sp.csgraph.connected_components(sp.csr_matrix((np.ones(len(I)), (I, J)), (s.npc, s.npc)), directed=False)
        T = np.zeros((s.nreg, s.nb), bool); C, E = pack(s.bodies)
        for b, B in enumerate(s.bodies):
            if isinstance(B, Disc): z = np.arange(240)*2*np.pi/240; P = B.c+(B.a+(-1 if B.outer else 1)*1e-7)*np.stack([np.cos(z), np.sin(z)], 1)
            else: P = np.concatenate([V+T_*L*(np.arange(80)[:, None]+.5)/80+1e-7*N for e, (V, T_, L, N) in enumerate(zip(B.V, B.T, B.L, B.N)) if e not in getattr(B, 'open', ())])
            P = P[whichsolid(P, C, E) < 0]
            if len(P): T[s.reg[s.piece(P, t.find(P))], b] = True
        for q in range(s.grp.max()+1): m = s.grp == q; T[:, m] |= T[:, m].any(1)[:, None]      # a rigid body bounds a region as one
        s.touch = T; s.vent = set()
        for B in s.bodies:                                              # regions with an open end: their pressure needs no constant taken out
            for e in getattr(B, 'open', ()): V, T_, L, N = B.V[e], B.T[e], B.L[e], B.N[e]; P = V+T_*L*(np.arange(80)[:, None]+.5)/80+1e-7*N; P = P[whichsolid(P, C, E) < 0]; s.vent |= set(s.reg[s.piece(P, t.find(P))].tolist()) if len(P) else set()
    def past(s, Q, leaves):
        """way of points Q to the given leaves, and the size of the largest; a leaf of part strength counts as part itself, part its whole cell"""
        t = s.tree; D = []; Hs = []; G = {}
        box = lambda X, H: np.hypot(*np.maximum(np.maximum(X-Q, Q-X-H), 0).T)
        for i in leaves: G.setdefault(int(s.l0[i]) if s.vl[i] < 1 else -1-int(i), []).append(i)
        for k, g in G.items():
            d = np.min([box(t.X[i], t.H[i]) for i in g], 0); H = t.H[g].max()
            if k >= 0: v = s.v0[k]; d = v*d+(1-v)*box(s.t0.X[k], s.t0.H[k]); H = v*H+(1-v)*s.t0.H[k]
            D.append(d); Hs.append(H)
        return np.min(D, 0), max(Hs)
    def tau(s, cA, cB, leaves):
        """strength of a cut between two places: how far the solid between them reaches past the given leaves, on its shorter side, in cells"""
        if SMOOTH:
            v = smoothtie.tau(s, cA, cB, leaves, ival, REACH, 1e-6*min(CT, 1), whichsolid)
            if v is not None: return v
        t = s.tree; Z = cA+(cB-cA)*np.linspace(0, 1, 41)[:, None]; best = None
        for b, B in enumerate(s.bodies):
            if B.outer: continue
            if isinstance(B, Disc): d = (np.hypot(*(Z-B.c).T)-B.a).min()
            else: d = np.max([(Z-V)@N for V, N in zip(B.V, B.N)], 0).min()
            if best is None or d < best[0]: best = (d, b)
        b = best[1]; B = s.bodies[b]
        if not hasattr(s, 'rim'): s.rim = {}
        if b not in s.rim:
            if isinstance(B, Disc): z = np.arange(360)*2*np.pi/360; P = B.c+B.a*np.stack([np.cos(z), np.sin(z)], 1)
            else: P = np.concatenate([V+T*L*np.arange(40)[:, None]/40 for V, T, L in zip(B.V, B.T, B.L)])
            oth = [q for k, q in enumerate(s.bodies) if s.grp[k] != s.grp[b]]; F = [P]                # nearest places to the others' corners and centres
            for q in oth:
                if not q.outer: F.append(foot(B, q.V if isinstance(q, Poly) else q.c[None]))
            P = np.concatenate(F); C, E = pack(oth); sl_ = whichsolid(P, C, E) >= 0; s.rim[b] = P, np.where(sl_, 0, np.min([q.dist(P) for q in oth], 0) if oth else np.inf)
        P, gp = s.rim[b]; n = cB-cA; d, H = s.past(P, leaves)
        # the middle of the solid between the two places
        inb = d <= 0; mid = P[inb].mean(0) if inb.any() else (cA+cB)/2
        side = n[0]*(P[:, 1]-mid[1])-n[1]*(P[:, 0]-mid[0]) > 0; r = []
        for m in (side, ~side):                                  # strength of the join on each side: past the leaf, in series with the narrowest place on the way round
            if not m.any(): continue
            v = max(flat(d[m].max()/H/REACH), 1e-6*min(CT, 1)); q = max(gp[m].min(), 0)/H/REACH
            r.append(0. if q <= 0 or v >= 1 else 1/(1/(1/v-1)+max(1-q, 0)/q**3))
        return 1/(1+max(r, default=0.))
    def moments(s):
        A = np.where(s.has, s.area, 1); b = lambda v: np.bincount(s.pc, s.W*v, s.npc)/A
        s.cx = np.stack([b(s.X[:, 0]), b(s.X[:, 1])], 1); s.sd = np.sqrt(np.stack([b((s.X[:, i]-s.cx[s.pc, i])**2) for i in (0, 1)], 1))
    def ownset(s, only=None):
        s.bx = []; t = s.tree; w = s.weight(s.X, s.pc)[0]; wm = np.bincount(s.pc, s.W*w, s.npc)/np.where(s.has, s.area, 1); jobs = []; s.tl = {}
        for i in (range(len(t.L)) if only is None else only):
            q = [p for p in range(s.off[i], s.off[i+1]) if s.has[p]]
            if not q: continue
            if len(q) == 1 or not TIE: jobs += [([p], 1.) for p in q]
            else:
                for x in q:
                    for y in q:
                        if x < y: s.tl[x, y] = s.tl[y, x] = s.tau(s.cx[x], s.cx[y], [i]) if s.reg[x] == s.reg[y] else 1.
                jobs += [([p], min(s.tl[p, r] for r in q if r != p)) for p in q]
                q.sort(key=lambda p: -s.area[p]); jobs.append((q, 1-min(s.tl[q[0], r] for r in q[1:])))
        for q0, v in (jobs if OWN else []):
            p = q0[0]; i = s.leaf[p]; H = t.H[i]; ar = s.area[q0]; tot = ar.sum(); dry = 1-tot/H**2
            if dry < 1e-12: continue
            c = (ar[:, None]*s.cx[q0]).sum(0)/tot; a = np.sqrt(3*(ar[:, None]*(s.sd[q0]**2+(s.cx[q0]-c)**2)).sum(0)/tot); wmp = (ar*wm[q0]).sum()/tot; lo, hi = c-2*a, c+2*a
            m = np.all((t.X < hi) & (t.X+t.H[:, None] > lo), 1); seen = np.where(m[s.leaf] & s.has & (s.reg == s.reg[p]))[0]
            s.bx.append(dict(p=p, a=a, c=c, set=seen, w=wmp, pen=min((1/(dry+1e-9)-1)/max(v*s.vl[i], 1e-9), 1e7)))
    def dofs(s):
        t = s.tree; n = len(t.L); supp = {}; comb = []
        for i in range(n):
            r = [t.hang.get(m, [(m, 1.)]) for m in t.ln[i]]; comb.append(r)
            for z in r:
                for m, _ in z: supp.setdefault(m, set()).add(i)
        nd = 0; own = {}; s.node = {}; s.tn = []; s.tk = []; K = t.K; K0 = s.t0.K; n0 = {(x << (K-K0), y << (K-K0)) for x, y in s.t0.nid}; pos = {m: p for p, m in t.nid.items()}
        for m, S in supp.items():
            pcs = [p for i in S for p in range(s.off[i], s.off[i+1]) if s.has[p]]
            if not pcs: continue
            if any(i in s.arc for i in S):
                par = {p: p for p in pcs}
                def root(p):
                    while par[p] != p: p = par[p]
                    return p
                S = sorted(S)
                for y in range(len(S)):
                    for x in range(y):
                        for p, q in s.lk.get((S[x], S[y]), []): par[root(p)] = root(q)
                num = {}
                for p in pcs:
                    r = root(p)
                    if r not in num: num[r] = nd; nd += 1
                    own[m, p] = num[r]
                s.node[m] = list(num.values()); rt = list(num)
                if TIE and len(rt) > 1:
                    ce = {r: np.average(s.cx[[p for p in pcs if root(p) == r]], axis=0, weights=s.area[[p for p in pcs if root(p) == r]]) for r in rt}
                    old = pos[m] in n0; V = 1. if old else min(s.vl[i] for i in S)        # a node the whole cell does not have: its joins come by v
                    for x in range(len(rt)):
                        for y in range(x): v = s.tau(ce[rt[x]], ce[rt[y]], S) if s.reg[rt[x]] == s.reg[rt[y]] else 1.; s.tn.append((num[rt[x]], num[rt[y]], V*(1/v-1)*s.imp(max(t.H[i] for i in S), 2))); s.tk.append((pos[m][0]/2**K, pos[m][1]/2**K, V*(1/v-1)))
            else:
                for p in pcs: own[m, p] = nd
                s.node[m] = [nd]; nd += 1
        I, J, V = [], [], []
        for p in np.where(s.has)[0]:
            for q in range(9):
                for m, c in comb[s.leaf[p]][q]: I.append(9*p+q); J.append(own[m, p]); V.append(c)
        s.nd = nd; s.ns = nd+3*len(s.bx); s.N = 2*s.ns+s.nm; s.T = sp.csr_matrix((V, (I, J)), (9*s.npc, nd)); s.own_ = own
    def detail(s):
        """what the four quarters of a leaf of part strength hold beyond the whole leaf's 9 functions, a term for each piece of the whole leaf"""
        t = s.tree; I, J, V = [], [], []; n = 0; s.mem = {}
        for i, ch in s.P.items():
            m = {}
            for r in ch:
                for p in range(s.off[r], s.off[r+1]):
                    if s.has[p]: m.setdefault(int(s.p0[p]), []).append(p)
            z = (1/s.v0[i]-1)*s.imp(s.t0.H[i], 4)
            for g, ps in m.items():
                s.mem[g] = ps; H = s.t0.H[i]; y = np.concatenate([(t.X[s.leaf[p]]-s.t0.X[i])/H+t.H[s.leaf[p]]/H*np.array([[.5*(q % 3), .5*(q//3)] for q in range(9)]) for p in ps])
                fx, fy = q2(y[:, 0])[0], q2(y[:, 1])[0]; N = (fy[:, :, None]*fx[:, None, :]).reshape(-1, 9); U, S, _ = np.linalg.svd(N, full_matrices=False); s.rk = getattr(s, 'rk', 0)+int((S > 1e-9).sum()); U = U[:, S > 1e-9]; R = z*(np.eye(len(N))-U@U.T); ids = np.concatenate([9*p+np.arange(9) for p in ps])
                I.append(np.repeat(ids, len(ids))); J.append(np.tile(ids, len(ids))); V.append(R.ravel())
        s.Dt = s.T.T@sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (9*s.npc,)*2)@s.T if I else None
    # ---- functions
    def weight(s, X, pc):
        l, gl = s.ell(X); T = s.touch[s.reg[pc]]; ph = []
        for b, B in enumerate(s.bodies): m = T[:, b]; p = np.zeros(len(X)); g = np.zeros((len(X), 2)); p[m], g[m] = B.phi(X[m]); ph.append((p*m, g*m[:, None]))
        P = sum(p for p, _ in ph); bad = np.where(~((P > 0) & (P < 1e13)) & T.any(1))[0]        # a point on a wall to round-off: the wall's own limit
        if len(bad):
            top = np.argmax(np.abs([np.nan_to_num(p[bad], nan=0., posinf=1e300, neginf=-1e300) for p, _ in ph]), 0)
            for b, (p, g) in enumerate(ph): p[bad] = np.where(top == b, 1e13, 0.); g[bad] = 0
            P[bad] = 1e13
        G = sum(g for _, g in ph); w = 1/(1+l*P); return w, -(w*w)[:, None]*(P[:, None]*gl+l[:, None]*G), ph, P, G, l, gl
    def funcs(s, X, a, pc):
        """sparse values and slopes of the scalar functions, and the lifts"""
        w, gw, ph, P, G, l, gl = s.weight(X, pc); n = len(X); H = s.tree.H[a]; z = (X-s.tree.X[a])/H[:, None]; (fx, dx), (fy, dy) = q2(z[:, 0]), q2(z[:, 1])
        N = (fy[:, :, None]*fx[:, None, :]).reshape(-1, 9); Nx = (fy[:, :, None]*dx[:, None, :]).reshape(-1, 9)/H[:, None]; Ny = (dy[:, :, None]*fx[:, None, :]).reshape(-1, 9)/H[:, None]
        J = (9*pc[:, None]+np.arange(9)).ravel(); ip = np.arange(n+1)*9
        mk = lambda A: sp.csr_matrix((A.ravel(), J, ip), (n, 9*s.npc))@s.T
        F = [mk(N*w[:, None]), mk(Nx*w[:, None]+N*gw[:, :1]), mk(Ny*w[:, None]+N*gw[:, 1:])]
        if LP: s.gr = mk(Nx), mk(Ny); s.g0 = mk(N)                                   # slopes of the plain functions: a potential
        if s.bx:
            o = np.argsort(pc, kind='stable'); lo = np.searchsorted(pc[o], np.arange(s.npc+1)); I, Jo, V = [], [], [[], [], []]
            for k, b in enumerate(s.bx):
                idx = np.concatenate([o[lo[p]:lo[p+1]] for p in b['set']]); y = (X[idx]-b['c'])/b['a']; m = np.all(np.abs(y) < 2, 1); idx = idx[m]; y = y[m]
                if not len(idx): continue
                f = 1-y*y/4; d = -y/2/b['a']; B = f[:, 0]*f[:, 1]; Bx = d[:, 0]*f[:, 1]; By = f[:, 0]*d[:, 1]; wi = w[idx]; q = wi/(wi+b['w']); gq = (b['w']/(wi+b['w'])**2)[:, None]*gw[idx]
                for e in range(3):
                    r = 1. if e == 0 else y[:, e-1]; v = B*r; vx = Bx*r+(B/b['a'][0] if e == 1 else 0); vy = By*r+(B/b['a'][1] if e == 2 else 0)
                    I.append(idx); Jo.append(np.full(len(idx), 3*k+e)); V[0].append(v*q); V[1].append(vx*q+v*gq[:, 0]); V[2].append(vy*q+v*gq[:, 1])
            if I: I = np.concatenate(I); Jo = np.concatenate(Jo); O = [sp.csr_matrix((np.concatenate(v), (I, Jo)), (n, 3*len(s.bx))) for v in V]
            else: O = [sp.csr_matrix((n, 3*len(s.bx)))]*3
            F = [sp.hstack([f, g], 'csr') for f, g in zip(F, O)]
        L = np.zeros((n, 2, s.nm)); dL = np.zeros((n, 4, s.nm))
        for q in range(s.nm//3):
            z = [ph[b] for b in np.where(s.rid == q)[0]]; p = sum(a for a, _ in z); g = sum(a for _, a in z); k = 3*q
            sh = l*p*w; gs = (p*w)[:, None]*gl+(l*w)[:, None]*g+(l*p)[:, None]*gw; y = X-s.cen[q]
            L[:, 0, k] = sh; dL[:, 0, k], dL[:, 1, k] = gs.T; L[:, 1, k+1] = sh; dL[:, 2, k+1], dL[:, 3, k+1] = gs.T
            L[:, 0, k+2] = -sh*y[:, 1]; dL[:, 0, k+2] = -gs[:, 0]*y[:, 1]; dL[:, 1, k+2] = -gs[:, 1]*y[:, 1]-sh
            L[:, 1, k+2] = sh*y[:, 0]; dL[:, 2, k+2] = gs[:, 0]*y[:, 0]+sh; dL[:, 3, k+2] = gs[:, 1]*y[:, 0]
        return F, L, dL
    def matrices(s):
        """strain energy, rows, mass, on all unknowns (x, y, motions)"""
        W = s.W; k = s.nm; n = len(W); rp = s.pc; H = s.tree.H[s.a]; ar = np.bincount(rp, W, s.npc); a1 = np.where(ar > 0, ar, 1)
        cx = np.stack([np.bincount(rp, W*s.X[:, i], s.npc)/a1 for i in (0, 1)], 1); Q = np.column_stack([np.ones(n), (s.X-cx[rp])/H[:, None]])
        qn = np.stack([np.bincount(rp, W*Q[:, i]**2, s.npc) for i in range(3)], 1).ravel(); keep = qn > 0; sc = np.where(keep, 1/np.sqrt(np.where(keep, qn, 1)), 0)
        g = s.reg; nr = g.max()+1; A = 0; K = 0; Bf = 0; Vr = 0; s.M = 0; s.Md = 0; s.DV = []; s.G = 0; s.L = 0; s.DP = 0; s.GR = [[], []]; s.alive = 0.; Vs = [[], []]
        for lo in range(0, n, LOT):                                # integration points a lot at a time: nothing of size (points x functions) is held
            q = slice(lo, min(lo+LOT, n)); m = q.stop-q.start; F, L, dL = s.funcs(s.X[q], s.a[q], rp[q]); Z = sp.csr_matrix(F[0].shape); c = sp.csr_matrix; w = W[q]; D = sp.diags(w)
            V0, V1 = sp.hstack([F[0], Z, c(L[:, 0])], 'csr'), sp.hstack([Z, F[0], c(L[:, 1])], 'csr'); exx, uy, vx, eyy = sp.hstack([F[1], Z, c(dL[:, 0])], 'csr'), sp.hstack([F[2], Z, c(dL[:, 1])], 'csr'), sp.hstack([Z, F[1], c(dL[:, 2])], 'csr'), sp.hstack([Z, F[2], c(dL[:, 3])], 'csr')
            e = uy+vx; A = A+s.mu*(2*exx.T@D@exx+2*eyy.T@D@eyy+e.T@D@e); div = exx+eyy
            if GD and s.rho: G_ = GD*(s.rho*H[q]**2/s.dt if s.dt else 0); A = A+div.T@sp.diags(w*G_)@div
            if MD and s.rho: s.Md = s.Md+div.T@sp.diags(w*MD*s.rho*H[q]**2)@div; s.DV.append(div)
            if s.bx: o0 = s.nd; K = K+F[1][:, o0:].T@D@F[1][:, o0:]+F[2][:, o0:].T@D@F[2][:, o0:]
            R = c((((w[:, None]*Q[q]).ravel()*sc[(3*rp[q][:, None]+np.arange(3)).ravel()]), ((3*rp[q][:, None]+np.arange(3)).ravel(), np.repeat(np.arange(m), 3))), (3*s.npc, m)); Bf = Bf+R@div; Vr = Vr+c((w, (g[rp[q]], np.arange(m))), (nr, m))@div
            s.alive += float(((np.diff((abs(V0)+abs(V1)).tocsr().indptr)+3.)**2).sum())
            if s.rho: s.M = s.M+s.rho*(V0.T@D@V0+V1.T@D@V1); Vs[0].append(V0); Vs[1].append(V1)
            if LP and s.rho: g0, g1 = s.gr; s.G = s.G+V0.T@D@g0+V1.T@D@g1; s.L = s.L+g0.T@D@g0+g1.T@D@g1; s.DP = s.DP+s.g0.T@D@div; s.GR[0].append(g0); s.GR[1].append(g1)
        s.V = [sp.vstack(v, 'csr') for v in Vs] if s.rho else None
        if s.bx:                                                   # the own functions' energy grows without bound as the piece fills its cell
            o0 = s.nd; K = K.tocoo(); m = K.row//3 == K.col//3; pen = np.array([b['pen']*s.imp(b['a'].max(), 8) for b in s.bx])
            K = sp.csr_matrix((K.data[m]*pen[K.row[m]//3], (K.row[m]+o0, K.col[m]+o0)), (s.ns, s.ns)); A = A+sp.block_diag([K, K, sp.csr_matrix((k, k))])
        if s.P and s.Dt is not None: R = sp.block_diag([s.Dt, sp.csr_matrix((s.ns-s.nd,)*2)]); A = A+sp.block_diag([R, R, sp.csr_matrix((k, k))])
        tn = [q for q in s.tn if q[2] > 0]
        if tn:
            r = np.arange(len(tn)); J = sp.csr_matrix((np.r_[np.ones(len(tn)), -np.ones(len(tn))], (np.r_[r, r], [q[0] for q in tn]+[q[1] for q in tn])), (len(tn), s.ns)); R = J.T@sp.diags([CT*q[2] for q in tn])@J; A = A+sp.block_diag([R, R, sp.csr_matrix((k, k))])
        s.A = A.tocsr()
        # one pressure constant a region: the net volume of a closed region is no unknown's business; what it asks is reported (vol)
        kp = np.where(ar > 0)[0]; s.volR = Vr.tocsr()[np.unique(g[kp])]
        for q in np.unique(g[kp]):
            if q in s.vent: continue
            z = kp[g[kp] == q]; keep[3*z[np.argmax(np.round(ar[z], 7))]] = False
        idx = np.where(keep)[0]; s.B = Bf.tocsr()[idx]; num = np.full(3*s.npc, -1); num[idx] = np.arange(len(idx)); C = sp.csr_matrix((len(idx),)*2); s.rowp = idx//3
        I, J, V = [], [], []; o = np.argsort(s.pc, kind='stable'); lo = np.searchsorted(s.pc[o], np.arange(s.npc+1)); at = lambda p: o[lo[p]:lo[p+1]]
        def put(ids, P): m = ids >= 0; q = ids[m]; I.append(np.repeat(q, len(q))); J.append(np.tile(q, len(q))); V.append(P[m][:, m].ravel())
        fam = {}
        for pp, ps in (s.mem.items() if s.P else ()):                 # pressures of the quarters beyond 1, x, y of the whole leaf's piece: free as v goes to 0
            v = s.v0[s.co.leaf[pp]]; ix = np.concatenate([at(p) for p in ps]); w = W[ix]; c = (w@s.X[ix])/w.sum(); y = np.column_stack([np.ones(len(ix)), (s.X[ix]-c)/s.t0.H[s.co.leaf[pp]]]); F = np.zeros((len(ix), 3*len(ps))); a = 0
            for q, p in enumerate(ps): b = lo[p+1]-lo[p]; F[a:a+b, 3*q:3*q+3] = sc[3*p:3*p+3]*Q[ix[a:a+b]]; a += b
            G = y.T@(w[:, None]*y); d = np.sqrt(np.maximum(np.diag(G), 1e-300)); s.rk2 = getattr(s, 'rk2', 0)+int(np.linalg.matrix_rank(G/np.outer(d, d), tol=1e-12*np.linalg.norm(G/np.outer(d, d), 2))); Z = np.linalg.pinv(G/np.outer(d, d), rcond=1e-12)@((y/d).T@(w[:, None]*F)); E = F-(y/d)@Z; ids = np.concatenate([num[3*p:3*p+3] for p in ps]); fam[pp] = (c, d, Z, ids)
            put(ids, (1/v-1)*E.T@(w[:, None]*E)/s.imp(s.t0.H[s.co.leaf[pp]], 4))
        nfam = len(I)
        if TIE:                                                         # pressures of two pieces of a leaf: joined while the cut is young
            for (x, y2), v in s.tl.items():
                if x > y2 or v >= 1: continue
                aA, aB = s.area[x], s.area[y2]; ix = np.concatenate([at(x), at(y2)]); wt = W[ix]*np.where(s.pc[ix] == x, aB, aA)/(aA+aB)
                col = np.concatenate([sc[3*p:3*p+3]*np.column_stack([np.ones(len(ix)), (s.X[ix]-cx[p])/H[ix[0]]]) for p in (x, y2)], 1)*np.array([1, 1, 1, -1, -1, -1])
                put(np.r_[num[3*x:3*x+3], num[3*y2:3*y2+3]], s.vl[s.leaf[x]]*CT*(1/v-1)*(col*wt[:, None]).T@col/s.imp(H[ix[0]], 1))
            for (x, y2), v in (s.co.tl.items() if s.P else ()):       # the same for the whole leaf, as far as it still counts
                if x > y2 or v >= 1 or x not in fam or y2 not in fam: continue
                ix = np.concatenate([at(p) for p in s.mem[x]+s.mem[y2]]); aA, aB = s.co.area[x], s.co.area[y2]; wt = W[ix]*np.where(s.co.pc[ix] == x, aB, aA)/(aA+aB); H0 = s.t0.H[s.co.leaf[x]]
                e = [np.column_stack([np.ones(len(ix)), (s.X[ix]-f[0])/H0])/f[1]@f[2] for f in (fam[x], fam[y2])]; col = np.concatenate([e[0], -e[1]], 1)
                put(np.r_[fam[x][3], fam[y2][3]], (1-s.v0[s.co.leaf[x]])*CT*(1/v-1)*(col*wt[:, None]).T@col/s.imp(H0, 1))
        if I: C = C+sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), C.shape)
        if ROWS != 'all':
            e = idx % 3; fr = s.area/s.tree.H[s.leaf]**2
            m = e > 9 if ROWS == 'none' else e == 0 if ROWS == 'mean' else fr[idx//3] > (.1 if ROWS == 'big' else ROWS)
            s.B = s.B[np.where(m)[0]]; C = C.tocsr()[np.where(m)[0]][:, np.where(m)[0]]; idx = idx[m]; I = I[:0]; nfam = 0
        if FULL: C = sp.csr_matrix(C.shape); I = I[:0]; nfam = 0
        s.C = C; s.Ct = sp.csr_matrix(C.shape)
        if len(I) > nfam: s.Ct = sp.csr_matrix((np.concatenate(V[nfam:]), (np.concatenate(I[nfam:]), np.concatenate(J[nfam:]))), C.shape)          # joins alone
        s.rows = idx; s.rsc = sc[idx]; s.free0 = nfam
        return s
    def bodymass(s, mass):
        """mass and moment about its centre of every rigid body"""
        m = np.zeros(s.N); m[2*s.ns:] = np.array([[a, a, b] for a, b in mass]).ravel(); s.mb = m; s.MM = (s.M+s.Md+sp.diags(m)).tocsr(); return s
    def kkt(s, K, free, eps=1e-11):
        B = s.B[:, free]; A = K[free][:, free]; dg = A.diagonal(); d = np.where(dg > 1e-26*dg.max(), 1/np.sqrt(np.maximum(dg, 1e-300)), 0); D = sp.diags(d); m = B.shape[0]
        Z = sp.bmat([[D@A@D+1e-14*sp.eye(len(free)), D@B.T], [B@D, -eps*sp.eye(m)-s.C]], format='csc'); lu = sl.splu(Z); Z = Z+sp.diags(np.r_[np.full(len(free), -1e-14), np.full(m, eps)])       # corrected against the equations themselves, without the small numbers that help the factors
        def f(r, g=None):
            b = np.concatenate([d[:, None]*r, np.zeros((m, r.shape[1])) if g is None else g]); z = lu.solve(b)
            e = b-Z@z; n0 = np.inf
            for _ in range(REF):                                          # correct until it no longer helps
                nr = np.abs(e).max()
                if not nr < .5*n0: break
                n0 = nr; y = z+lu.solve(e); e2 = b-Z@y
                if np.abs(e2).max() < nr: z, e = y, e2
            s.res = float(np.abs(e).max()/max(np.abs(b).max(), 1e-300)); return d[:, None]*z[:len(free)], z[len(free):]
        return f
    def ends(s, ng=9):
        """for every open end: what unit pressure there does to all unknowns = the volume a time that flows in"""
        t = s.tree; g, w = np.polynomial.legendre.leggauss(ng); g, w = (g+1)/2, w/2; E = []
        for B in s.bodies:
            for e in getattr(B, 'open', ()):
                V, T, L, N = B.V[e], B.T[e], B.L[e], B.N[e]; z = [0., L]+[L*2.**-k for k in range(1, 12)]+[L-L*2.**-k for k in range(2, 12)]
                for ax in (0, 1):
                    if abs(T[ax]) > 1e-9:
                        q = [np.arange(t.n+1)*t.h+t.o[ax]]+[t.X[:, ax]]+[b['c'][ax]+k*b['a'][ax:ax+1] for b in s.bx for k in (-2, 2)]; z += list((np.concatenate(q)-V[ax])/T[ax])
                z = np.unique(np.clip(z, 0, L)); z = z[np.r_[True, np.diff(z) > 1e-12]]; d = np.diff(z); x = (z[:-1, None]+d[:, None]*g).ravel(); wt = (d[:, None]*w).ravel()
                X = V+x[:, None]*T+1e-9*N; C, E_ = pack(s.bodies); m = whichsolid(X, C, E_) < 0; X, wt = X[m], wt[m]; a = t.find(X); F, Lf, _ = s.funcs(X, a, s.piece(X, a)); n = N              # N points into the fluid
                E.append(np.r_[n[0]*(F[0].T@wt), n[1]*(F[0].T@wt), (wt[:, None]*(n[0]*Lf[:, 0]+n[1]*Lf[:, 1])).sum(0)])
        return np.array(E).reshape(-1, s.N)
    def resist(s):
        """work matrix of the unit motions and of unit pressure at every open end"""
        n = 2*s.ns; b = s.ends(); m = len(b); f = s.kkt(s.A, np.arange(n)); k = s.nm
        x, p = f(np.hstack([-s.A[:n, n:].toarray(), b[:, :n].T]), np.hstack([-s.B[:, n:].toarray(), np.zeros((s.B.shape[0], m))])); u = np.vstack([x, np.hstack([np.eye(k), np.zeros((k, m))])]); s.u = u; s.p = p
        F = s.A[n:]@u+s.B[:, n:].T@p; F[:, k:] -= b[:, n:].T; return np.vstack([F, b@u])
    def at(s, X, us):
        """fields us (list) at any points; inside a solid its own motion"""
        C, E = pack(s.bodies); w = whichsolid(X, C, E); out = [np.zeros((len(X), 2)) for _ in us]; f = np.where(w < 0)[0]
        if len(f):
            for h in np.split(f, range(LOT, len(f), LOT)):
                a = s.tree.find(X[h]); F, L, _ = s.funcs(X[h], a, s.piece(X[h], a))
                for o, u in zip(out, us): n = s.ns; o[h, 0] = F[0]@u[:n]+L[:, 0]@u[2*n:]; o[h, 1] = F[0]@u[n:2*n]+L[:, 1]@u[2*n:]
        for q in range(s.nm//3):
            m = np.isin(w, np.where(s.rid == q)[0]); y = X[m]-s.cen[q]
            for o, u in zip(out, us): z = u[2*s.ns+3*q:2*s.ns+3*q+3]; o[m] = np.stack([z[0]-z[2]*y[:, 1], z[1]+z[2]*y[:, 0]], 1)
        return out
    def divat(s, X, u):
        """pointwise divergence of the field u at any points; 0 inside solids"""
        C, E = pack(s.bodies); w = whichsolid(X, C, E); o = np.zeros(len(X)); f = np.where(w < 0)[0]
        for h in np.split(f, range(LOT, len(f), LOT)) if len(f) else []:
            a = s.tree.find(X[h]); F, _, d = s.funcs(X[h], a, s.piece(X[h], a)); n = s.ns; o[h] = F[1]@u[:n]+F[2]@u[n:2*n]+(d[:, 0]+d[:, 3])@u[2*n:]
        return o
    def gradat(s, X, z):
        """slope of the potential z at any points; 0 inside solids"""
        C, E = pack(s.bodies); w = whichsolid(X, C, E); o = np.zeros((len(X), 2)); f = np.where(w < 0)[0]
        for h in np.split(f, range(LOT, len(f), LOT)) if len(f) else []:
            a = s.tree.find(X[h]); s.funcs(X[h], a, s.piece(X[h], a)); o[h, 0] = s.gr[0]@z; o[h, 1] = s.gr[1]@z
        return o
    def withpot(s, T):
        """energy form of (velocity, potential) for one step T: density/T |v - grad z|^2 + viscous work; more rows define z: slope of z against slopes = -(divergence of v) against the plain functions,
        so that v - grad z has no source and keeps the normal speed of v at every wall"""
        s.B0 = s.B if s.B.shape[1] == s.N else s.B0; s.C0 = s.C if s.C.shape[0] == s.B0.shape[0] else s.C0; s.B = sp.bmat([[s.B0, None], [s.DP, s.L]], 'csr'); s.C = sp.block_diag([s.C0, sp.csr_matrix((s.nd, s.nd))], 'csr')
        return sp.bmat([[s.MM/T+s.A, -s.rho*s.G/T], [-s.rho*s.G.T/T, s.rho*s.L/T]], 'csr')
    def transport(s, u, dt):
        """norm-keeping transport step on this space; returns the field and the false momentum it made"""
        raise NotImplementedError('transport of the old flow is not part of this form')
