"""Plane flow on a graded square lattice not fitted to the bodies: one code, every part can be turned off alone.
u = sum of (weight x 9-node functions, a copy for each connected side) + functions of a cut piece's own + rigid motions lifted.
cfg: split (a copy and rows for each connected piece), rows ('bit' or 'cell'), touch (weight and lift see only walls that bound the region),
lift ('own' l Phi_b w, or 'share' Phi_b / Phi), l ('H' from the placement size, 'W' outer cell), own (functions of cut pieces), fade (levels by a flat ramp),
trans ('G' transport among the fields that obey the rows, 'R0' without rows), tie (a new cut enters by strength)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from geo import *
import lcore
from pqm import allpoints
from join import parts, whichpart, overlap, clipcell
from lcore import Tree, points, edgept, q2, whichsolid
ALL = dict(split=1, rows='bit', touch=1, lift='own', l='H', own=1, fade=0, trans='G', tie=1)
PRES = dict(split=0, rows='bit', touch=0, lift='share', l='W', own=0, fade=0, trans='R0', tie=0)
flat = lambda x: 0. if x <= 1e-3 else 1. if x >= 1 else float(1/(1+np.exp(np.clip(1/x-1/(1-x), -700, 700))))
BETA = .4; RAMP = .5; REACH = .5; CT = .1; CR = 1.; WIDE = 1.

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
def ratio(src):
    def r(X, H):
        c = X+H[:, None]/2; m = np.zeros(len(X))
        for k in src: d, _ = k.d(c); m = np.maximum(m, H/(k.s+BETA*np.maximum(d-.71*H, 0)))
        return m
    return r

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
    def __init__(s, src, bodies, cfg, o, n, h=1., old=None, mu=1., rho=0., ng=5, nl=None, want=None):
        s.cfg = c = cfg; s.bodies = bodies; s.src = src; s.mu, s.rho = mu, rho; r0 = ratio(src); wd = WIDE if cfg['fade'] else 1.; r = (lambda X, H: wd*r0(X, H)); s.tree = t = Tree(o, n, h, lambda X, H: r(X, H) > 1) if want is None else Tree(o, n, h, want); s.rat = r
        s.ell = sizefun(src, h) if c['l'] == 'H' else (lambda X: (np.full(len(X), float(h)), np.zeros((len(X), 2))))
        s.solids = [b for b in bodies if not b.outer]; s.nm = 3*len(s.solids); s.nb = len(bodies)
        s.cutgeo(); ob = old.bodies if old else (); ot = old.tree if old and old.tree.L != t.L else None
        pts = allpoints(t, bodies, ob, ot, ng, rcap=.1*min(q.s for q in src)); s.setpts(pts); s.links(); s.moments()
        if c['own']:
            s.ownset(); cut = [Poly(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*2*b['a']+b['c'], t=1e3) for b in s.bx]
            pts = allpoints(t, bodies, ob, ot, ng, rcap=.1*min(q.s for q in src), cut=cut); s.setpts(pts)
        else: s.bx = []
        s.dofs(); s.strengths()
    # ---- geometry
    def cutgeo(s):
        t = s.tree; n = len(t.L); ce = t.X+t.H[:, None]/2; s.arc = {}; s.sect = {}; s.ex = {}; s.joint = {}; nb_ = {}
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
                if len(m) > 1 and not b.outer and s.cfg['split']: s.sect.setdefault(i, []).append((ib, m))
        if s.cfg['split']:
            for i, bs in nb_.items():
                if len(bs) < 2: continue
                Q = [clipcell(s.bodies[b], t.X[i], t.H[i]) for b in bs]
                if any(overlap(Q[x], Q[y], t.H[i]) for x in range(len(bs)) for y in range(x)): s.joint[i] = parts([s.bodies[b] for b in bs], t.X[i], t.H[i])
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
        T = np.ones((s.nreg, s.nb), bool)
        if s.cfg['touch']:
            T[:] = False; C, E = pack(s.bodies)
            for b, B in enumerate(s.bodies):
                if isinstance(B, Disc): z = np.arange(240)*2*np.pi/240; P = B.c+(B.a+(-1 if B.outer else 1)*1e-7)*np.stack([np.cos(z), np.sin(z)], 1)
                else: P = np.concatenate([V+T_*L*(np.arange(80)[:, None]+.5)/80+1e-7*N for V, T_, L, N in zip(B.V, B.T, B.L, B.N)])
                P = P[whichsolid(P, C, E) < 0]
                if len(P): T[s.reg[s.piece(P, t.find(P))], b] = True
        s.touch = T
    def tau(s, cA, cB, leaves):
        """strength of a cut between two places: how far the solid between them reaches past the given leaves, on its shorter side, in cells"""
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
            oth = [q for k, q in enumerate(s.bodies) if k != b]; F = [P]                # nearest places to the others' corners and centres
            for q in oth:
                if not q.outer: F.append(foot(B, q.V if isinstance(q, Poly) else q.c[None]))
            P = np.concatenate(F); C, E = pack(oth); sl_ = whichsolid(P, C, E) >= 0; s.rim[b] = P, np.where(sl_, 0, np.min([q.dist(P) for q in oth], 0) if oth else np.inf)
        P, gp = s.rim[b]; n = cB-cA; i = np.array(leaves); H = t.H[i]
        q = np.maximum(np.maximum(t.X[i]-P[:, None], P[:, None]-t.X[i]-H[:, None]), 0); d = np.hypot(q[..., 0], q[..., 1]).min(1)
        # the middle of the solid between the two places
        inb = d <= 0; mid = P[inb].mean(0) if inb.any() else (cA+cB)/2
        side = n[0]*(P[:, 1]-mid[1])-n[1]*(P[:, 0]-mid[0]) > 0; r = []
        for m in (side, ~side):                                  # strength of the join on each side: past the leaf, in series with the narrowest place on the way round
            if not m.any(): continue
            v = max(flat(d[m].max()/H.max()/REACH), 1e-6*min(CT, 1)); q = max(gp[m].min(), 0)/H.max()/REACH
            r.append(0. if q <= 0 or v >= 1 else 1/(1/(1/v-1)+max(1-q, 0)/q**3))
        return 1/(1+max(r, default=0.))
    def moments(s):
        A = np.where(s.has, s.area, 1); b = lambda v: np.bincount(s.pc, s.W*v, s.npc)/A
        s.cx = np.stack([b(s.X[:, 0]), b(s.X[:, 1])], 1); s.sd = np.sqrt(np.stack([b((s.X[:, i]-s.cx[s.pc, i])**2) for i in (0, 1)], 1))
    def ownset(s):
        s.bx = []; t = s.tree
        w = s.weight(s.X, s.pc)[0]; wm = np.bincount(s.pc, s.W*w, s.npc)/np.where(s.has, s.area, 1)
        jobs = [([p], 1.) for p in np.where(s.has)[0]]
        if s.cfg['tie']:
            jobs = []; s.tl = {}
            for i in range(len(t.L)):
                q = [p for p in range(s.off[i], s.off[i+1]) if s.has[p]]
                if not q: continue
                if len(q) == 1: jobs.append((q, 1.))
                else:
                    for x in q:
                        for y in q:
                            if x < y: s.tl[x, y] = s.tl[y, x] = s.tau(s.cx[x], s.cx[y], [i]) if s.reg[x] == s.reg[y] else 1.
                    jobs += [([p], min(s.tl[p, r] for r in q if r != p)) for p in q]
                    q.sort(key=lambda p: -s.area[p]); jobs.append((q, 1-min(s.tl[q[0], r] for r in q[1:])))
        for q0, v in jobs:
            p = q0[0]; i = s.leaf[p]; H = t.H[i]; ar = s.area[q0]; tot = ar.sum(); dry = 1-tot/H**2
            if dry < 1e-12: continue
            c = (ar[:, None]*s.cx[q0]).sum(0)/tot; a = np.sqrt(3*(ar[:, None]*(s.sd[q0]**2+(s.cx[q0]-c)**2)).sum(0)/tot); wmp = (ar*wm[q0]).sum()/tot; lo, hi = c-2*a, c+2*a
            m = np.all((t.X < hi) & (t.X+t.H[:, None] > lo), 1); seen = np.where(m[s.leaf] & s.has & (s.reg == s.reg[p]))[0]
            s.bx.append(dict(p=p, a=a, c=c, set=seen, w=wmp, pen=min((1/(dry+1e-9)-1)/max(v, 1e-9), 1e7)))
    def dofs(s):
        t = s.tree; n = len(t.L); supp = {}; comb = []
        for i in range(n):
            r = [t.hang.get(m, [(m, 1.)]) for m in t.ln[i]]; comb.append(r)
            for z in r:
                for m, _ in z: supp.setdefault(m, set()).add(i)
        nd = 0; own = {}; s.node = {}; s.ndx = []; s.tn = []
        for m, S in supp.items():
            pcs = [p for i in S for p in range(s.off[i], s.off[i+1]) if s.has[p]]
            if not pcs: continue
            if s.cfg['split'] and any(i in s.arc for i in S):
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
                    if r not in num: num[r] = nd; nd += 1; s.ndx.append(m)
                    own[m, p] = num[r]
                s.node[m] = list(num.values()); rt = list(num)
                if s.cfg['tie'] and len(rt) > 1:
                    ce = {r: np.average(s.cx[[p for p in pcs if root(p) == r]], axis=0, weights=s.area[[p for p in pcs if root(p) == r]]) for r in rt}
                    for x in range(len(rt)):
                        for y in range(x): v = s.tau(ce[rt[x]], ce[rt[y]], S) if s.reg[rt[x]] == s.reg[rt[y]] else 1.; s.tn.append((num[rt[x]], num[rt[y]], v))
            else:
                for p in pcs: own[m, p] = nd
                s.node[m] = [nd]; nd += 1; s.ndx.append(m)
        I, J, V = [], [], []
        for p in np.where(s.has)[0]:
            for q in range(9):
                for m, c in comb[s.leaf[p]][q]: I.append(9*p+q); J.append(own[m, p]); V.append(c)
        s.nd = nd; s.ns = nd+3*len(s.bx); s.N = 2*s.ns+s.nm; s.T = sp.csr_matrix((V, (I, J)), (9*s.npc, nd)); s.own_ = own
    def strengths(s):
        """split cells near the edge of the rule: strength by a flat ramp; every cell that holds a wall is at full strength"""
        t = s.tree; s.fd = []; s.forced = 0
        if not s.cfg['fade']: return
        P = set()
        for c in t.L:
            while c[0]: c = (c[0]-1, c[1] >> 1, c[2] >> 1); P.add(c)
        P = sorted(P)
        if not P: return
        H = np.array([t.h/2**c[0] for c in P]); X = np.array([[c[1], c[2]] for c in P])*H[:, None]+t.o; r = s.rat(X, H); s.st = {}
        ce = X+H[:, None]/2; near = np.zeros(len(P), bool)
        for b in s.bodies:
            near |= b.dist(ce) < .71*H
            if not b.outer: near |= (np.hypot(*(ce-b.c).T) < b.a) if isinstance(b, Disc) else np.all([(ce-V)@N < 0 for V, N in zip(b.V, b.N)], 0)
            else: near |= np.any([(ce-V)@N > 0 for V, N in zip(b.V, b.N*-1)], 0) if isinstance(b, Poly) else np.hypot(*(ce-b.c).T) > b.a
        for c, q, nr in zip(P, r, near):
            v = flat((q-1)/RAMP)
            if v < 1 and nr and q > 1: s.forced += 1
            s.st[c] = 1. if nr or q <= 1 else max(v, 1e-6)
    def fadeterms(s):
        """energies on the detail of a cell that is coming or going, and the give of its children's rows"""
        t = s.tree; I, J, V, E = [], [], [], []; G = []
        if not s.fd and not getattr(s, 'st', None): return sp.csr_matrix((0, s.nd)), np.zeros(0), G
        K = t.K; done = {}
        for c, v in s.st.items():
            if v >= 1: continue
            k, i, j = c; m = 1 << (K-k); q = m//2
            for a in range(5):
                for b in range(5):
                    if a % 2 == 0 and b % 2 == 0: continue
                    p = t.nid.get((2*i*m+a*q, 2*j*m+b*q))
                    if p is None or p in t.hang or p not in s.node: continue
                    done.setdefault(p, [1., c, a, b]); done[p][0] *= v
            G.append((c, v))
        def comb(m): return t.hang.get(m, [(m, 1.)])
        for p, (v, (k, i, j), a, b) in done.items():
            if v >= 1: continue
            m = 1 << (K-k); r = len(E); E.append(1/v-1); I.append(r); J.append(s.node[p][0]); V.append(1.); f = q2(np.array([a/4]))[0][0]; g = q2(np.array([b/4]))[0][0]
            for x in range(3):
                for y in range(3):
                    z = f[x]*g[y]
                    if z:
                        for n, cc in comb(t.nid[(2*i+x)*m, (2*j+y)*m]): I.append(r); J.append(s.node[n][0]); V.append(-z*cc)
        return sp.csr_matrix((V, (I, J)), (len(E), s.nd)), np.array(E), G
    # ---- functions
    def weight(s, X, pc):
        l, gl = s.ell(X); T = s.touch[s.reg[pc]]; ph = []
        for b, B in enumerate(s.bodies): p, g = B.phi(X); m = T[:, b]; ph.append((p*m, g*m[:, None]))
        P = sum(p for p, _ in ph); G = sum(g for _, g in ph); w = 1/(1+l*P); return w, -(w*w)[:, None]*(P[:, None]*gl+l[:, None]*G), ph, P, G, l, gl
    def funcs(s, X, a, pc):
        """sparse values and slopes of the scalar functions, and the lifts"""
        w, gw, ph, P, G, l, gl = s.weight(X, pc); n = len(X); H = s.tree.H[a]; z = (X-s.tree.X[a])/H[:, None]; (fx, dx), (fy, dy) = q2(z[:, 0]), q2(z[:, 1])
        N = (fy[:, :, None]*fx[:, None, :]).reshape(-1, 9); Nx = (fy[:, :, None]*dx[:, None, :]).reshape(-1, 9)/H[:, None]; Ny = (dy[:, :, None]*fx[:, None, :]).reshape(-1, 9)/H[:, None]
        J = (9*pc[:, None]+np.arange(9)).ravel(); ip = np.arange(n+1)*9
        mk = lambda A: sp.csr_matrix((A.ravel(), J, ip), (n, 9*s.npc))@s.T
        F = [mk(N*w[:, None]), mk(Nx*w[:, None]+N*gw[:, :1]), mk(Ny*w[:, None]+N*gw[:, 1:])]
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
        L = np.zeros((n, 2, s.nm)); dL = np.zeros((n, 4, s.nm)); k = 0
        for b, B in enumerate(s.bodies):
            if B.outer: continue
            p, g = ph[b]
            if s.cfg['lift'] == 'own': sh = l*p*w; gs = (p*w)[:, None]*gl+(l*w)[:, None]*g+(l*p)[:, None]*gw
            else: sh = p/P; gs = g/P[:, None]-(p/P**2)[:, None]*G
            y = X-B.c
            L[:, 0, k] = sh; dL[:, 0, k], dL[:, 1, k] = gs.T; L[:, 1, k+1] = sh; dL[:, 2, k+1], dL[:, 3, k+1] = gs.T
            L[:, 0, k+2] = -sh*y[:, 1]; dL[:, 0, k+2] = -gs[:, 0]*y[:, 1]; dL[:, 1, k+2] = -gs[:, 1]*y[:, 1]-sh
            L[:, 1, k+2] = sh*y[:, 0]; dL[:, 2, k+2] = gs[:, 0]*y[:, 0]+sh; dL[:, 3, k+2] = gs[:, 1]*y[:, 0]; k += 3
        return F, L, dL
    def matrices(s):
        """strain energy, rows, mass, on all unknowns (x, y, motions)"""
        F, L, dL = s.funcs(s.X, s.a, s.pc); Z = sp.csr_matrix(F[0].shape); c = lambda A: sp.csr_matrix(A); W = s.W; k = s.nm
        s.V = [sp.hstack([F[0], Z, c(L[:, 0])], 'csr'), sp.hstack([Z, F[0], c(L[:, 1])], 'csr')]
        s.G = [sp.hstack([F[1], Z, c(dL[:, 0])], 'csr'), sp.hstack([F[2], Z, c(dL[:, 1])], 'csr'), sp.hstack([Z, F[1], c(dL[:, 2])], 'csr'), sp.hstack([Z, F[2], c(dL[:, 3])], 'csr')]
        D = sp.diags(W); exx, eyy, g = s.G[0], s.G[3], s.G[1]+s.G[2]
        A = s.mu*(2*exx.T@D@exx+2*eyy.T@D@eyy+g.T@D@g)
        if s.bx:                                                   # the own functions' energy grows without bound as the piece fills its cell
            o0 = s.nd; K = (F[1][:, o0:].T@D@F[1][:, o0:]+F[2][:, o0:].T@D@F[2][:, o0:]).tocoo(); m = K.row//3 == K.col//3; pen = np.array([b['pen'] for b in s.bx])
            K = sp.csr_matrix((s.mu*K.data[m]*pen[K.row[m]//3], (K.row[m]+o0, K.col[m]+o0)), (s.ns, s.ns)); A = A+sp.block_diag([K, K, sp.csr_matrix((k, k))])
        T, E, G = s.fadeterms()
        if len(E): R = sp.hstack([T, sp.csr_matrix((len(E), s.ns-s.nd))]); R = s.mu*R.T@sp.diags(E)@R; A = A+sp.block_diag([R, R, sp.csr_matrix((k, k))])
        tn = [q for q in s.tn if q[2] < 1]
        if tn:
            r = np.arange(len(tn)); J = sp.csr_matrix((np.r_[np.ones(len(tn)), -np.ones(len(tn))], (np.r_[r, r], [q[0] for q in tn]+[q[1] for q in tn])), (len(tn), s.ns)); R = s.mu*J.T@sp.diags([CT*(1/q[2]-1) for q in tn])@J; A = A+sp.block_diag([R, R, sp.csr_matrix((k, k))])
        s.A = A.tocsr(); div = exx+eyy
        # rows
        n = len(W); rp = s.pc if s.cfg['rows'] == 'bit' else s.off[s.a]; H = s.tree.H[s.a]; ar = np.bincount(rp, W, s.npc); a1 = np.where(ar > 0, ar, 1)
        cx = np.stack([np.bincount(rp, W*s.X[:, i], s.npc)/a1 for i in (0, 1)], 1); y = (s.X-cx[rp])/H[:, None]; Q = np.column_stack([np.ones(n), y])
        qn = np.stack([np.bincount(rp, W*Q[:, i]**2, s.npc) for i in range(3)], 1).ravel(); keep = qn > 0; sc = np.where(keep, 1/np.sqrt(np.where(keep, qn, 1)), 0)
        R = sp.csr_matrix((((W[:, None]*Q).ravel()*sc[(3*rp[:, None]+np.arange(3)).ravel()]), ((3*rp[:, None]+np.arange(3)).ravel(), np.repeat(np.arange(n), 3))), (3*s.npc, n))
        # one pressure constant a region: the net volume of a closed region is no unknown's business; what it asks is reported (vol)
        kp = np.where(ar > 0)[0]; g = s.reg.copy()
        if rp is not s.pc:
            I = s.off[s.leaf]; e = sp.coo_matrix((np.ones(s.npc), (np.arange(s.npc), I)), (s.npc, s.npc)); f = sp.coo_matrix((np.ones(s.npc), (np.arange(s.npc), [np.where(s.reg == q)[0][0] for q in s.reg])), (s.npc, s.npc)); g = sp.csgraph.connected_components(e+f, directed=False)[1]
        nr = g.max()+1; Vr = sp.csr_matrix((W, (g[rp], np.arange(n))), (nr, n))@div; s.volR = Vr[np.unique(g[kp])]
        for q in np.unique(g[kp]): z = kp[g[kp] == q]; keep[3*z[np.argmax(np.round(ar[z], 7))]] = False
        idx = np.where(keep)[0]; s.B = (R@div).tocsr()[idx]; num = np.full(3*s.npc, -1); num[idx] = np.arange(len(idx)); C = sp.csr_matrix((len(idx),)*2); s.rowp = idx//3
        if G:
            I, J, V = [], [], []; t = s.tree; KM = t.K
            lf = {}
            for r, (k2, i, j) in enumerate(t.L):
                for d in range(1, k2+1): lf.setdefault((k2-d, i >> d, j >> d), []).append(r)
            for c0, v in G:
                ids = []; q = []; H0 = t.h/2**c0[0]; x0 = t.o+H0*np.array(c0[1:])+H0/2
                for r in lf[c0]:
                    Hr = t.H[r]; xr = t.X[r]+Hr/2; j = num[3*s.off[r]:3*s.off[r]+3]
                    if (j < 0).any(): break
                    # parent's 1, x, y in the leaf's own unit rows
                    b = Hr/np.sqrt(12); q.append(Hr*np.array([[1, (xr-x0)[0], (xr-x0)[1]], [0, b, 0], [0, 0, b]])); ids += list(j)
                else:
                    q = np.linalg.qr(np.concatenate(q))[0]; P = (1/v-1)*(np.eye(len(ids))-q@q.T)/s.mu; I.append(np.repeat(ids, len(ids))); J.append(np.tile(ids, len(ids))); V.append(P.ravel())
            if I: C = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), C.shape)
        if s.cfg['tie'] and s.cfg['own'] and rp is s.pc:                   # pressures of two pieces of a leaf: joined while the cut is young
            I, J, V = [], [], []; o = np.argsort(s.pc, kind='stable'); lo = np.searchsorted(s.pc[o], np.arange(s.npc+1))
            for (x, y2), v in s.tl.items():
                if x > y2 or v >= 1: continue
                aA, aB = s.area[x], s.area[y2]; ix = np.concatenate([o[lo[x]:lo[x+1]], o[lo[y2]:lo[y2+1]]]); wt = W[ix]*np.where(s.pc[ix] == x, aB, aA)/(aA+aB)
                col = np.concatenate([sc[3*p:3*p+3]*np.column_stack([np.ones(len(ix)), (s.X[ix]-cx[p])/t0]) for p, t0 in ((x, H[ix[0]]), (y2, H[ix[0]]))], 1)*np.array([1, 1, 1, -1, -1, -1]); ids = np.r_[num[3*x:3*x+3], num[3*y2:3*y2+3]]
                P = CR*CT*(1/v-1)*(col*wt[:, None]).T@col/s.mu; m = ids >= 0; ids = ids[m]; P = P[m][:, m]; I.append(np.repeat(ids, len(ids))); J.append(np.tile(ids, len(ids))); V.append(P.ravel())
            if I: C = C+sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), C.shape)
        s.C = C
        if s.rho: s.M = s.rho*(s.V[0].T@D@s.V[0]+s.V[1].T@D@s.V[1])
        return s
    def bodymass(s, den):
        m = np.zeros(s.N); k = 2*s.ns
        for b, r in zip(s.solids, den):
            if isinstance(b, Disc): ar = np.pi*b.a**2; I = ar*b.a**2/2
            else: ar = b.L[0]*b.L[1]; I = ar*(b.L[0]**2+b.L[1]**2)/12
            m[k:k+3] = r*ar, r*ar, r*I; k += 3
        s.mb = m; s.MM = (s.M+sp.diags(m)).tocsr(); return s
    def kkt(s, K, free, eps=1e-11):
        B = s.B[:, free]; A = K[free][:, free]; dg = A.diagonal(); d = np.where(dg > 1e-26*dg.max(), 1/np.sqrt(np.maximum(dg, 1e-300)), 0); D = sp.diags(d); m = B.shape[0]
        Z = sp.bmat([[D@A@D+1e-14*sp.eye(len(free)), D@B.T], [B@D, -eps*sp.eye(m)-s.C]], format='csc'); lu = sl.splu(Z)
        def f(r, g=None):
            b = np.concatenate([d[:, None]*r, np.zeros((m, r.shape[1])) if g is None else g]); z = lu.solve(b)
            for _ in range(2): z += lu.solve(b-Z@z)
            s.res = float(np.abs(b-Z@z).max()/max(np.abs(b).max(), 1e-300)); return d[:, None]*z[:len(free)], z[len(free):]
        return f
    def resist(s):
        """force matrix of the unit motions"""
        n = 2*s.ns; f = s.kkt(s.A, np.arange(n)); x, p = f(-s.A[:n, n:].toarray(), -s.B[:, n:].toarray()); u = np.vstack([x, np.eye(s.nm)]); s.u = u; s.p = p
        return s.A[n:]@u+s.B[:, n:].T@p
    def at(s, X, us):
        """fields us (list) at any points; inside a solid its own motion"""
        C, E = pack(s.bodies); w = whichsolid(X, C, E); out = [np.zeros((len(X), 2)) for _ in us]; f = np.where(w < 0)[0]
        if len(f):
            a = s.tree.find(X[f]); F, L, _ = s.funcs(X[f], a, s.piece(X[f], a))
            for o, u in zip(out, us): n = s.ns; o[f, 0] = F[0]@u[:n]+L[:, 0]@u[2*n:]; o[f, 1] = F[0]@u[n:2*n]+L[:, 1]@u[2*n:]
        k = 0
        for b, B in enumerate(s.bodies):
            if B.outer: continue
            m = w == b; y = X[m]-B.c
            for o, u in zip(out, us): q = u[2*s.ns+3*k:2*s.ns+3*k+3]; o[m] = np.stack([q[0]-q[2]*y[:, 1], q[1]+q[2]*y[:, 0]], 1)
            k += 1
        return out
    def transport(s, u, dt):
        """norm-keeping transport step on this space; returns the field and the false momentum it made"""
        U = [s.V[0]@u, s.V[1]@u]; D = sp.diags(s.W*s.rho)
        C = s.V[0].T@D@(sp.diags(U[0])@s.G[0]+sp.diags(U[1])@s.G[1])+s.V[1].T@D@(sp.diags(U[0])@s.G[2]+sp.diags(U[1])@s.G[3]); N = .5*(C-C.T); K = s.MM+dt/2*N; r = (-dt*(N@u))[:, None]; al = np.arange(s.N)
        dv = (s.G[0]+s.G[3])@u; s.fm = .5*s.rho*np.array([s.W@(U[0]*dv), s.W@(U[1]*dv)])
        if s.cfg['trans'] == 'G':
            d = s.kkt(K, al)(r)[0][:, 0]
        else:
            dg = K.diagonal(); q = np.where(dg > 1e-26*dg.max(), 1/np.sqrt(np.maximum(dg, 1e-300)), 0); Z = (sp.diags(q)@K@sp.diags(q)+1e-13*sp.eye(s.N)).tocsc(); lu = sl.splu(Z); b = q*r[:, 0]; z = lu.solve(b); z += lu.solve(b-Z@z); d = q*z
        nu = np.sqrt(u@s.MM@u); v = u/nu; w = d-(v@s.MM@d)*v; w -= (v@s.MM@w)*v; x = np.sqrt(w@s.MM@w)
        if x <= 1e-14*nu: return u
        w /= x; t = dt/2*float(w@(N@v)); return nu*((1-t*t)*v-2*t*w)/(1+t*t)
