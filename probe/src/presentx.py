"""The present form behind the shared interface: rest() and path(). One knob, h; everything else is declared in pr.py, p4cells.py and here."""
import numpy as np, scipy.sparse as sp
import iface
from iface import Refused, placed, pose, rate, nbody, nend, held, fill
import prx as pr
from prx import Space, Src
from geo import *
from p4cells import Ratio
NG = 9; KICK = .1; MOST = 40000; VOL = 1e-3; THROUGH = .03            # points a direction; most cells; marks: net volume, volume through young cuts
SPAN = None; WIN = None; _R = {}
class Union:
    """asked size: the largest asked in any pose of a window; so cells and strengths do not change with the pose"""
    def __init__(s, sc, win, h, own):
        s.own = own; k = (id(sc), tuple(win), h)
        if k not in _R: _R.clear(); _R[k] = [Ratio(bodies(sc, pose(sc, t))[0], h, h) for t in win]
        s.R = _R[k]
    def __call__(s, X, H): return np.max([r(X, H) for r in s.R]+[s.own(X, H)], 0)
    def corners(s): return s.own.corners()
    def look(s, X, H): return s.own.look(X, H)
def bodies(sc, P):
    """room, what is fixed to it, fixed solids, moving solids: convex parts"""
    w = sc['wall']; H = np.array(w['hull'], float); op = []
    for x0, y0, x1, y1 in w['ends']:
        d = [min(np.hypot(*(a-[x0, y0]))+np.hypot(*(b-[x1, y1])), np.hypot(*(b-[x0, y0]))+np.hypot(*(a-[x1, y1]))) for a, b in zip(H, np.roll(H, -1, 0))]; i = int(np.argmin(d))
        if d[i] > 1e-6: raise Refused('open end is not a side of the room')
        op.append(i)
    B = [Poly(H, True, open=op, t=1e3)]
    def add(p, key, cen, fixed):
        q = Disc(p[:2], p[2], rid=key, cen=cen) if len(p) == 3 and np.ndim(p[0]) == 0 else Poly(p if iface.area(p) > 0 else p[::-1], rid=key, cen=cen); q.fixed = fixed; B.append(q)
    for i, b in enumerate(w['blocks']): add(b, ('block', i), None, True)
    S = placed(sc, P); F = [s for s in S if s['body'] < 0]; M = sorted((s for s in S if s['body'] >= 0), key=lambda s: s['body'])
    for i, s in enumerate(F+M):
        key = ('fixed', i) if s['body'] < 0 else ('body', s['body'])
        for p in ([s['disc']] if s['disc'] else s['conv']): add(p, key, s['ref'], s['body'] < 0)
    return B, op
def space(sc, P, h, off, rho=0., old=None, mass=None, dt=None):
    B, op = bodies(sc, P); H = B[0].V; a, b = H.min(0), H.max(0); off = np.array(off, float)
    if old is None: o = off+h*np.floor((a-off)/h-1e-9)-0*h; o = np.where(a-o < .02*h, o-h, o); n = int(np.ceil(((b-o)/h).max()+.02))
    else: o, n = old.tree.o, old.tree.n
    src = [Src(q.t/1.2, q) for q in B if not q.outer]
    try: rat = Ratio(B, h, h) if not WIN else Union(sc, WIN, h, Ratio(B, h, h))
    except AssertionError: raise Refused('the outlines do not close: bodies overlap or have left the room')
    t = pr.Tree(o, n, h, lambda X, z: rat(X, z) > 1)
    if len(t.L) > MOST: raise Refused('%d cells asked, over %d' % (len(t.L), MOST))
    S = Space(src, B, rat, o, n, h=h, old=old, rho=rho, ng=NG, dt=dt).matrices(); S.nend = len(op); S.capped = int((rat(S.tree.X, S.tree.H) > 1+1e-6).sum()); S.big, S.bigq = rat.look(S.tree.X, S.tree.H)
    if S.nend: S.b = S.ends()
    if rho: S.bodymass([(0., 0.)]*(S.nm//3) if mass is None else mass)
    return S
def through(S, p):
    """volume a time that passes from piece to piece of one cell through a young cut, largest"""
    if not S.Ct.nnz: return np.zeros(p.shape[1])
    m = S.rows % 3 == 0; return np.abs((S.Ct@p)[m]/S.rsc[m][:, None]).max(0) if m.any() else np.zeros(p.shape[1])
def count(S, K=None, full=True):
    A = (S.A if K is None else K).tocsr(); f = np.arange(2*S.ns); B = S.B; Z = sp.bmat([[A, B.T], [B, -S.C-1e-14*sp.eye(B.shape[0])]]).tocsc(); wet = np.unique(S.leaf[S.has])
    r = dict(unknowns=S.N+B.shape[0], matrix=held(A)+B.nnz+held(S.C+sp.eye(B.shape[0])), solver=None, geo=0, patches=None, iters=None, touched=None, setup=S.alive+S.C.nnz, points=len(S.X), cells=int(len(wet)), hmin=float(S.tree.H[wet].min()),
             how='assembled matrix; no iterative solver in the plane code (direct); integration points are used once, none kept; setup counts both components, bodies and pressure at every point, and the stored entries of the joins of pressures')
    if full: r.update(fill(Z))
    return r
def marks(S, u, p, sc):
    """numbers behind the mark, for fields u scaled by speeds sc"""
    v = float((np.abs(S.volR@u).max(0)/sc).max()) if S.volR.shape[0] else 0.; t = float((through(S, p)/sc).max()); y = min(S.tl.values(), default=1.)
    m = dict(net=v, through=t, young=float(y), nyoung=sum(z < 1 for z in S.tl.values())//2, capped=S.capped, big=S.big, bigq=S.bigq, res=S.res, part=len(S.P), part_odd=int(getattr(S, 'odd', 0))); return bool(v > VOL or t > THROUGH or S.capped or S.big or S.res > 1e-5), m
def netvol(S, u):
    """net volume of every closed region, a column of u in the last place"""
    k = [i for i, g in enumerate(np.unique(S.reg[S.has])) if g not in S.vent]; return (S.volR[k]@u) if k else np.zeros((1,)+u.shape[1:])
def bend(F):
    """how far the last force of a body leaves the line of the three before it, where it turns back at once (a kick; a smooth rise bends one way); over the force so far"""
    if len(F) < 5: return 0.
    G = np.array(F[-4:]); a, b = G[2]-2*G[1]+G[0], G[3]-2*G[2]+G[1]; m = np.sqrt(np.mean([(np.asarray(f)**2).sum(-1).max() for f in F])); d = np.linalg.norm(b-a, axis=-1); return float(np.where((a*b).sum(-1) < 0, d, 0).max()/max(m, 1e-300))
def reach(S):
    o = np.ones(S.nm)
    for q in range(S.nm//3): o[3*q+2] = max(B.a if isinstance(B, Disc) else np.hypot(*(B.V-S.cen[q]).T).max() for b, B in enumerate(S.bodies) if S.rid[b] == q)
    return o
def vel(S, u, pts, own=False):
    u = u if u.ndim == 2 else u[:, None]; return np.array(S.at(np.asarray(pts, float), list(u.T)))
def sound(F):
    if not np.isfinite(F).all(): raise Refused('the solve gave no number')
def rest(sc, h=1., off=(0., 0.), t=0., pts=None):
    S = space(sc, pose(sc, t), h, off); R = S.resist(); m = R.shape[0]; sound(R); s = reach(S); U = vel(S, S.u, pts) if pts is not None else np.zeros((m, 0, 2))
    if S.nend: s = np.r_[s, np.maximum(np.abs(np.diag(R)[S.nm:]), 1e-300)]
    w, mk = marks(S, S.u, S.p, s); return dict(R=R, u=U, vol=np.abs(netvol(S, S.u)).T, warn=w, marks=mk, **count(S))
def path(sc, h=1., off=(0., 0.), dt=.01, steps=10, pts=None, every=1, t0=0., full=3, watch=None):
    n = nbody(sc); rho = sc['rho']; fr = np.array(iface.free(sc), bool); P = pose(sc, t0); q = rate(sc, t0) if not fr.any() else np.zeros((n, 3))
    mass = [(p['free']['mass'], p['free']['inertia']) if 'free' in p else (0., 0.) for p in sc['paths']]; load = np.array([p['free']['load'] if 'free' in p else (0., 0., 0.) for p in sc['paths']], float).ravel()
    S = space(sc, P, h, off, rho, mass=mass); S.resist(); u = S.u[:, :S.nm]@q.ravel(); o = {k: [] for k in 't pose q F Q K Kw Kd D P vol warn new gone u tu tied'.split()}; cn = []; FF = []; mm = []; cnt = []
    for k in range(1, steps+1):
        t = t0+k*dt; P1 = pose(sc, t); q1 = rate(sc, t); P = np.where(fr[:, None], P+dt*q, P1); T = space(sc, P, h, off, rho, old=S, mass=mass, dt=dt); N = 2*T.ns; X = T.X
        c = S.at(X, [u])[0]; W = T.W*rho; r = T.V[0].T@(W*c[:, 0])+T.V[1].T@(W*c[:, 1]); qo = q.ravel(); r[N:] += T.mb[N:]*qo; K = T.MM/dt+T.A
        if pr.MD: r += sp.vstack(T.DV, 'csr').T@(W*pr.MD*T.tree.H[T.a]**2*S.divat(X, u))
        g = np.repeat(fr, 3); f = np.r_[np.arange(N), N+np.where(g)[0]]; v = np.zeros(T.N); v[N:] = np.where(g, 0, q1.ravel()); b = r/dt; b[N:] += np.where(g, load, 0)
        x, p = T.kkt(K, f)((b-K@v)[f][:, None], -(T.B@v)[:, None]); v[f] = x[:, 0]; q = v[N:].reshape(-1, 3); F = (K@v-r/dt+T.B.T@p[:, 0])[N:]-T.mb[N:]*(v[N:]-qo)/dt; sound(F)
        a = [T.V[0]@v, T.V[1]@v]; tie = float(p[:, 0]@(T.C@p[:, 0])); s = max(np.abs(q*reach(T).reshape(-1, 3)).max(), 1e-300); w, mk = marks(T, v[:, None], p, np.array([s])); cs = {}; FF.append(F.reshape(-1, 3)/reach(T).reshape(-1, 3)**np.array([0, 0, 1])); mk['kick'] = bend(FF); w = w or mk['kick'] > KICK
        for z in ('young', 'part', 'cells'): pass
        o['t'].append(t); o['pose'].append(P.copy()); o['q'].append(q.copy()); o['F'].append(F.reshape(-1, 3)); o['Q'].append(T.b@v if T.nend else np.zeros(0)); o['K'].append(.5*W@(a[0]**2+a[1]**2)); o['Kw'].append(.5*W@(c**2).sum(1)); o['Kd'].append(.5*W@((a[0]-c[:, 0])**2+(a[1]-c[:, 1])**2))
        o['D'].append(v@(T.A@v)+tie); o['P'].append(F@v[N:]); o['vol'].append(np.abs(netvol(T, v)).max()); o['warn'].append(int(w)); o['tied'].append(tie)
        A, Bk = set(zip(*np.array([S.tree.L[i] for i in S.leaf[S.has]]).T.tolist())), set(zip(*np.array([T.tree.L[i] for i in T.leaf[T.has]]).T.tolist())); o['new'].append(len(Bk-A)); o['gone'].append(len(A-Bk))
        if pts is not None and k % every == 0:
            z = vel(T, v, pts)[0]; C, E = pack(T.bodies); z[pr.whichsolid(np.asarray(pts, float), C, E) >= 0] = np.nan; o['u'].append(z); o['tu'].append(t)
        cnt.append(count(T, K, full=(k-1) % max(steps//full, 1) == 0)); mm.append(mk); S, u = T, v
        if watch: watch(k, o, mk)
    r = {k: np.array(v, float) for k, v in o.items()}
    if pts is None: r['u'] = np.zeros((0, 0, 2))
    for k in ('unknowns', 'matrix', 'geo', 'setup', 'points', 'cells', 'hmin', 'fill', 'fillwork'): r[k] = float(np.median([c[k] for c in cnt if k in c]))
    r.update(solver=None, iters=None, touched=None, patches=None, how=cnt[0]['how']+'; fill from %d steps' % sum('fill' in c for c in cnt), marks={k: float(max(m[k] for m in mm)) if k != 'young' else float(min(m[k] for m in mm)) for k in mm[0]}, sec=0.); return r
