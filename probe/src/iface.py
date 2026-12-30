"""Shared interface of two plane flow codes: how a scene and a path are given, what a code returns, how it is counted.
Needs numpy only (scipy for fill()). Copy this file unchanged. Everything in a scene is plain JSON.

UNITS. Viscosity 1. Outer lattice cell h = 1 at the normal size. Stress = -p + 2 D(u). Density scene['rho'] (fluid).
EQUATIONS.  rho (u - w)/dt = div(stress), div u = 0 in the fluid at the NEW time; u = rigid velocity on every solid.
  At rest (rest()): the same with rho = 0.   Transport of the old velocity is OFF in every scored run:
  w(x) = old velocity at the SAME point x; where x lay inside a solid (or wall) at the old time, w = that solid's old rigid velocity.
  Time rule: backward Euler. Geometry at step n: pose at t_n. Body velocity at step n: rate at t_n (not a difference of poses).
  Start of a path: the steady field (rho = 0) at t_0 with the rates at t_0. With a free body: everything at rest at t_0.

SCENE  dict(name, group, rho, wall, solids, paths, probe, travel)
  wall   dict(hull    convex polygon at ANY angle to the lattice, counter-clockwise: the room before anything is attached to it,
              blocks  list of convex polygons fixed to the wall; they stick out of the hull on the far side; may be empty,
              rooms   list of closed counter-clockwise polygons: hull minus blocks (several if a wall parts the room),
              ends    list of [x0, y0, x1, y1]: whole sides of the hull that are OPEN; stress.n = -P n there, P = pressure of that end)
  solids list of dict(body  k = 0, 1, .. moving bodies, -1 fixed (not attached to the wall),
              ref   [x, y] point the motion refers to,
              disc  [x, y, r] or None,
              rim   closed polygons of the outline (first the outer one, counter-clockwise; then holes, clockwise); [] for a disc,
              conv  convex counter-clockwise polygons that fill the solid exactly, sharing sides; [] for a disc)
         all in the pose of t = 0. One solid a body. A hole in a solid holds fluid (and perhaps another solid).
  paths  one a moving body, in order: dict(v=[vx, vy, spin], a=[..3], om=.., ph=..): pose(t) = v t + a (sin(om t + ph) - sin ph),
         or dict(free=dict(mass, inertia, load=[fx, fy, torque])): velocity unknown, solved WITH the fluid in the same step:
         mass (q - q_old)/dt = load + force of the fluid; its pose is moved first, by dt q_old.
  probe  [[x, y], ..] extra points (slots, films); points in a solid are skipped (NaN).
  Never: overlapping solids, a solid over an open end, a motion that asks a closed room for a net flow. check() tests it.

A CODE is one python module with two functions (raise Refused(reason) to decline; that is loud, not wrong):
  rest(scene, h=1., off=(0., 0.), t=0., pts=None)          -> dict, see REST
  path(scene, h=1., off=(0., 0.), dt=.01, steps=10, pts=None, every=1, t0=0.)  -> dict, see PATH
  h    the ONE size knob: outer cell size; all cells a code places itself scale with it (h = 1/2: every cell half as large).
  off  where a corner of the lattice lies (the lattice stays along x and y). The scene is never moved.
  pts  (n, 2) points in the fluid at which velocity is wanted.
REST   R    (m, m), m = 3 bodies + ends. Columns: unit velocity (x, y, spin about ref) of body 0, 1, .. with all P = 0 and the rest still;
            then unit pressure at end 0, 1, .. with all bodies still. Rows: force and torque (about ref) that the BODY PUTS ON THE FLUID;
            then volume a time flowing IN through end 0, 1, .. (work done on the fluid = sum of row value x column value).
       u    (m, n, 2) velocity at pts, a column of R at a time
       vol  (m, rooms + holes) the code's own net volume error of every closed room, over (size 1 x speed 1); its largest is the number used
       + the COUNT and MARK entries
PATH   arrays with one row a step (k = 1 .. steps): t; pose (.., bodies, 3); q (.., bodies, 3) velocities used;
       F (.., bodies, 3) force on the fluid by each body in that step; Q (.., ends);
       K  = rho/2 int |u|^2, Kw = rho/2 int |w|^2, Kd = rho/2 int |u - w|^2, all over the NEW fluid; D = int 2 D(u):D(u); P = power put in by bodies and ends;
       vol (largest net volume error of a room); warn (0/1); new, gone (functions or rows that appeared, vanished)
       u  velocity at pts, every `every` steps, with tu their times (NaN inside a solid)
       + the COUNT entries (median over the steps) and MARK entries
COUNT  unknowns  independent numbers solved for (velocity, pressure, ties, all)
       matrix    numbers held to APPLY the equations as the code really does it, in the solve and in its corrections: stored entries, half of a
                 symmetric matrix, plus rows of constraints; if applied from points or triangles instead, the numbers held there. Say which in `how`
       solver    numbers held by the iterative solver besides (factors of patches, coarse level, ..); None if the code has none
       geo       integration data (points, cuts, weights) that must be kept after assembly to apply the equations; 0 if none.
                 Plain lists of cells and boxes are NOT counted, for any code
       fill      fill(K) of the whole system (direct solve, same ordering for both codes): its dict, or its number with `fillwork` as an entry beside
       iters     steps of the code's own iterative solver from zero until the error of the FIELD, sqrt(e.Ke / x.Kx), is 1e-8
                 (against a direct solve; worst column); None if the code has none
       touched   numbers touched by one such step
       setup     sum over integration points of (n_x)^2, n_x = ALL unknowns whose function is not zero at that point: both velocity components,
                 bodies, pressure, ties, functions of gaps (so sum of n_x over the points = entries of the whole table points x unknowns);
                 plus products formed outside the points (integrals over walls and the like). NOT the patches
       patches   numbers touched to form the factors of the own iterative solver (patches, coarse level); None if the code has none
       points    integration points;  cells  all cells or functions' supports;  hmin  smallest cell
MARK   warn      True if the code itself says "do not trust this" (say in RULES terms: one yes or no a run, set by the code, not by a reader)
       marks     dict of the numbers behind it
"""
import json
import numpy as np


class Refused(Exception):
    pass


# ---------- shapes ----------
def rect(x0, y0, x1, y1): return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def area(p):
    p = np.asarray(p, float); q = np.roll(p, -1, 0); return .5*float(np.sum(p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1]))


def move(p, c, pose):
    """points p turned by pose[2] about c, then shifted by pose[:2]"""
    c = np.asarray(c, float); a = pose[2]; R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(p, float).reshape(-1, 2)-c)@R.T+c+np.asarray(pose[:2], float)


def _solid(conv, rim, ref, body, at, turn):
    f = lambda p: move(np.asarray(p, float)+np.asarray(at, float), at, (0, 0, turn)).tolist()
    return dict(body=body, ref=f([ref])[0], disc=None, rim=[f(p) for p in rim], conv=[f(p) for p in conv])


def disc(c, r, body=0, ref=None): return dict(body=body, ref=list(map(float, ref or c)), disc=[float(c[0]), float(c[1]), float(r)], rim=[], conv=[])
def poly(p, body=0, at=(0, 0), turn=0., ref=None):
    """convex polygon, given about its own origin, turned and put at `at`"""
    p = np.asarray(p, float); p = p if area(p) > 0 else p[::-1]; return _solid([p], [p], ref or p.mean(0), body, at, turn)
def box(c, lx, ly, turn=0., body=0): return poly(rect(-lx/2, -ly/2, lx/2, ly/2), body, c, turn, (0, 0))


def frame(c, lx, ly, ax, ay, turn=0., body=0):
    """box lx by ly with a closed hole ax by ay in its middle (four convex parts)"""
    X, Y, x, y = lx/2, ly/2, ax/2, ay/2
    return _solid([rect(-X, -Y, X, -y), rect(-X, y, X, Y), rect(-X, -y, -x, y), rect(x, -y, X, y)], [rect(-X, -Y, X, Y), rect(-x, -y, x, y)[::-1]], (0, 0), body, c, turn)


def cup(c, lx, ly, t, turn=0., body=0):
    """box open at its top: floor and two sides, all t thick"""
    X, Y = lx/2, ly/2; r = [[-X, -Y], [X, -Y], [X, Y], [X-t, Y], [X-t, -Y+t], [-X+t, -Y+t], [-X+t, Y], [-X, Y]]
    return _solid([rect(-X, -Y, X, -Y+t), rect(-X, -Y+t, -X+t, Y), rect(X-t, -Y+t, X, Y)], [r], (0, 0), body, c, turn)


def comb(c, teeth, t, gap, ly, back, turn=0., body=0):
    """`teeth` teeth t thick and ly long, pointing down, `gap` apart, under a back"""
    L = teeth*t+(teeth-1)*gap; x0 = -L/2; y0 = -(ly+back)/2; y1 = y0+ly; y2 = y1+back; r = []; cv = []
    for i in range(teeth):
        a = x0+i*(t+gap); r += [[a, y0], [a+t, y0]]+([[a+t, y1], [a+t+gap, y1]] if i < teeth-1 else []); cv.append(rect(a, y0, a+t, y1))
    # the back is cut above the teeth, so that all parts share whole sides
    xs = sorted({round(v, 14) for i in range(teeth) for v in (x0+i*(t+gap), x0+i*(t+gap)+t)}); cv += [rect(a, y1, b, y2) for a, b in zip(xs[:-1], xs[1:])]
    return _solid(cv, [r+[[x0+L, y2], [x0, y2]]], (0, 0), body, c, turn)


def rotor(c, fins, hub, tip, t, turn=0., body=0):
    """hub with `fins` straight fins t thick reaching to radius tip; the hub is a polygon with 2 x fins corners"""
    d = 2*np.pi/fins; b = np.arcsin(t/2/hub); xh = hub*np.cos(b); xt = np.sqrt(tip**2-t*t/4); r = []; cv = []; H = []
    for i in range(fins):
        R = lambda p: move(p, (0, 0), (0, 0, i*d)); f = R([[xh, -t/2], [xt, -t/2], [xt, t/2], [xh, t/2]]); r += f.tolist(); cv.append(f); H += [f[0], f[3]]
    return _solid([np.array(H)]+cv, [r], (0, 0), body, c, turn)


def wall(hull, blocks=(), rooms=None, ends=()):
    """rooms may be left out only if there are no blocks"""
    if rooms is None:
        if len(blocks): raise ValueError('give rooms')
        rooms = [hull]
    f = lambda p: np.asarray(p, float).tolist(); return dict(hull=f(hull), blocks=[f(b) for b in blocks], rooms=[f(r) for r in rooms], ends=[list(map(float, e)) for e in ends])


def ledges(lx, ly, posts, ends=()):
    """room lx by ly from the origin with upright posts [(x0, x1, height, 'low' or 'up'), ..] on floor or roof, in order of x; height >= ly parts the room"""
    B = []; lo = [[]]; up = [[]]; cur = 0.; R = []; x_ = 0.
    def close(xa, xb): R.append([[xa, 0.]]+lo[0]+[[xb, 0.]]+[[xb, ly]]+up[0][::-1]+[[xa, ly]]); lo[0] = []; up[0] = []
    for x0, x1, H, w in posts:
        if H >= ly: B.append(rect(x0, -1, x1, ly+1)); close(x_, x0); x_ = x1; continue
        if w == 'low': B.append(rect(x0, -1, x1, H)); lo[0] += [[x0, 0.], [x0, H], [x1, H], [x1, 0.]]
        else: B.append(rect(x0, ly-H, x1, ly+1)); up[0] += [[x0, ly], [x0, ly-H], [x1, ly-H], [x1, ly]]
    close(x_, lx); return wall(rect(0, 0, lx, ly), B, R, ends)


LEFT = lambda ly: [0., ly, 0., 0.]
RIGHT = lambda lx, ly: [lx, 0., lx, ly]


def scene(name, group, wall, solids, paths=None, rho=0., probe=(), travel=1.):
    n = 1+max([s['body'] for s in solids], default=-1); z = dict(v=[0., 0., 0.], a=[0., 0., 0.], om=0., ph=0.)
    return json.loads(json.dumps(dict(name=name, group=group, rho=float(rho), wall=wall, solids=solids, paths=[dict(z, **p) for p in (paths or [{}]*n)], probe=[list(map(float, p)) for p in probe], travel=float(travel))))


def turned(sc, phi, c=None):
    """the whole scene, room and motions turned by phi (the lattice stays): half of the scored scenes are like this"""
    s = json.loads(json.dumps(sc)); c = np.mean(s['wall']['hull'], 0) if c is None else c; f = lambda p: move(p, c, (0, 0, phi)).tolist(); C, S = np.cos(phi), np.sin(phi); v = lambda q: [C*q[0]-S*q[1], S*q[0]+C*q[1]]+list(q[2:])
    w = s['wall']; w.update(hull=f(w['hull']), blocks=[f(b) for b in w['blocks']], rooms=[f(r) for r in w['rooms']], ends=[sum(f([e[:2], e[2:]]), []) for e in w['ends']]); s['probe'] = f(s['probe']) if s['probe'] else []
    for q in s['solids']:
        q['ref'] = f([q['ref']])[0]; q['rim'] = [f(p) for p in q['rim']]; q['conv'] = [f(p) for p in q['conv']]
        if q['disc']: q['disc'] = f([q['disc'][:2]])[0]+[q['disc'][2]]
    for p in s['paths']:
        p['v'], p['a'] = v(p['v']), v(p['a'])
        if 'free' in p: p['free']['load'] = v(p['free']['load'])
    return s


# ---------- motion ----------
def nbody(sc): return len(sc['paths'])
def nend(sc): return len(sc['wall']['ends'])
def free(sc): return [('free' in p) for p in sc['paths']]


def pose(sc, t):
    """(bodies, 3); a free body's entry is zero: the code carries it itself"""
    return np.array([np.array(p['v'])*t+np.array(p['a'])*(np.sin(p['om']*t+p['ph'])-np.sin(p['ph'])) for p in sc['paths']]).reshape(-1, 3)


def rate(sc, t): return np.array([np.array(p['v'])+np.array(p['a'])*p['om']*np.cos(p['om']*t+p['ph']) for p in sc['paths']]).reshape(-1, 3)


def placed(sc, P):
    """the scene's solids with every moving body in pose P[k] (a new list; same keys)"""
    o = []
    for s in sc['solids']:
        q = (0., 0., 0.) if s['body'] < 0 else P[s['body']]; f = lambda p: move(p, s['ref'], q).tolist()
        o.append(dict(body=s['body'], ref=f([s['ref']])[0], disc=None if s['disc'] is None else f([s['disc'][:2]])[0]+[s['disc'][2]], rim=[f(p) for p in s['rim']], conv=[f(p) for p in s['conv']]))
    return o


def rigid(X, ref, q):
    X = np.asarray(X, float); return np.stack([q[0]-q[2]*(X[:, 1]-ref[1]), q[1]+q[2]*(X[:, 0]-ref[0])], 1)


# ---------- where a point lies ----------
def inpoly(p, X):
    """inside a closed polygon, convex or not (even-odd)"""
    p = np.asarray(p, float); q = np.roll(p, -1, 0); X = np.asarray(X, float); c = np.zeros(len(X), bool)
    for a, b in zip(p, q):
        m = (a[1] > X[:, 1]) != (b[1] > X[:, 1])
        if m.any(): c[m] ^= X[m, 0] < a[0]+(X[m, 1]-a[1])*(b[0]-a[0])/(b[1]-a[1])
    return c


def segd(X, A, B):
    """distance of points to segments, (points, segments)"""
    X = np.asarray(X, float).reshape(-1, 2); A = np.asarray(A, float); B = np.asarray(B, float); d = B-A; v = X[:, None]-A[None]
    t = np.clip((v*d).sum(2)/np.maximum((d*d).sum(1), 1e-300), 0, 1); return np.sqrt(((v-t[..., None]*d)**2).sum(2))


def sides(ps):
    a = np.concatenate([np.asarray(p, float) for p in ps]); b = np.concatenate([np.roll(np.asarray(p, float), -1, 0) for p in ps]); return a, b


def solid_at(solids, X):
    """index of the solid that holds each point, -1 none"""
    X = np.asarray(X, float).reshape(-1, 2); o = np.full(len(X), -1)
    for i, s in enumerate(solids):
        if s['disc']: m = np.hypot(X[:, 0]-s['disc'][0], X[:, 1]-s['disc'][1]) <= s['disc'][2]
        else: m = np.logical_xor.reduce([inpoly(p, X) for p in s['rim']])
        o[m] = i
    return o


def influid(sc, solids, X):
    X = np.asarray(X, float).reshape(-1, 2); return np.any([inpoly(r, X) for r in sc['wall']['rooms']], 0) & (solid_at(solids, X) < 0)


def points(sc, t=0., n=16, P=None):
    """points for mean velocities: n x n midpoints in every unit square (squares start at the hull's lowest corner), those in the fluid,
    then the scene's probe points in the fluid. Returns points, number of the square of each (-1: probe). Same for both codes and the reference."""
    S = placed(sc, pose(sc, t) if P is None else P); H = np.array(sc['wall']['hull']); a, b = H.min(0), H.max(0); m = np.ceil(b-a-1e-9).astype(int)
    x = a[0]+(np.arange(m[0]*n)+.5)/n; y = a[1]+(np.arange(m[1]*n)+.5)/n; X = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    X = X[influid(sc, S, X)]; c = np.floor(X-a).astype(int); c = c[:, 0]*m[1]+c[:, 1]; p = np.array(sc['probe'], float).reshape(-1, 2); p = p[influid(sc, S, p)] if len(p) else p
    return np.concatenate([X, p]), np.r_[c, np.full(len(p), -1)]


# ---------- is the scene allowed ----------
def _outline(s, n=720):
    if s['disc']: z = np.arange(n)*2*np.pi/n; return [np.array(s['disc'][:2])+s['disc'][2]*np.stack([np.cos(z), np.sin(z)], 1)]
    return [np.asarray(p, float) for p in s['rim']]


def gap(a, b):
    """distance of two solids; None if they overlap or one holds the other's inside"""
    A, B = _outline(a), _outline(b)
    if a['disc'] and b['disc']: d = np.hypot(a['disc'][0]-b['disc'][0], a['disc'][1]-b['disc'][1])-a['disc'][2]-b['disc'][2]; return d if d > 0 else None
    if a['disc'] or b['disc']:
        if b['disc']: a, b, A, B = b, a, B, A
        c = np.array(a['disc'][:2]); d = segd(c, *sides(B)).min(); r = d-a['disc'][2]; return r if r > 0 and solid_at([b], c)[0] < 0 else None
    (p, q), (r, s) = sides(A), sides(B); d = q[:, None]-p[:, None]; e = (s-r)[None]; w = r[None]-p[:, None]; x = lambda u, v: u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]
    k = x(d, e); k = np.where(k == 0, 1e-300, k); t = x(w, e)/k; u = x(w, d)/k
    if ((t > 0) & (t < 1) & (u > 0) & (u < 1)).any() or (solid_at([a], B[0][:1]) >= 0).any() or (solid_at([b], A[0][:1]) >= 0).any(): return None
    return float(min(segd(p, r, s).min(), segd(r, p, q).min()))


def check(sc, times=(0.,), least=1e-6):
    """list of faults (empty: allowed) and the smallest gap at each time. A free body is checked at its start only."""
    bad = []; G = []; W = sc['wall']; H = area(W['hull']); A = sum(area(r) for r in W['rooms'])
    if abs(H-A-sum(_cap(b, W['hull']) for b in W['blocks'])) > 1e-9: bad.append('rooms are not hull minus blocks')
    for s in sc['solids']:
        if not s['disc'] and abs(sum(area(p) for p in s['rim'])-sum(area(p) for p in s['conv'])) > 1e-9: bad.append('parts do not fill the outline')
        if not s['disc'] and min(area(p) for p in s['conv']) <= 0: bad.append('part not counter-clockwise')
    for t in times:
        S = placed(sc, pose(sc, t)); g = np.inf; ra, rb = sides(W['rooms'])
        for i, s in enumerate(S):
            for q in S[:i]:
                d = gap(s, q); g = min(g, -1 if d is None else d)
            O = _outline(s)
            if s['disc']: d = segd(s['disc'][:2], ra, rb).min()-s['disc'][2]; ok = d > 0 and any(inpoly(r, [s['disc'][:2]])[0] for r in W['rooms'])
            else:
                a, b = sides(O); d = min(segd(a, ra, rb).min(), segd(ra, a, b).min()); ok = any(inpoly(r, a).all() for r in W['rooms']) and not (solid_at([s], ra) >= 0).any() and not _cross(a, b, ra, rb)
            g = min(g, d if ok else -1)
        G.append(float(g))
        if g < least: bad.append('t = %g: overlap or gap under %g' % (t, least))
    return bad, G
    # every immersed rigid body leaves the volume of its room unchanged, and nothing fixed to the wall moves, so no motion here asks for a net flow


def _cross(p, q, r, s):
    d = (q-p)[:, None]; e = (s-r)[None]; w = r[None]-p[:, None]; x = lambda u, v: u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]; k = x(d, e); k = np.where(k == 0, 1e-300, k); t = x(w, e)/k; u = x(w, d)/k
    return bool(((t > 0) & (t < 1) & (u > 0) & (u < 1)).any())


def _cap(b, h):
    """area of convex b inside convex h"""
    P = np.asarray(b, float); P = P if area(P) > 0 else P[::-1]; h = np.asarray(h, float)
    for u, v in zip(h, np.roll(h, -1, 0)):
        f = (v[0]-u[0])*(P[:, 1]-u[1])-(v[1]-u[1])*(P[:, 0]-u[0]); o = []
        for i in range(len(P)):
            j = (i+1) % len(P)
            if f[i] >= 0: o.append(P[i])
            if f[i]*f[j] < 0: o.append(P[i]+(P[j]-P[i])*f[i]/(f[i]-f[j]))
        if len(o) < 3: return 0.
        P = np.array(o)
    return area(P)


# ---------- counting, same for both ----------
def held(K, sym=True):
    """stored numbers of a sparse matrix (entries over 1e-14 of the largest), half if symmetric"""
    a = np.abs(K.data); n = int((a > 1e-14*a.max()).sum()); return (n+K.shape[0])//2 if sym else n


def fill(K):
    """numbers in the factor of the whole system, and the operations to make it: one ordering for both codes, from the pattern alone.
    Pivoting is left out on purpose: a matrix with a zero block would be charged for the solver's pivots, not for its own size (its shifted form needs none)."""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    K = sp.csr_matrix(K); a = np.abs(K.data); d = np.sqrt(np.maximum(np.asarray(abs(K).max(1).todense()).ravel(), 1e-300)); r = np.repeat(np.arange(K.shape[0]), np.diff(K.indptr)); m = a/d[r]/d[K.indices] > 1e-14
    B = sp.csr_matrix((-np.ones(m.sum()), (r[m], K.indices[m])), K.shape); B = B+B.T; B.data[:] = -1.; B.setdiag(0); B.eliminate_zeros(); B = (B+sp.diags(1.+np.asarray(abs(B).sum(1)).ravel())).tocsc()
    lu = sl.splu(B, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); c = np.diff(lu.L.indptr); return dict(fill=int(lu.L.nnz), fillwork=float((c.astype(float)**2).sum()))


# ---------- does a code's answer have the right shape ----------
NEED = ('unknowns', 'matrix', 'solver', 'geo', 'fill', 'iters', 'touched', 'setup', 'patches', 'points', 'cells', 'hmin', 'warn', 'marks', 'how')


def test_rest(sc, r, pts):
    m = 3*nbody(sc)+nend(sc); b = [k for k in NEED+('R', 'u', 'vol') if k not in r]
    if not b:
        if np.shape(r['R']) != (m, m): b.append('R %s, wanted %s' % (np.shape(r['R']), (m, m)))
        elif np.linalg.eigvalsh(.5*(np.array(r['R'])+np.array(r['R']).T)).min() < -1e-9*np.abs(r['R']).max(): b.append('R takes work out of the fluid: sign?')
        if np.shape(r['u']) != (m, len(pts), 2): b.append('u %s' % (np.shape(r['u']),))
        if np.shape(r['vol'])[:1] != (m,): b.append('vol')
    return b


def test_path(sc, r, steps, pts, every=1):
    n, e = nbody(sc), nend(sc); b = [k for k in NEED+('t', 'pose', 'q', 'F', 'Q', 'K', 'Kw', 'Kd', 'D', 'P', 'vol', 'new', 'gone', 'u', 'tu') if k not in r]
    for k, s in dict(t=(steps,), pose=(steps, n, 3), q=(steps, n, 3), F=(steps, n, 3), Q=(steps, e), K=(steps,), Kw=(steps,), Kd=(steps,), D=(steps,), P=(steps,), vol=(steps,), new=(steps,), gone=(steps,)).items():
        if k in r and np.shape(r[k]) != s: b.append('%s %s, wanted %s' % (k, np.shape(r[k]), s))
    if 'u' in r and pts is not None and np.shape(r['u'])[1:] != (len(pts), 2): b.append('u')
    return b


# ---------- open example scenes, one or two a group: for building and for trying the interface; never scored ----------
def examples():
    room = lambda x=9., y=6.: wall(rect(0, 0, x, y)); o = []
    o.append(scene('film-disc', 'films', room(), [disc((4.3, 1.01), 1.)], probe=[(4.3, .005)]))
    o.append(scene('film-box', 'films', room(), [box((4.3, .84), 2.6, 1.6, 0.)], [dict(v=[1., 0., 0.])], 100., [(4.3, .02), (3.05, .02)], .6))
    o.append(scene('slot', 'slots', ledges(9, 6, [(4., 4.4, 2.8, 'low'), (4.1, 4.4, 3.1, 'up')]), [box((2.4, 3.), 1.2, 1.6, .3)], probe=[(4.25, 2.85)]))
    o.append(scene('edge', 'edges', room(), [poly([[-1, -.6], [1.2, -.4], [-.2, 1.1]], 0, (4.4, 3.1), .4)], [dict(v=[1., 0., .5])], 100., travel=.6))
    o.append(scene('fins', 'thin', ledges(9, 6, [(6., 6.05, 2.5, 'low')]), [comb((3.6, 3.), 3, .05, .5, 1., .2, .2), box((7.4, 3.6), .03, 1.8, .5, body=1)], probe=[(3.4, 2.6)]))
    o.append(scene('sealed', 'thin', ledges(9, 6, [(5., 5.05, 6., 'low')]), [box((3.8, 3.), 1.4, 1.6, 0.)], probe=[(5.3, 3.), (5.6, 4.)]))
    o.append(scene('closing', 'closing', room(), [box((4.3, .9), 1.5, 1.2, .1)], [dict(v=[0., -1., 0.])], 100., travel=.2))
    o.append(scene('birth', 'births', ledges(9, 6, [(5., 5.2, 2.55, 'low')]), [box((3.2, 3.3), 2.4, 1.2, 0.)], [dict(v=[1., 0., 0.])], 100., [(5.1, 2.62)], 1.))
    o.append(scene('long', 'long', room(), [box((4.5, 3.), 1.8, .5, .2)], [dict(v=[0., 0., 1.], a=[1.5, .8, 0.], om=.7, ph=0.)], 30., travel=9.))
    o.append(scene('rotor', 'rotor', wall(rect(0, 0, 9, 3), ends=[LEFT(3.), RIGHT(9., 3.)]), [rotor((4.5, 1.5), 4, .4, 1.4, .12, .1)], [dict(v=[0., 0., .7])], 30., [(4.5, .05)], 1.))
    o.append(scene('posts', 'posts', ledges(9, 6, [(4.5, 4.6, 2.3, 'low'), (4.5, 4.6, 2.4, 'up')]), [disc((3.6, 2.95), .55)], [dict(v=[1., 0., 0.])], 30., [(4.55, 2.35)], 1.9))
    o.append(scene('hole', 'many', room(), [frame((3.2, 3.), 2.6, 2.4, 1.6, 1.5, .3), disc((3.2, 3.), .4, 1), cup((6.6, 2.8), 1.6, 1.5, .15, .4, 2)], [dict(v=[.5, 0., 0.]), dict(v=[.5, 0., 0.]), dict(v=[-.5, 0., 0.])], 30., travel=.6))
    o.append(scene('open', 'many', wall(rect(0, 0, 9, 4), ends=[LEFT(4.), RIGHT(9., 4.)]), [disc((3., 1.4), .6), box((5.8, 2.6), 1.2, .5, .5, body=1), box((4.6, .8), .4, .4, .2, body=-1)], [dict(v=[1., 0., 0.]), dict(v=[0., 0., 1.])], 30., travel=.6))
    o.append(scene('fall', 'many', room(), [disc((4.2, .9), .5), box((4.6, 2.2), 1.4, .6, .2, body=1)], [dict(free=dict(mass=1., inertia=.12, load=[0., -1., 0.])), dict(free=dict(mass=1., inertia=.2, load=[0., -1., 0.]))], 1., travel=.3))
    o.append(scene('channel', 'control', wall(rect(0, 0, 9, 2), ends=[LEFT(2.), RIGHT(9., 2.)]), [disc((4.5, 1.), .3)]))      # sign control: unit pressure at end 0 drives fluid to +x, R[3, 3] > 0; pushing the disc to +x draws fluid in at end 0, R[3, 0] > 0
    o.append(dict(turned(o[2], .43), name='slot-turned')); o.append(dict(turned(o[9], -.3), name='rotor-turned'))
    return {s['name']: s for s in o}


if __name__ == '__main__':
    for k, s in examples().items():
        T = np.linspace(0, s['travel'], 9) if s['rho'] and not any(free(s)) else (0.,); X, c = points(s); print('%-10s %-8s faults %s least gap %.4g, %d bodies, %d ends, %d points, %d probes' % (k, s['group'], *(lambda a: (a[0] or 'none', min(a[1])))(check(s, T)), nbody(s), nend(s), len(X), (c < 0).sum()))
