"""Scenes for plane flow with several materials. A scene is a plain dict (IFACE.md). All bodies are polygons; discs too (120 sides)."""
import math, numpy as np
W, H = 6., 4.5                                                         # plain room
def rot(P, t, c=(0, 0)): k, s = math.cos(t), math.sin(t); return (np.asarray(P, float)-c)@np.array([[k, s], [-s, k]])+c
def bar(cx, cy, L, t, ang=0.): return rot([[cx-L/2, cy-t/2], [cx+L/2, cy-t/2], [cx+L/2, cy+t/2], [cx-L/2, cy+t/2]], ang, (cx, cy))
def disc(cx, cy, r, n=120): a = -math.pi/2+2*math.pi*np.arange(n)/n; return np.stack([cx+r*np.cos(a), cy+r*np.sin(a)], 1)        # corner points at the four extremes
def arc(cx, cy, R, t, half, up=1, n=40):
    """bent sheet: part of a ring, thickness t, opening half the angle to each side of the lowest (up=1) or highest point"""
    a = -math.pi/2+np.linspace(-half, half, n+1); o = np.stack([(R+t/2)*np.cos(a), (R+t/2)*np.sin(a)], 1); i = np.stack([(R-t/2)*np.cos(a), (R-t/2)*np.sin(a)], 1)[::-1]; P = np.concatenate([o, i]); P = P if up > 0 else -P; return P+[cx, cy]
def elle(cx, cy, a, t): return np.array([[0, 0], [a, 0], [a, t], [t, t], [t, a], [0, a]], float)+[cx, cy]        # bent body with corners
def hexa(cx, cy, s=1.): return s*np.array([[-.9, .3], [.2, 0], [1.1, .5], [.8, 1.3], [-.3, 1.6], [-1., 1.]])+[cx, cy]
def drop(P, g): return P+[0, g-P[:, 1].min()]                          # lowest point at height g over the floor y = 0
def area(P): q = np.roll(P, -1, 0); return .5*float((P[:, 0]*q[:, 1]-P[:, 1]*q[:, 0]).sum())
def cen(P): q = np.roll(P, -1, 0); c = P[:, 0]*q[:, 1]-P[:, 1]*q[:, 0]; return ((P+q)*c[:, None]).sum(0)/(3*c.sum())
def mat(mu=1., lam=None, k=0., n=1., g0=.3, rho=1., rate=0.): return dict(mu=mu, lam=lam, k=k, n=n, g0=g0, rho=rho, rate=rate)
PLAIN = [[0, 0], [W, 0], [W, H], [0, H]]
INWARD = [[0, 0], [W, 0], [W, 2.2], [3, 2.2], [3, H], [0, H]]           # corner that sticks in at (3, 2.2)
def slot(w, t):
    x, m = W/2, .45*H; return [[0, 0], [x-t/2, 0], [x-t/2, m-w/2], [x+t/2, m-w/2], [x+t/2, 0], [W, 0], [W, H], [x+t/2, H], [x+t/2, m+w/2], [x-t/2, m+w/2], [x-t/2, H], [0, H]]
def loads(P, m, b, amp=1.):
    """unit loads on body b, as force an area f = f0 + A (x - c): push x, push y, spin; if it can deform: stretch, shear; if its volume can give: swell"""
    P = np.asarray(P); c = cen(P); s = amp/area(P); R = math.sqrt(area(P)); L = [([s, 0], 0*np.eye(2)), ([0, s], 0*np.eye(2)), ([0, 0], s/R*np.array([[0, -1], [1, 0]]))]
    if m['mu'] is not None: L += [([0, 0], s/R*np.diag([1, -1])), ([0, 0], s/R*np.array([[0, 1], [1, 0]]))]
    if m['mu'] is not None and m['lam'] is not None: L += [([0, 0], s/R*np.eye(2))]
    return [dict(body=b, f0=list(map(float, f)), A=np.asarray(A, float).tolist(), c=c.tolist()) for f, A in L]
def scene(name, room, bodies, open=(), fluid=None, a=0., given=None, extra=(), drive=(), th=.3, sh=(1.1, .7), tag='need', amp=1., noload=False):
    """bodies: [(polygon, material)]. th, sh: the whole scene is turned and shifted (the lattice is not)"""
    nb = len(bodies); given = given or [None]*nb; T = lambda P: (rot(P, th)+np.asarray(sh)); Lo = [] if noload else [l for b, (P, m) in enumerate(bodies) if given[b] is None for l in loads(T(P), m, b, amp)]
    return dict(name=name, tag=tag, room=T(room).tolist(), open=list(open), fluid=fluid or mat(), bodies=[dict(poly=T(P).tolist(), mat=m) for P, m in bodies], loads=Lo+list(extra), given=given, drive=list(drive), a=a, frame=(th, list(sh)))
def swell(P, m, r=1.): return (P, dict(m, rate=r/area(P)))               # volume rate r in all
# ---------------------------------------------------------------- open scenes, at rest
def openset():
    S = []; add = lambda *a, **k: S.append(scene(*a, **k)); mu1 = mat(1.); O = [1]                 # side 1 = right-hand end, open
    # S: a body that swells or shrinks (volume rate 1; the right-hand end is open)
    add('S1_disc_flat', PLAIN, [swell(drop(disc(3, 0, .35), .1), mu1)], O)
    add('S2_disc_corner', PLAIN, [swell(disc(.35+.1, .35+.12, .35), mu1)], O)
    add('S3_disc_inward', INWARD, [swell(disc(3-.3, 2.2-.3, .35), mu1)], O)                        # .074 from the corner
    add('S4_bar_flat', PLAIN, [swell(drop(bar(3, 0, 1.4, .2, .1), .1), mat(.1))], O)
    add('S5_bent_flat', PLAIN, [swell(drop(elle(2.5, 0, 1.2, .3), .1), mu1)], O)
    add('S6_bent_inward', INWARD, [swell(rot(elle(3-.4, 2.2-.4, 1.2, .3), 0), mu1)], O)            # the L lies round the corner, gap .1
    add('S7_pair_closed', INWARD, [swell(disc(2.7, 1.9, .35), mu1), swell(disc(1.2, 3.2, .3), mu1, -1.)])
    add('S8_bar_resists', PLAIN, [swell(drop(bar(3, 0, 1.4, .2, .1), .03), mat(1., lam=30.))], O)  # wants to swell, the film decides how much
    # T: soft sheets, 1.8 long. v = keeps its volume, c = can be squeezed
    add('T1v_free_1', PLAIN, [(bar(3, 2, 1.8, 1.), mat(1.))]); add('T1c_free_1', PLAIN, [(bar(3, 2, 1.8, 1.), mat(1., lam=3.))], O)
    for t, s in ((.2, 'p2'), (.05, 'p05')):
        add('T2v_free_'+s, PLAIN, [(bar(3, 2, 1.8, t), mat(10.))]); add('T2c_free_'+s, PLAIN, [(bar(3, 2, 1.8, t), mat(1., lam=3.))], O)
    add('T2c_closed_p05', PLAIN, [(bar(3, 2, 1.8, .05), mat(1., lam=3.))])                        # sealed room: only the inside of the sheet can change volume
    for g, s in ((.3, 'p3'), (.1, 'p1'), (.03, 'p03'), (.01, 'p01')): add('T3v_p2_gap_'+s, PLAIN, [(bar(3, g+.1, 1.8, .2), mat(1.))])
    add('T4v_p05_gap_p03', PLAIN, [(bar(3, .055, 1.8, .05), mat(10.))]); add('T4c_p05_gap_p1', PLAIN, [(bar(3, .125, 1.8, .05), mat(1., lam=3.))], O)
    add('T5v_lies_p2', PLAIN, [(bar(3, .1, 1.8, .2), mat(1.))]); add('T5c_lies_p05', PLAIN, [(bar(3, .025, 1.8, .05), mat(1., lam=3.))], O)
    add('T6v_edge_p2', PLAIN, [(drop(bar(3, 0, 1.8, .2, .5), 0.), mat(10.))])                      # one corner touches the floor
    add('T7v_bent_free', PLAIN, [(arc(3, 3, 1., .1, 1.), mat(10.))]); add('T7v_bent_gap_p03', PLAIN, [(drop(arc(3, 0, 1., .1, 1.), .03), mat(10.))]); add('T7c_bent_gap_p1', PLAIN, [(drop(arc(3, 0, 1., .1, 1.), .1), mat(1., lam=3.))], O)
    # M: one bar .35 thick, turned, gap .1; stiffness .01 to a million
    for e in (-2, -1, 0, 1, 2, 4, 6): add('M_1e%d' % e, PLAIN, [(drop(bar(3, 0, 1.4, .35, .25), .1), mat(10.**e))], tag='need' if e >= 0 else 'extreme')
    # P: porous block (drag k), Q: shear-dependent fluid
    for k in (10., 1e3, 1e5): add('P1_gap_1e%d' % round(math.log10(k)), PLAIN, [(hexa(3, .1), mat(1., k=k))])
    add('P2_lies', PLAIN, [(bar(3, .4, 1.8, .8), mat(1., k=1e3))])
    pr = [dict(side=11, p=10.)]; add('Q1_slot_p3', slot(.3, .5), [], [5, 11], mat(1., n=.5), extra=pr); add('Q1_slot_p05', slot(.05, .5), [], [5, 11], mat(1., n=.5), extra=[dict(side=11, p=100.)])
    add('Q2_disc_wall', PLAIN, [(drop(disc(3, 0, .5), .1), mat(None))], fluid=mat(1., n=.5), amp=10.); add('Q3_soft_wall', PLAIN, [(drop(bar(3, 0, 1.4, .35, .25), .1), mat(10.))], fluid=mat(1., n=.5), amp=10.)
    # J: three materials meet at points of the outline; C: two soft bodies touch
    A, B = bar(2.6, 1.9, .8, .4), bar(3.4, 1.9, .8, .4)
    add('J1_soft_stiff', PLAIN, [(A, mat(.1)), (B, mat(100.))]); add('J2_soft_rigid', PLAIN, [(A, mat(1.)), (B, mat(None))]); add('J3_soft_porous', PLAIN, [(A, mat(10.)), (B, mat(1., k=1e3))]); add('J4_squeezed_stiff', PLAIN, [(A, mat(1., lam=3.)), (B, mat(100.))], O)
    add('J5_stands_on_wall', PLAIN, [(bar(3, .4, .5, .8), mat(10.))])
    add('C1_flat', PLAIN, [(bar(2.8, .5, 1.6, .4), mat(1.)), (bar(3.4, .9, 1.4, .4), mat(100.))]); add('C2_corner', PLAIN, [(bar(3, .5, 1.6, .4), mat(1.)), (drop(bar(3.1, 0, 1., .4, .5), 0)+[0, .7], mat(10.))]); add('C3_gap_p01', PLAIN, [(bar(2.8, .5, 1.6, .4), mat(1.)), (bar(3.4, .91, 1.4, .4), mat(100.))])
    # K: controls, rigid
    for g, s in ((.1, 'p1'), (.01, 'p01'), (.001, 'p001')): add('K1_disc_gap_'+s, PLAIN, [(drop(disc(3, 0, .7, 480), g), mat(None))]); add('K2_box_gap_'+s, PLAIN, [(bar(3, g+.4, 1.6, .8), mat(None))])
    ex = ('S6_bent_inward', 'T4c_p05_gap_p1', 'T5c_lies_p05', 'T6v_edge_p2', 'T7c_bent_gap_p1', 'C2_corner', 'P1_gap_1e5', 'J4_squeezed_stiff', 'K2_box_gap_p001', 'K1_disc_gap_p001')
    for s in S: s['tag'] = 'extreme' if s['name'] in ex else s['tag']
    return {s['name']: s for s in S}
# ---------------------------------------------------------------- open marches: a list of scenes, one a step; the code never moves the bodies itself
def marches():
    M = {}
    def shrink(name, room, c, r0, rho=1., n=60, T=1., g=None, two=None):
        o = []; dt = T/n; lose = (1/3)*math.pi*r0**2
        for i in range(1, n+1):
            f = lambda t: .5*(1-math.cos(math.pi*t)); V0, V1 = (math.pi*r0**2-lose*f(x) for x in ((i-1)/n, i/n)); r = math.sqrt(V1/math.pi); y = np.asarray(c, float); P = disc(y[0], y[1], r) if g is None else drop(disc(y[0], 0, r), g)
            o.append(scene(name, room, [swell(P, mat(1., rho=rho), (V1-V0)/dt)], [1], mat(1., rho=rho), a=1/dt, noload=True))
        M[name] = o
    shrink('A1_shrink_inward', INWARD, (2.7, 1.9), .35); shrink('A2_shrink_flat', PLAIN, (3, 0), .35, g=.05); shrink('A3_shrink_corner', PLAIN, (.45, .47), .35)
    def carry(name, P, m, u, rho, n=48, step=1/24, extra=None):          # carried across the lattice at speed 1 along u; step: cells a time step
        u = np.asarray(u, float)/np.hypot(*u); o = []
        for i in range(1, n+1):
            Q = P+u*step*i
            g = [[*(rot([u], .3)[0]), 0.]] if m['mu'] is None else [None]; s = scene(name, PLAIN, [(Q, m)], fluid=mat(1., rho=rho), a=1/step, given=g, noload=True)
            if m['mu'] is not None: s['drive'] = [dict(l, f0=(20*rot([u], .3)[0]/area(Q)).tolist()) for l in loads(np.array(s['bodies'][0]['poly']), m, 0)[:1]]
            o.append(s)
        M[name] = o
    carry('B1_rigid_carried', bar(2, 1.6, 1.4, .5, .2), mat(None), (1, .35), 100.); carry('B2_soft_carried', bar(2, 1.6, 1.4, .3, .2), mat(10., rho=100.), (1, .35), 100.); carry('B3_sheet_by_wall', bar(2, .2, 1.4, .1), mat(10., rho=1.), (1, 0), 1.)
    o = []                                                               # nothing drives: a push for 6 steps, then 24 steps left alone; kinetic energy may only fall
    for i in range(30):
        s = scene('D1_left_alone', PLAIN, [(drop(bar(3, 0, 1.4, .2, .2), .1), mat(.1, rho=10.))], fluid=mat(1., rho=10.), a=20., noload=True); s['drive'] = [dict(loads(np.array(s['bodies'][0]['poly']), s['bodies'][0]['mat'], 0)[2], f0=[20., 5.])] if i < 6 else []; o.append(s)
    M['D1_left_alone'] = o
    o = []                                                               # soft bar moved in steps of 1e-3 cell over a lattice line, at rest: the answer may not step
    for i in range(24): o.append(scene('E1_small_moves', PLAIN, [(bar(2.4+1e-3*i, .4+4e-4*i, 1.4, .2, .1), mat(1.))]))
    M['E1_small_moves'] = o
    return M
# ---------------------------------------------------------------- points and rules for judging
def segd(X, P):
    e = np.roll(P, -1, 0)-P; o = np.full(len(X), 1e9)
    for a, b in zip(P, e): t = np.clip((X-a)@b/(b@b), 0, 1); o = np.minimum(o, np.hypot(*(X-a-t[:, None]*b).T))
    return o
def inpoly(X, P):
    P = np.asarray(P, float); c = np.zeros(len(X), bool)
    for a, b in zip(P, np.roll(P, -1, 0)): m = (a[1] > X[:, 1]) != (b[1] > X[:, 1]); c ^= m & (X[:, 0] < (b[0]-a[0])*(X[:, 1]-a[1])/(b[1]-a[1]+1e-300)+a[0])
    return c
def points(sc, d=.12):
    """even points over the room (not on a face), those in films and thin bodies among them by a second, finer band round each body"""
    R = np.array(sc['room']); lo, hi = R.min(0), R.max(0); g = lambda d, s: np.stack(np.meshgrid(np.arange(lo[0]+s*d, hi[0], d), np.arange(lo[1]+.7*s*d, hi[1], d), indexing='ij'), 2).reshape(-1, 2); X = g(d, .41); ok = lambda X, e: inpoly(X, R) & (segd(X, R) > e); X = X[ok(X, 1e-4)]; Y = g(d/3, .37); n = np.zeros(len(Y), bool)
    for b in sc['bodies']: n |= segd(Y, np.array(b['poly'])) < .2
    Y = Y[n]; Y = Y[ok(Y, 1e-4)] if len(Y) else Y; return X, Y
def width(P): P = np.asarray(P); q = np.roll(P, -1, 0); return 2*area(P)/float(np.hypot(*(q-P).T).sum())        # about the thickness
def within(P, m=700):
    """even points inside a body, off its outline by a tenth of its thickness, and the step for differences"""
    P = np.asarray(P); w = width(P); c = cen(P); u, _, v = np.linalg.svd(P-c, full_matrices=False); y = (P-c)@v.T; lo, hi = y.min(0), y.max(0); k = max(1., math.sqrt(m*(hi-lo)[1]/(hi-lo)[0])); n = (int(math.ceil(m/max(k, 8))), int(max(k, 8))); g = np.stack(np.meshgrid(*[lo[i]+(hi[i]-lo[i])*(np.arange(n[i])+.5)/n[i] for i in (0, 1)], indexing='ij'), 2).reshape(-1, 2)@v+c; return g[inpoly(g, P) & (segd(g, P) > .05*w)], 1e-3*w
def divergence(flow, P):
    """rate of volume at those points, a column each"""
    X, e = within(P); f = flow(np.concatenate([X+[e, 0], X-[e, 0], X+[0, e], X-[0, e]])).reshape(-1, 4, len(X), 2); return (f[:, 0, :, 0]-f[:, 1, :, 0]+f[:, 2, :, 1]-f[:, 3, :, 1])/(2*e)
def outline(P, m=8, eps=1e-7):
    """Gauss points just outside the outline, with normal x length: flux of v = volume rate"""
    P = np.asarray(P, float); G = {k: np.polynomial.legendre.leggauss(k) for k in (2, m)}; o = []; L = np.hypot(*(np.roll(P, -1, 0)-P).T); z = L.sum()/100
    for a, b, l in zip(P, np.roll(P, -1, 0), L):
        x, w = G[2 if l < z else m]; x = (x+1)/2; w = w/2; k = max(1, int(np.ceil(l/z))); c = np.linspace(0, 1, k+1) if k < 3 else .5-.5*np.cos(np.pi*np.linspace(0, 1, k+1)); n = np.array([b[1]-a[1], a[0]-b[0]])/l
        for p, q in zip(c[:-1], c[1:]): t = p+(q-p)*x; o.append(np.column_stack([a+t[:, None]*(b-a)+eps*n, w[:, None]*(q-p)*l*n]))
    return np.concatenate(o)
