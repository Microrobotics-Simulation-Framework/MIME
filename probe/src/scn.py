"""fresh scenes drawn from the seed; gaps are smallest distances. Each: room, bodies (soft.Body), kinds, thickness, stiffness sets, loads, given"""
import numpy as np, soft
from soft import Body, graded, disc, rbox, Loop
from fem import segd
SEED = 1798316445
def rot(P, c, t): k, n = np.cos(t), np.sin(t); return (np.asarray(P)-c)@np.array([[k, n], [-n, k]])+c
def dist(P, Q): return min(segd(P, Q).min(), segd(Q, P).min())
def low(P, g): return np.array([0, g-P[:, 1].min()])
def onto(Q, P, d, g):
    """shift Q along d (from far) until it is g from P"""
    m = 0.
    for _ in range(4000):
        x = dist(Q-m*d, P)-g; m += x
        if x < 1e-13: break
    return -m*d
def bar(c, L, t, th, h, e, core=True):
    x0, y0 = c[0]-L/2, c[1]-t/2; f = lambda P: rot(P, np.array(c), th)
    return Body(f([[x0, y0], [x0+L, y0], [x0+L, y0+t], [x0, y0+t]]), f(graded(x0, y0, x0+L, y0+t, h/2, e)), 1., core=(tuple(c), max(L/2-t/2, 0), th) if core else None, c=c)
def side_nodes(a, b, d, e, q=1.6):
    """spacing e at both ends, growing to d; without the last point"""
    L = np.hypot(*(b-a)); s = [0.]; x = min(e, L/2)
    while s[-1]+x < L/2: s.append(s[-1]+x); x = min(x*q, d)
    s = np.array(s)
    if len(s) > 1: s = s*(L/2)/(s[-1]+x/2); s = np.unique(np.round(np.r_[s, L-s[1:]], 12))
    else: s = np.r_[0, L/2]
    return a+s[:, None]*(b-a)/L
def bent(A, B, C, t, h, e, core=None):
    """sheet with one bend: two convex pieces that share the joint's numbers (own addition; the claim's rule holds for convex bodies only)"""
    A, B, C = map(np.asarray, (A, B, C)); u, v = (B-A)/np.hypot(*(B-A)), (C-B)/np.hypot(*(C-B)); nu, nv = np.array([-u[1], u[0]]), np.array([-v[1], v[0]]); k = (nu+nv)/(1+nu@nv)*t/2
    K = [A-nu*t/2, B-k, C-nv*t/2, C+nv*t/2, B+k, A+nu*t/2]; S = [side_nodes(K[i], K[(i+1) % 6], h/2, e) for i in range(6)]; st = np.r_[0, np.cumsum([len(x) for x in S])]; Y = np.concatenate(S); m = len(Y); J = side_nodes(K[1], K[4], h/2, e)[1:]; nj = len(J); nd = 4*m+3*nj+nj+1; Z = np.r_[Y, J]
    r = lambda i: list(range(st[i], st[i+1])); jn = list(range(m, m+nj)); js = [(4*m+3*nj+i) for i in range(nj+1)]
    # node id -> its three numbers; side ids
    P_ = lambda i: i if i < m else 4*m+(i-m); V_ = lambda i, c: m+2*i+c if i < m else 4*m+nj+2*(i-m)+c
    l1 = r(0)+[st[1]]+jn+r(4)+r(5); s1 = [(3*m+i, 1) for i in r(0)]+[(i, 1) for i in js]+[(3*m+i, 1) for i in r(4)+r(5)]
    l2 = r(1)+r(2)+r(3)+[st[4]]+jn[::-1]; s2 = [(3*m+i, 1) for i in r(1)+r(2)+r(3)]+[(i, -1) for i in js[::-1]]; pc = []
    for l, s, g in ((l1, s1, [K[0], K[1], K[4], K[5]]), (l2, s2, [K[1], K[2], K[3], K[4]])):
        n = len(l); M = np.zeros((4*n, nd))
        for q, i in enumerate(l): M[q, P_(i)] = 1; M[n+2*q, V_(i, 0)] = 1; M[n+2*q+1, V_(i, 1)] = 1; M[3*n+q, s[q][0]] = s[q][1]
        pc.append((np.array(g), Z[l], M))
    b = Body(np.array(K), Y, 1., M=np.eye(4*m, nd), core=core, c=np.array(K).mean(0)); b.pieces = pc; return b
def local(b, L, th, kind='soft'):
    """push against the normal, slide along, bend, stretch (soft) | push, slide, spin (rigid)"""
    c = b.c; ax, no = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    def f(X):
        x = (X-c)@ax/L; y = (X-c)@no/L; o = np.ones(len(X)); v = lambda a, b_: a[None]*ax[:, None]+b_[None]*no[:, None]
        return np.stack([v(0*o, -o), v(o, 0*o), v(-y, x)] if kind == 'rigid' else [v(0*o, -o), v(o, 0*o), v(0*o, 1-3*x*x), v(x, 0*o)])
    return f
def join(fs):
    n = [len(f(np.zeros((1, 2)))) for f in fs]; st = np.r_[0, np.cumsum(n)]
    def F(X, k): o = np.zeros((st[-1], 2, len(X))); o[st[k]:st[k+1]] = fs[k](X); return o
    return F
def top(q): return lambda X: np.stack([0*X[:, 0], np.where(X[:, 1] > 4-1e-9, q*30*(X[:, 0]/7)**2*(1-X[:, 0]/7)**2/7, 0.)], 1)
def end(q, H): return lambda X: np.stack([np.where(X[:, 0] > 7-1e-9, q*30*(X[:, 1]/H)**2*(1-X[:, 1]/H)**2/H, 0.), 0*X[:, 0]], 1)
NAMES = ['thin', 'turned', 'steep', 'thick', 'unlikeA', 'unlikeB', 'rigdisc', 'rigbox', 'wedge', 'bent', 'swall', 'sslot', 'ssheet', 'sfilm', 'square', 'bsheet', 'btwo']
def scene(name, h, core='hand', e=None):
    """core: hand | none | a number that scales the side line's half length | r: turned by .2"""
    R = np.random.default_rng([SEED, NAMES.index(name)]); U = lambda a, b: float(R.uniform(a, b)); G = lambda a, b: float(np.exp(R.uniform(np.log(a), np.log(b)))); mu = lambda: round(G(.02, 1000), 3); off = np.array([U(0, 1), U(0, 1)])*h; H = 4.; S = dict(name=name, off=off, given=None, wall=None, rigid=[], swell=None)
    mus = [(.02,), (mu(),), (1000.,)]; two = [(.02, 1000.), (mu(), mu()), (1000., .02)]; ee = lambda t: e or (.05 if t < .4 else .1)
    if name in ('thin', 'turned', 'steep', 'thick'):
        t, L, th, g = dict(thin=lambda: (U(.05, .08), U(2, 3), U(-.05, .05), G(.03, .15)), turned=lambda: (U(.1, .2), U(2, 3), U(.1, .35), G(.02, .1)), steep=lambda: (U(.05, .3), U(1.5, 2.5), U(.5, 1.3), U(.3, 1)), thick=lambda: (U(.35, .5), U(1.5, 3), 0., G(.04, .3)))[name](); x = U(2.5, 4.5)
        b = bar((x, 2.), L, t, th, h, ee(t)); s = low(b.geo, g); b = bar((x, 2.+s[1]), L, t, th, h, ee(t)); S.update(bodies=[b], thick=[t], mus=mus, loads=join([local(b, L/2, th)]), what=dict(t=t, L=L, turn=th, gap=g))
    if name in ('unlikeA', 'sfilm'):        # disc under or over a soft bar
        t, L, th, g, g2, r = U(.1, .4), U(1.5, 2.5), U(-.2, .2), G(.02, .1), G(.03, .2), U(.4, .8); x = U(2.8, 4.2); th = 0. if name == 'sfilm' else th; D = lambda y, z: disc((z, y), r, 1., int(np.ceil(2*np.pi*r/(h/2)))); d = D(0, x); y = g-d.geo[:, 1].min(); d = D(y, x); d.c = np.array([x, y]); xb = x+U(-.3, .3)
        b = bar((xb, 3.9), L, t, th, h, ee(t)); s = onto(b.geo, d.geo, np.array([0, 1.]), g2); b = bar((xb, 3.9+s[1]), L, t, th, h, ee(t)); S.update(bodies=[d, b], thick=[r, t], mus=two, loads=join([local(d, r, 0.), local(b, L/2, th)]), what=dict(t=t, L=L, turn=th, gap_floor=g, gap_pair=g2, r=r))
        if name == 'sfilm': S['swell'] = 1; S['mus'] = [(1., 1.), (mu(), mu()), (.02, 1000.)]
    if name == 'unlikeB':                   # two bars, unlike in length and thickness, shifted, one turned
        t, L, t2, L2, th, g, g2 = U(.05, .15), U(2, 3), U(.25, .5), U(1, 1.6), U(.05, .3), G(.03, .2), G(.02, .15); x = U(2.8, 3.6); b = bar((x, g+t/2), L, t, 0., h, ee(t)); xb = x+U(.5, 1.1)
        q = bar((xb, 3.), L2, t2, th, h, ee(t2)); s = onto(q.geo, b.geo, np.array([0, 1.]), g2); q = bar((xb, 3.+s[1]), L2, t2, th, h, ee(t2)); S.update(bodies=[b, q], thick=[t, t2], mus=two, loads=join([local(b, L/2, 0.), local(q, L2/2, th)]), what=dict(t=t, L=L, t2=t2, L2=L2, turn2=th, gap_floor=g, gap_pair=g2))
    if name in ('rigdisc', 'rigbox'):       # soft bar, rigid neighbour above it
        t, L, g, g2, r, th = U(.1, .3), U(2, 3), G(.05, .3), G(.02, .1), U(.4, .8), U(.1, .7); x = U(2.8, 4.); b = bar((x, g+t/2), L, t, 0., h, ee(t)); xb = x+U(-.5, .9)
        mk = (lambda y: disc((xb, y), r, 1., int(np.ceil(2*np.pi*r/(h/2))))) if name == 'rigdisc' else (lambda y: bar((xb, y), 2*r, r, th, h, .05)); q = mk(2.8); s = onto(q.geo, b.geo, np.array([0, 1.]), g2); q = mk(2.8+s[1]); q.c = np.array([xb, 2.8+s[1]]); q = q.rigid(); S.update(bodies=[b, q], thick=[t, r], mus=[m+(None,) for m in mus], loads=join([local(b, L/2, 0.), local(q, r, 0., 'rigid')]), what=dict(t=t, L=L, gap_floor=g, gap_pair=g2, r=r, turn=th))
    if name == 'wedge':                     # soft triangle, sharp corners, near the floor
        a, b_, g, th = U(1.2, 2.2), U(.4, .9), G(.03, .15), U(-.4, .4); x = U(2.8, 4.); P = rot(np.array([[-a/2, 0], [a/2, 0], [U(-.4, .4)*a, b_]]), np.zeros(2), th); P = P+[x, 0]; P = P+low(P, g); Y = np.concatenate([side_nodes(P[i], P[(i+1) % 3], h/2, e or .05) for i in range(3)]); b = Body(P, Y, 1.); S.update(bodies=[b], thick=[b_/2], mus=mus, loads=join([local(b, a/2, th)]), what=dict(base=a, height=b_, turn=th, gap=g))
    if name == 'bent':
        t, L1, L2, k, g, th = U(.1, .25), U(1, 1.6), U(1, 1.6), U(.4, .9), G(.03, .15), U(-.2, .1); x = U(1.8, 2.8); A = np.array([0., 0]); B = A+L1*np.array([np.cos(th), np.sin(th)]); C = B+L2*np.array([np.cos(th+k), np.sin(th+k)]); s = low(bent(A, B, C, t, h, ee(t)).geo, g)+[x, 0]; A, B, C = A+s, B+s, C+s; a = np.arctan2(*(C-A)[::-1]); co = None if core in ('none',) else (tuple((A+C)/2-[0, .15*0]), np.hypot(*(C-A))/2, a); b = bent(A, B, C, t, h, ee(t), core=co); S.update(bodies=[b], thick=[t], mus=mus, loads=join([local(b, (L1+L2)/2, a)]), what=dict(t=t, L1=L1, L2=L2, bend=k, turn=th, gap=g))
    if name == 'bsheet':                    # the builder's own two scenes, his lattice place
        g = .03; b = bar((3.6, g+.1), 3., .2, 0., h, .05); S.update(bodies=[b], thick=[.2], mus=[(.1,), (1.,)], loads=join([local(b, 1.5, 0.)]), off=soft.OFF, what=dict(gap=g))
    if name == 'btwo':
        g = .01; B = [bar((2.9, y), 1.6, .5, 0., h, .1) for y in (1.05, 1.55+g)]
        def f(X, k): u = (1. if k else -1.)+0*X[:, 0]; o = 0*u; return np.stack([np.stack([o, -u]), np.stack([u, o]), np.stack([o, o-1]), np.stack([o, u*(1-3*((X[:, 0]-2.9)/.8)**2)])])
        S.update(bodies=B, thick=[.5, .5], mus=[(.1, .1), (1., 1.)], loads=f, off=soft.OFF, what=dict(gap=g))
    if name == 'square':                    # soft square: the side line shrinks to a point and may lie either way
        t, g = U(.5, .8), G(.03, .15); x = U(2.8, 4.); b = bar((x, g+t/2), t, t, 0., h, .1); S.update(bodies=[b], thick=[t], mus=mus, loads=join([local(b, t/2, 0.)]), what=dict(t=t, L=t, gap=g))
    if name in ('swall', 'sslot'):
        r, g, g2 = U(.5, 1), G(.02, .1), G(.03, .3); x = U(2.5, 4.); d = disc((x, 0.), r, 1., int(np.ceil(2*np.pi*r/(h/2)))); y = g-d.geo[:, 1].min(); d = disc((x, y), r, 1., int(np.ceil(2*np.pi*r/(h/2)))); d.c = np.array([x, y]); S.update(bodies=[d], thick=[r], mus=mus, loads=join([local(d, r, 0.)]), swell=1, what=dict(r=r, gap=g))
        if name == 'sslot': H = d.geo[:, 1].max()+g2; S['what']['gap_top'] = g2
    if name == 'ssheet':
        t, L, g = U(.1, .3), U(1.5, 2.5), G(.03, .15); x = U(2.8, 4.); b = bar((x, g+t/2), L, t, 0., h, ee(t)); S.update(bodies=[b], thick=[t], mus=mus, loads=join([local(b, L/2, 0.)]), swell=1, what=dict(t=t, L=L, gap=g))
    S['H'] = H; S['room'] = np.array([[0, 0], [7, 0], [7, H], [0, H]], float)
    if S['swell']: q = -soft.area(S['bodies'][0].geo); S['wall'] = end(q, H) if name == 'sslot' else top(q); S['given'] = dict(rate=-1., room=S['wall'])
    if core != 'hand':
        for b in S['bodies']:
            if core == 'none': b.core = None
            elif b.core and core == '90': b.core = (b.core[0], b.core[1], b.core[2]+np.pi/2)
            elif b.core and core == 'r': b.core = (b.core[0], b.core[1], b.core[2]+.2)
            elif b.core and core != 'none': b.core = (b.core[0], b.core[1]*float(core), b.core[2])
    return S
