"""Plane scenes for bodies in viscous fluid that carries its own momentum. Viscosity 1, cell of the codes = 1. numpy only.
SCENE dict(name, room [[x,y]..] counter-clockwise or ['disc',x,y,r], rho, T, start 'slow'|'rest', bodies [..]); plain JSON.
body  dict(shape polygon about the reference point (its centroid) counter-clockwise, or ['disc', r]; c [x,y] = where the CENTRE (reference point) is at t=0, never an end; th angle at t=0;
           told: V [vx,vy,spin], law ['on'] | ['ramp', tr] | ['on','stop',ts] | ['ramp',tr,'stop',ts];
           free: rb (density of body over fluid), V = speed at t=0, load [fx,fy,torque])
ramp: speed = V sin^2(pi t/(2 tr)) up to tr, then V.  stop: full speed up to and AT ts, nought after it (at once).
start 'slow': at t=0 the fluid has the slow (steady, massless) flow of the bodies' speeds; 'rest': fluid still, a told body with law 'on' starts at once.
FORCE = force and torque (about c) of the fluid on the body."""
import numpy as np, json
def rect(lx, ly): return [[-lx/2, -ly/2], [lx/2, -ly/2], [lx/2, ly/2], [-lx/2, ly/2]]
ROOM = [[0., 0.], [5., 0.], [5., 4.], [0., 4.]]
def told(shape, c, th, V, law): return dict(shape=shape, c=list(c), th=float(th), V=list(map(float, V)), law=law)
def free(shape, c, th, V, rb=1., load=(0, 0, 0)): return dict(shape=shape, c=list(c), th=float(th), V=list(map(float, V)), free=1, rb=float(rb), load=list(load))
def law(b, t):
    """share of V, and its integral"""
    L = b['law']; t = float(t); on = lambda t: (t, 1.)
    if L[0] == 'ramp':
        r = L[1]; f = lambda t: (t/2-r/(2*np.pi)*np.sin(np.pi*t/r), np.sin(np.pi*t/(2*r))**2) if t < r else (t-r/2, 1.)
    else: f = on
    if 'stop' in L:
        ts = L[L.index('stop')+1]
        if t >= ts-1e-12: return f(ts)[0], (0. if t > ts+1e-9 else f(ts)[1])
    return f(t)
def pose(b, t): s = law(b, t)[0]; return np.array([*b['c'], b['th']], float)+s*np.array(b['V'])
def rate(b, t): return law(b, t)[1]*np.array(b['V'])
def events(sc):
    e = [0.]
    for b in sc['bodies']:
        if 'law' in b and 'stop' in b['law']: e.append(b['law'][b['law'].index('stop')+1])
    return sorted(set(e))
def turned(shape, q):
    if shape[0] == 'disc': return ['disc', float(q[0]), float(q[1]), shape[1]]
    c, s = np.cos(q[2]), np.sin(q[2]); return (np.array(shape, float)@np.array([[c, s], [-s, c]])+np.array(q[:2])).tolist()
def mass(b, rho):
    if b['shape'][0] == 'disc': r = b['shape'][1]; a = np.pi*r*r; I = a*r*r/2
    else:
        p = np.array(b['shape'], float); q = np.roll(p, -1, 0); cr = p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1]; a = cr.sum()/2; I = (cr*((p**2).sum(1)+(p*q).sum(1)+(q**2).sum(1))).sum()/12
    m = b['rb']*rho; return np.diag([m*a, m*a, m*I])
BOX = rect(1.5, 1.); PLATE = rect(1.6, .1); SQ = rect(1., 1.)
def table():
    S = {}
    def add(n, T, bodies, start='rest', room=ROOM, what=''): S[n] = dict(name=n, room=room, T=T, start=start, bodies=bodies, what=what)
    on, ram = ['on'], ['ramp', .2]
    add('str', .6, [told(BOX, (2.35, 2.), 0, (1, 0, 0), on)], 'slow', what="box straight along the middle, from the slow flow (r6ate's scene: its x0=1.6 is the LEFT END, so centre 2.35)")
    add('lea', .6, [told(BOX, (1.6, 2.), 0, (1, 0, 0), on)], 'slow', what="the same from centre 1.6 (left end .85; r6nrg's scene; r6ate's code: x0=.85): box leaves the near wall, early force may have the other sign")
    add('sud', .6, [told(BOX, (2.35, 2.), 0, (1, 0, 0), on)], what='the same, started at once from rest')
    add('sof', .8, [told(BOX, (1.8, 2.), 0, (1, 0, 0), ram)], what='the same from rest, speed rising softly over .2')
    add('til', .8, [told(BOX, (1.9, 1.8), .5, (1, .2, 0), ram)], what='box turned by .5, off the middle, soft start, straight path')
    add('mov', .8, [told(BOX, (1.9, 1.8), .2, (.8, .2, 1.), ram)], what='box moving and turning together, soft start')
    add('spb', .6, [told(BOX, (2.4, 2.1), .1, (0, 0, 2.), ram)], what='box turning on the spot, soft start')
    add('spd', .6, [told(['disc', .8], (2.4, 2.1), 0, (0, 0, 2.), on)], what='disc turning on the spot, started at once from rest')
    add('frb', .6, [free(BOX, (2.2, 1.9), .1, (.6, .3, 1.6))], 'slow', what='free box as heavy as the fluid, pushed and spun, no load')
    add('frp', .6, [free(PLATE, (2.2, 1.9), .1, (.3, .5, 1.6))], 'slow', what='free plate 1.6 x .1, pushed and spun, no load')
    add('gra', .8, [free(BOX, (2.2, 1.9), .3, (0, 0, 0), 2., ('rho', 4., 1.2, 1.))], what='free box twice as heavy, pulled by a steady load from rest')
    for g in ('2', '05'):
        q = dict([('2', .2), ('05', .05)])[g]
        add('wa'+g, .8, [told(BOX, (1.8, .5+q), 0, (1, 0, 0), ram)], what='box sliding beside the floor, gap %g, soft start' % q)
        add('st'+g, .8, [told(BOX, (2.4, .5+q+.5), 0, (0, -1, 0), ['ramp', .2, 'stop', .6])], what='box pushed at the floor, stopped at once at time .6 with gap %g' % q)
    add('two', .8, [told(BOX, (1.25, 2.3), .2, (.9, 0, 0), ram), told(SQ, (3.7, 1.6), .4, (-.3, .2, .8), ram)], what='two boxes, both told, coming together')
    add('twf', .6, [told(BOX, (1.15, 2.3), .2, (1, 0, 0), ram), free(SQ, (3.3, 1.7), .4, (0, 0, 0))], what='told box pushes a free box of the fluid\'s density')
    add('rnd', .6, [told(['disc', 1.], (0, 0), 0, (0, 0, 2.), on)], room=['disc', 0., 0., 2.], what='control: disc turning in a round room (known answer)')
    add('sec', .6, [told(rect(2., 1.6), (2.4, 3.07), 0, (1, 0, 0), ['ramp', .4])], room=[[0., 0.], [8., 0.], [8., 6.], [0., 6.]], what='the middle section of the 3-D box scene')
    add('plt', .5, [told(rect(2.4, .1), (1.9, 2.07), 0, (1, 0, 0), ['on'])], room=[[0., 0.], [5., 0.], [5., 4.], [0., 4.]], what='thin plate started at once along itself')
    add('tny', .6, [told(rect(2., 1.6), (1.9, 2.07), 0, (1, 0, 0), ['ramp', .4])], room=[[0., 0.], [5., 0.], [5., 4.], [0., 4.]], what='the same in a small room')
    # ---- long runs (seat r7lng): body 4 cells wide, viscosity 1, speed about 1, motion along +x
    def sink(Ga, Re, rb, poly_, area, c, th): rho = Re/4; return rho, free(poly_, c, th, (0, 0, 0), rb, (area*Ga**2/(rho*64), 0, 0))
    el = np.array([[2*np.cos(t), np.sin(t)] for t in 2*np.pi*(np.arange(64)+.5)/64])*np.sqrt(np.pi/(32*np.sin(np.pi/32))); el = el.tolist(); D = ['disc', 2.]; long = lambda X, Y: [[0., 0.], [X, 0.], [X, Y], [0., Y]]
    for n, sh, ar, Ga, Re, rb, room, c, th, T in (('b17', D, 4*np.pi, 19.572, 17.3, 1.25, (96., 32.), (32., 16.), 0., 42.), ('b450', D, 4*np.pi, 276.79, 450., 1.5, (96., 32.), (32., 16.), 0., 44.),
        ('b450L', D, 4*np.pi, 276.79, 450., 1.5, (96., 32.), (32., 16.), 0., 72.),
        ('b17L', D, 4*np.pi, 19.572, 17.3, 1.25, (96., 32.), (32., 16.), 0., 66.), ('e25', el, 2*np.pi, 54.249, 25.5, 1.3, (104., 16.), (20., 8.), np.pi/4, 68.),
        ('c06', D, 4*np.pi, 3.6824, .635, 1.01, (100., 20.), (50., 10.), 0., 16.), ('c3', D, 4*np.pi, 8.2341, 2.97, 1.05, (100., 20.), (50., 10.), 0., 24.),
        ('e13', el, 2*np.pi, 31.321, 13., 1.1, (104., 16.), (20., 8.), np.pi/4, 68.), ('e34', el, 2*np.pi, 70.036, 33.8, 1.5, (104., 16.), (20., 8.), np.pi/4, 68.), ('e34L', el, 2*np.pi, 70.036, 33.8, 1.5, (184., 16.), (60., 8.), np.pi/4, 68.), ('e50', el, 2*np.pi, 99.045, 48., 2., (104., 16.), (20., 8.), np.pi/4, 68.)):
        r_, b_ = sink(Ga, Re, rb, sh, ar, c, th); add(n, T, [b_], room=long(*room), what='long: sinking body, published plane test'); S[n]['rho_own'] = r_
    add('td', 42., [told(D, (8., 7.6), 0, (1, 0, 0), ['ramp', 4.])], room=long(64., 16.), what='long: told disc, ten body lengths')
    add('tb', 42., [told(rect(4., 2.5), (8., 7.6), .35, (1, 0, 0), ['ramp', 4.])], room=long(64., 16.), what='long: told tilted box, ten body lengths')
    return S
# ---- shapes with rounded edges and squared-off balls (side 2 unless R given), name 'rnd_SHAPE_MOTION[_SIDE]'
def rsq(r, half=1.):
    """square of half side `half`, edges rounded by r (r = half: ball); pieces turn by less than .27 rad"""
    if r <= 0: return rect(2*half, 2*half)
    q = 8 if r >= .5*half else 6; a = (np.arange(q)+.5)/q*np.pi/2; o = []
    if r >= half: a = (np.arange(4*q)+.5)/(4*q)*2*np.pi; k = 1/np.cos(np.pi/(4*q))**.5; return (k*half*np.stack([np.cos(a), np.sin(a)], 1)).tolist()
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        t = np.linspace(0, np.pi/2, q+1)+k*np.pi/2; o += (np.array([sx, sy])*(half-r)+r*np.stack([np.cos(t), np.sin(t)], 1)).tolist()
    return o
def sqb(n, half=1., m=32):
    """|x|^n + |y|^n = 1, corners of the outline at equal turning of its normal"""
    a = np.arange(m)*2*np.pi/m+np.pi/m; c, s = np.cos(a), np.sin(a); p = 1/(n-1.); x = np.sign(c)*abs(c)**p; y = np.sign(s)*abs(s)**p; k = (abs(x)**n+abs(y)**n)**(-1./n); return (half*np.stack([x*k, y*k], 1)).tolist()
def shape(z, half=1.):
    """first piece: the level one at the bottom (body's axes = lattice axes at turn 0)"""
    p = np.array(sqb(float(z[1:]), half) if z[0] == 's' else rsq(float(z[1:])/100*half, half)); e = np.roll(p, -1, 0)-p; k = int(np.argmin(abs(np.arctan2(e[:, 1], e[:, 0])))); return np.roll(p, -k, 0).tolist()
def family(z, mo, half='1'):
    H = float(half); p = shape(z, H); ram = ['ramp', .4]; room = [[0., 0.], [5.*H, 0.], [5.*H, 4.*H], [0., 4.*H]]
    b = told(p, (1.9*H, 2.07*H), 0, (1, 0, 0), ram) if mo == 'st' else told(p, (2.4*H, 2.07*H), 0, (0, 0, 1./H), ram)
    return json.loads(json.dumps(dict(name='rnd_%s_%s_%s' % (z, mo, half), room=room, T=.5, start='rest', bodies=[b], what='family of shapes')))
def scene(n, rho):
    s = family(*n.split('_')[1:]) if n[:4] == 'rnd_' else json.loads(json.dumps(table()[n])) if n in table() else fresh(*n.split('_')[1:]); rho = s.pop('rho_own', rho); s['rho'] = float(rho)
    for b in s['bodies']:
        if b.get('load') and b['load'][0] == 'rho': b['load'] = [rho*v for v in b['load'][1:]]
    for b in s['bodies']:
        if 'load' in b: b['load'] = [float(v) for v in b['load']]
    return s


# ---------- fresh scenes: name 'fresh_KIND_SEED', the seed drawn by the scorer after the freeze ----------
KINDS = ('mov', 'spb', 'frb', 'frp', 'wal', 'stp', 'two')
def _gap(P, Q):
    d = lambda x, a, b: np.hypot(*(x-a-np.clip(((x-a)@(b-a))/((b-a)@(b-a)), 0, 1)*(b-a))); P, Q = np.array(P), np.array(Q); return min([d(x, Q[i], Q[(i+1) % len(Q)]) for x in P for i in range(len(Q))]+[d(x, P[i], P[(i+1) % len(P)]) for x in Q for i in range(len(P))])
def least(sc, n=17):
    """least gap of told bodies from walls and from each other over the path (free ones: at their start, less 1.2 x speed x time)"""
    o = 9.; m = np.array(sc['room']).min(0), np.array(sc['room']).max(0)
    for t in np.linspace(0, sc['T'], n):
        P = [turned(b['shape'], pose(b, t) if 'law' in b else [*b['c'], b['th']]) for b in sc['bodies']]
        for p, b in zip(P, sc['bodies']): o = min(o, (np.array(p)-m[0]).min()-(0 if 'law' in b else 1.2*t*np.hypot(*b['V'][:2])), (m[1]-np.array(p)).min()-(0 if 'law' in b else 1.2*t*np.hypot(*b['V'][:2])))
        if len(P) > 1: o = min(o, _gap(*P))
    return o
def fresh(kind, seed):
    r = np.random.default_rng([KINDS.index(kind), int(seed)]); u = lambda a, b: round(float(r.uniform(a, b)), 3)
    for q in range(1000):
        lx = u(1.1, 1.7); b = rect(lx, u(.7, 1.1)); hy = b[2][1]; ram = ['ramp', u(.15, .3)]; W, H = u(4.4, 5.4), u(3.6, 4.4); room = [[0., 0.], [W, 0.], [W, H], [0., H]]; g = .3; st = 'rest'; T = .8
        if kind == 'mov': a = u(-3.1, 3.1); v = u(.6, 1.); B = [told(b, (u(1.4, W-1.4), u(1.3, H-1.3)), u(-1.5, 1.5), (v*np.cos(a), v*np.sin(a), u(-1.2, 1.2)), ram)]
        elif kind == 'spb': T = .6; B = [told(b, (u(1.4, W-1.4), u(1.3, H-1.3)), u(-1.5, 1.5), (0, 0, u(1.4, 2.2)*r.choice([-1, 1])), ram)]
        elif kind in ('frb', 'frp'): T = .6; a = u(-3.1, 3.1); v = u(.4, .8); st = 'slow'; B = [free(b if kind == 'frb' else rect(u(1.3, 1.7), u(.08, .15)), (u(1.6, W-1.6), u(1.5, H-1.5)), u(-1.5, 1.5), (v*np.cos(a), v*np.sin(a), u(1., 2.)*r.choice([-1, 1])), u(.7, 2.))]
        elif kind == 'wal': gg = u(.05, .25); g = gg-1e-9; B = [told(b, (u(1.2, 1.6), hy+gg), 0, (u(.7, 1.1), 0, 0), ram)]
        elif kind == 'stp': gg = u(.05, .25); g = gg-1e-9; v = u(.7, 1.1); ts = u(.5, .6); ts = round(round(ts/.05)*.05, 2); B = [told(b, (u(1.4, W-1.4), hy+gg+v*(ts-ram[1]/2)), 0, (0, -v, 0), ram+['stop', ts])]
        else: B = [told(b, (u(1.1, 1.5), u(1.3, H-1.3)), u(-.5, .5), (u(.6, 1.), 0, 0), ram), told(SQ, (u(3.1, W-1.), u(1.2, H-1.2)), u(-.8, .8), (-u(.1, .5), u(-.3, .3), u(-1., 1.)), ram)]; g = .15
        s = dict(name='fresh_%s_%s' % (kind, seed), room=room, T=T, start=st, bodies=B, what='fresh '+kind)
        if least(s) >= g: return json.loads(json.dumps(s))
    raise ValueError('no scene')


def reynolds(sc):
    """by the length along the motion: each body's largest of density x speed x its extent along the speed, and density x |spin| x (half diagonal)^2"""
    o = []
    for b in sc['bodies']:
        p = np.array(b['shape'], float) if b['shape'][0] != 'disc' else b['shape'][1]*np.array([[1, 0], [-1, 0]]); a = b['th']; V = np.array(b['V']); v = np.hypot(*V[:2]); d = V[:2]@np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])/max(v, 1e-9)
        o.append(max(sc['rho']*v*(np.ptp(p@d) if b['shape'][0] != 'disc' else 2*b['shape'][1]), sc['rho']*abs(V[2])*(p**2).sum(1).max()))
    return o
