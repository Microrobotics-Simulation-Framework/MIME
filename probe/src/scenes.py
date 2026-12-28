"""Plane scenes for bodies in viscous fluid that carries its own momentum. Viscosity 1, cell of the codes = 1. numpy only.
SCENE dict(name, room [[x,y]..] counter-clockwise or ['disc',x,y,r], rho, T, start 'slow'|'rest', bodies [..]); plain JSON.
body  dict(shape polygon about the reference point (its centroid) counter-clockwise, or ['disc', r]; c [x,y] = where the CENTRE (reference point) is at t=0, never an end; th angle at t=0;
           told: V [vx,vy,spin], law ['on'] | ['ramp', tr] | ['on','stop',ts] | ['ramp',tr,'stop',ts];
           free: rb (density of body over fluid), V = speed at t=0, load [fx,fy,torque])
ramp: speed = V sin^2(pi t/(2 tr)) up to tr, then V.  stop: speed nought from ts on (at once).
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
        if t >= ts-1e-12: return f(ts)[0], (0. if t > ts-1e-12 else f(ts)[1])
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
    return S
def scene(n, rho):
    s = json.loads(json.dumps(table()[n])) if n in table() else fresh(*n.split('_')[1:]); s['rho'] = float(rho)
    for b in s['bodies']:
        if b.get('load') and b['load'][0] == 'rho': b['load'] = [rho*v for v in b['load'][1:]]
    for b in s['bodies']:
        if 'load' in b: b['load'] = [float(v) for v in b['load']]
    return s
