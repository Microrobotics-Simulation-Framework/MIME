"""jscn.py: scenes of one judge, plane, room 8 x 6, viscosity 1. draw(seed) -> {name: dict}; a scene file holds them, no seed goes out.
march(d) -> as scene9.march: rho, T, pose(t), rate(t), rest. Kinds: gd disc on a slant, gb tilted box on a slant, tb box that travels and turns, sb box that turns from a tilt, sd disc that turns."""
import json, math, sys, numpy as np
from scene9 import box, disc, ramp
PI = math.pi
def draw(seed):
    r = np.random.default_rng(seed); u = r.uniform; D = {}
    for k in ('gd', 'gb', 'tb', 'sb', 'sd'):
        c = np.array([4.15+u(-.3, .3), 3.02+u(-.12, .12)]); s = u(1281, 2000); a = u(0, 2*PI); th = 0.
        if k[1] == 'd': R = u(.62, .85); b = dict(R=R); L2 = R*R
        else: A, H = u(1.6, 2.2), u(1.2, 1.7); b = dict(A=A, H=H); L2 = A*H/4; th = u(.1, PI/2-.1)
        w = 0. if k[0] == 'g' else float(np.sign(u(-1, 1)))*(1. if k[0] == 's' else u(.4, 1.)); V = [0., 0.] if k[0] == 's' else [math.cos(a), math.sin(a)]; c = c-np.array(V)*.25
        D[k] = {**b, 'c': [round(float(v), 6) for v in c], 'th': round(float(th), 6), 'V': [round(float(v), 6) for v in (*V, w)], 'rho': round(float(s*.05/L2), 4), 'T': .6}
    for k in ('wb', 'wd'):                         # one-step slides over one cell: tilted box, disc; way = direction of the slide and of the speed
        a = u(0, 2*PI); s = u(1281, 2000); c = np.array([4.15+u(-.3, .3), 3.05+u(-.2, .2)])-.5*np.array([math.cos(a), math.sin(a)]); b = dict(R=u(.62, .85)) if k == 'wd' else dict(A=u(1.6, 2.2), H=u(1.2, 1.7)); L2 = b['R']**2 if k == 'wd' else b['A']*b['H']/4
        D[k] = {**b, 'c': [round(float(v), 6) for v in c], 'th': 0. if k == 'wd' else round(float(u(.1, PI/2-.1)), 6), 'way': round(float(a), 6), 'rho': round(float(s*.05/L2), 4)}
    return D
def shape(d, n=160): return np.array(d['P']) if 'P' in d else disc(1)[:0] if False else (d['R']*np.c_[np.cos(2*PI*np.arange(n)/n), np.sin(2*PI*np.arange(n)/n)] if 'R' in d else box(d['A'], d['H']))
def load(name, hard=0):                          # names of the second draw begin with n
    d = dict(json.load(open({'n': 'drawn2.json', 'v': 'drawn3.json'}.get(name[0], 'drawn.json')))[name[1:] if name[0] in 'nv' else name]); d['rho'] *= 10 if hard else 1; return d
def march(d):
    q0 = np.array([*d['c'], d['th']]); V = np.array(d['V']); return dict(room=tuple(d.get('room', (8., 6.))), rho=d['rho'], T=d['T'], V=V, bodies=[dict(kind='told', rest=shape(d))], pose=lambda t: q0+ramp(t)[0]*V, rate=lambda t: ramp(t)[1]*V)
def draw2(seed):
    """scenes for the new builds: the same kinds afresh; fb, fd: along the floor at a small gap, the box tilted a little; lb: a box in line with the room's grid, faces on or near its lines, travelling along it; sL, gL: long runs (t = 3)"""
    D = draw(seed); r = np.random.default_rng([seed, 2]); u = r.uniform
    A, H, th, g = u(1.6, 2.2), u(1.2, 1.7), float(u(.02, .15)*np.sign(u(-1, 1))), float(np.exp(u(math.log(.02), math.log(.12)))); P = box(A, H)@np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]]); D['fb'] = dict(A=A, H=H, c=[round(float(3.9+u(-.2, .2)), 6), round(float(g-P[:, 1].min()), 6)], th=round(th, 6), V=[1., 0., 0.], rho=round(float(u(1281, 2000)*.05/(A*H/4)), 4), T=.6, gap=g)
    R, g = u(.62, .85), float(np.exp(u(math.log(.02), math.log(.12)))); D['fd'] = dict(R=R, c=[round(float(3.9+u(-.2, .2)), 6), round(R+g, 6)], th=0., V=[1., 0., 0.], rho=round(float(u(1281, 2000)*.05/R**2), 4), T=.6, gap=g)
    A, H = [2., 1.5][int(u() < .5)], [1.5, 1.][int(u() < .5)]; D['lb'] = dict(A=A, H=H, c=[3.5+A/2-.5, 2.5+H/2], th=0., V=[1., 0., 0.], rho=round(float(u(1281, 2000)*.05/(A*H/4)), 4), T=.6)
    D['sL'] = dict(D['sb'], T=3.); D['gL'] = dict(D['gd'], c=[4.5, 3.+float(u(-.1, .1))], V=[1., 0., 0.], T=3., room=[12., 6.]); D['bL'] = dict(D['gb'], c=[4.5, 3.+float(u(-.1, .1))], V=[1., 0., .5], T=3., room=[12., 6.]); return D
def draw3(seed):
    """a room of 12 x 12, so that no wall's weight reaches and room functions come and go: iB box in line with the grid, tB tilted box that also turns, dB disc; to t = 1.5"""
    r = np.random.default_rng([seed, 3]); u = r.uniform; D = {}
    for k in ('iB', 'tB', 'dB'):
        a = 0. if k == 'iB' else u(0, 2*PI); s = u(1281, 2000); b = dict(R=u(.62, .85)) if k == 'dB' else dict(A=u(1.6, 2.2), H=u(1.2, 1.7)); L2 = b['R']**2 if k == 'dB' else b['A']*b['H']/4; V = [math.cos(a), math.sin(a), 0. if k != 'tB' else u(.4, 1.)]; D[k] = {**b, 'c': [round(float(6+u(-.3, .3)-.7*V[i]), 6) for i in (0, 1)], 'th': 0. if k != 'tB' else round(float(u(.1, 1.47)), 6), 'V': [round(float(v), 6) for v in V], 'rho': round(float(s*.05/L2), 4), 'T': 1.5, 'room': [12., 12.]}
    return D

def draw4(seed):
    """sharp outlines neither disc nor box: a triangle gliding, the same turning, a crooked four-sided body doing both"""
    r = np.random.default_rng([seed, 4]); u = r.uniform; D = {}
    def out(n, wob, lo, hi):
        a = 2*PI*np.arange(n)/n+u(-wob, wob, n); P = u(lo, hi, n)[:, None]*np.c_[np.cos(a), np.sin(a)]; Q = np.roll(P, -1, 0); k = P[:, 0]*Q[:, 1]-Q[:, 0]*P[:, 1]; A = k.sum()/2; return P-((P+Q)*k[:, None]).sum(0)/(6*A), A
    T, q = out(3, .3, .95, 1.25), out(4, .3, .8, 1.2)
    for k, (P, A), w in (('gt', T, 0), ('st', T, 1), ('tq', q, 2)):
        a = u(0, 2*PI); V = [0. if w == 1 else math.cos(a), 0. if w == 1 else math.sin(a), 0. if w == 0 else (1. if w == 1 else u(.4, 1.))]
        D[k] = dict(P=np.round(P, 6).tolist(), c=[round(float((4, 3)[i]-.25*V[i]+u(-.1, .1)), 6) for i in (0, 1)], th=round(float(u(0, 2*PI)), 6), V=[round(float(v), 6) for v in V], rho=round(float(u(1281, 2000)*.05/(A/PI)), 4), T=.6)
    return D
