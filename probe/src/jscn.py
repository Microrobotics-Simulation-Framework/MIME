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
def shape(d, n=160): return disc(1)[:0] if False else (d['R']*np.c_[np.cos(2*PI*np.arange(n)/n), np.sin(2*PI*np.arange(n)/n)] if 'R' in d else box(d['A'], d['H']))
def load(name, hard=0):
    d = dict(json.load(open('drawn.json'))[name]); d['rho'] *= 10 if hard else 1; return d
def march(d):
    q0 = np.array([*d['c'], d['th']]); V = np.array(d['V']); return dict(room=(8., 6.), rho=d['rho'], T=d['T'], V=V, bodies=[dict(kind='told', rest=shape(d))], pose=lambda t: q0+ramp(t)[0]*V, rate=lambda t: ramp(t)[1]*V)
