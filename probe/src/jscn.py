"""jscn.py: a judge's scenes (plane, viscosity 1), read from drawn.json. load(name, hard) -> dict; march(d) -> room, rho, T, pose(t), rate(t). Kinds: gd/sd/td disc goes, turns, both; gb/sb/tb box the same; wb/wd one-step slide of a box, a disc over one cell"""
import json, math, numpy as np
from scene9 import box, ramp
PI = math.pi
def shape(d, n=160): return d['R']*np.c_[np.cos(2*PI*np.arange(n)/n), np.sin(2*PI*np.arange(n)/n)] if 'R' in d else box(d['A'], d['H'])
def load(name, hard=0): d = dict(json.load(open('drawn.json'))[name]); d['rho'] *= 10 if hard else 1; return d
def march(d):
    q0 = np.array([*d['c'], d['th']]); V = np.array(d['V']); return dict(room=tuple(d.get('room', (8., 6.))), rho=d['rho'], T=d['T'], V=V, bodies=[dict(kind='told', rest=shape(d))], pose=lambda t: q0+ramp(t)[0]*V, rate=lambda t: ramp(t)[1]*V)
