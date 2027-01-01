"""scene11.py: scene10 with told speeds that JUMP (R11RAC). A scene's `jump`: {"t": tj, "kind": "stop"|"go"}.
stop: the smooth start, speed 1, and nought after tj. go: at rest until tj, speed 1 after it.
rate(t) at t = tj (within 1e-9) is the speed BEFORE the jump: a step that ends on the jump doesn't hold it, the next one does. rate.after(t): the speed just after t. rate.jumps: the jump's times. Places are exact."""
import numpy as np, scene10 as sc
from scene10 import load, push_mean, push, mass, gap, corners, ramp
def more(d):
    """R11SIS: told speeds with a shake (a x V x sin, from t0 on) or a short pulse (a x V x sin squared, t0 to t0 + w): (speed factor, way factor)"""
    s, p = d.get('shake'), d.get('pulse')
    if s: w = 2*np.pi/s['period']; return (lambda t: s['a']*np.sin(w*max(t-s['t0'], 0.))), (lambda t: s['a']*(1-np.cos(w*max(t-s['t0'], 0.)))/w)
    if p: c = lambda t: min(max(t-p['t0'], 0.), p['w']); return (lambda t: p['a']*np.sin(np.pi*c(t)/p['w'])**2), (lambda t: p['a']*(c(t)/2-p['w']/(4*np.pi)*np.sin(2*np.pi*c(t)/p['w'])))
def pose(d):
    j = d.get('jump')
    if more(d): f = sc.pose(d); V = np.array(d['move']['V'], float); m = more(d)[1]; return lambda t: f(t)+m(t)*V
    if not j: return sc.pose(d)
    q0, V, tj = np.array(d['q0'], float), np.array(d['move']['V'], float), j['t']
    return (lambda t: q0+ramp(min(t, tj))[0]*V) if j['kind'] == 'stop' else (lambda t: q0+max(t-tj, 0.)*V)
def rate(d):
    j = d.get('jump')
    if more(d): g = sc.rate(d); V = np.array(d['move']['V'], float); m = more(d)[0]; f = lambda t: g(t)+m(t)*V; f.after = f; f.jumps = []; return f
    if not j: f = sc.rate(d); f.after = f; f.jumps = []; return f
    V, tj = np.array(d['move']['V'], float), j['t']; stop = j['kind'] == 'stop'
    w = lambda t, on: (0. if on else ramp(t)[1]) if stop else (1. if on else 0.)
    f = lambda t: w(t, t > tj+1e-9)*V; f.after = lambda t: w(t, t > tj-1e-9)*V; f.jumps = [tj]; return f
