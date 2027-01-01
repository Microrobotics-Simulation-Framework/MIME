"""scene11.py: scene10 with told speeds that JUMP (R11RAC). A scene's `jump`: {"t": tj, "kind": "stop"|"go"}.
stop: the smooth start, speed 1, and nought after tj. go: at rest until tj, speed 1 after it.
rate(t) at t = tj (within 1e-9) is the speed BEFORE the jump: a step that ends on the jump doesn't hold it, the next one does. rate.after(t): the speed just after t. rate.jumps: the jump's times. Places are exact."""
import numpy as np, scene10 as sc
from scene10 import load, push_mean, push, mass, gap, corners, ramp
def pose(d):
    j = d.get('jump')
    if not j: return sc.pose(d)
    q0, V, tj = np.array(d['q0'], float), np.array(d['move']['V'], float), j['t']
    return (lambda t: q0+ramp(min(t, tj))[0]*V) if j['kind'] == 'stop' else (lambda t: q0+max(t-tj, 0.)*V)
def rate(d):
    j = d.get('jump')
    if not j: f = sc.rate(d); f.after = f; f.jumps = []; return f
    V, tj = np.array(d['move']['V'], float), j['t']; stop = j['kind'] == 'stop'
    w = lambda t, on: (0. if on else ramp(t)[1]) if stop else (1. if on else 0.)
    f = lambda t: w(t, t > tj+1e-9)*V; f.after = lambda t: w(t, t > tj-1e-9)*V; f.jumps = [tj]; return f
