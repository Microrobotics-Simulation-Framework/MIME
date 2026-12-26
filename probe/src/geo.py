"""scenes of thin bodies (no numba here: the reference code reads it too)"""
import numpy as np, iface
ROOM = iface.wall(iface.rect(0, 0, 9, 6)); C0 = np.array([4.3, 3.1])
def low(q, g):
    """put a solid so that its lowest point is g above the floor, x as given"""
    y = min(p[1] for r in q['rim'] for p in r); f = lambda p: [p[0], p[1]-y+g]; q['rim'] = [[f(p) for p in r] for r in q['rim']]; q['conv'] = [[f(p) for p in r] for r in q['conv']]; q['ref'] = f(q['ref']); return q
def make(s, g):
    b = iface.box; X = 4.3
    if s == 'plate': S = [b((X, 3), 2.4, .05)]
    elif s == 'foil': S = [b((X, 3), 2.4, .005)]
    elif s == 'half': S = [b((X, 3), 2.4, .5)]
    elif s == 'level': S = [b((X, 3), 2.4, 1.6)]
    elif s == 'tilt': S = [b((X, 3), 2.4, 1.6, .1)]
    elif s == 'tplate': S = [b((X, 3), 2.4, .05, .1)]
    elif s == 'slat': S = [b((X, 3), 2., .2, .3)]
    elif s == 'bar': S = [b((X, 3), .3, 2.)]
    elif s == 'comb': S = [iface.comb((X, 3), 4, .1, .5, 1.2, .1)]
    elif s == 'cup': S = [iface.cup((X, 3), 2., 1.4, .1)]
    elif s == 'mid2': S = [b((X, 2.8), 2.4, .05), b((X+.4, 2.8+.05+g), 2.4, .05, 0., 1)]; return iface.scene(s, 't', ROOM, S)
    elif s == 'two': S = [low(b((X, 3), 2.4, .05), g), low(b((X+.4, 3), 2.4, .05, 0., 1), g+.05+.4)]; return iface.scene(s, 't', ROOM, S)
    elif s == 'th': S = [b((X, 3.1), 2.4, g, .3)]; return iface.scene(s, 't', ROOM, S)
    elif s == 'up': S = [b((X, 3.1), g, 2.4, 0.)]; return iface.scene(s, 't', ROOM, S)
    elif s == 'open': S = [b((X, 3.1), 2.4, .05, g)]; return iface.scene(s, 't', ROOM, S)
    elif s in ('held', 'heldb'):
        import json, os; o = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), s+'.json')))[int(g)]; return iface.scene(s, 't', ROOM, [b((q[0], q[1]), q[2], q[3], q[4], i) for i, q in enumerate(o['B'])])
    else: raise ValueError(s)
    return iface.scene(s, 't', ROOM, [low(q, g) for q in S])
