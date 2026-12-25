"""Held scenes: a cavity 9 by 6, one wall solid (number 0), bodies two to three units long."""
import numpy as np
from geom import Scene, Solid, rect, turn

D = rect(0, 0, 9, 6)


def wall(blocks=(), out=None, lines=()): return Solid(blocks, outline=[D if out is None else np.array(out, float)], lines=lines)


def make(name, g=.1):
    """scene and probe points."""
    B = lambda c, body=0, **k: Solid(c, body=body, **k)
    n, _, a = name.partition('_'); a = float(a) if a else None; pr = []
    if n == 'box': sc = Scene(D, [wall(), B([rect(3, g, 5.6, g + 1.6)])], [(4.3, g + .8)])
    elif n == 'tilt':
        q = turn(rect(3, 1, 5.6, 2.6), np.radians(a or 5), (4.3, 1.8)); q[:, 1] += g - q[:, 1].min(); sc = Scene(D, [wall(), B([q])], [q.mean(0)])
    elif n == 'chamber':
        o = [[0, 0], [3, 0], [3, 1.2], [3.3, 1.2], [3.3, 0], [5.7, 0], [5.7, 1.2], [6, 1.2], [6, 0], [9, 0], [9, 6], [0, 6]]
        sc = Scene(D, [wall([rect(3, -1, 3.3, 1.2), rect(5.7, -1, 6, 1.2)], o), B([rect(3.3, 1.2 + g, 5.7, 2 + g)])], [(4.5, 1.6 + g)])
    elif n == 'edge': sc = Scene(D, [wall(), B([rect(4.4, g, 4.4 + (a or .16), g + 2)])], [(4.48, 1 + g)])
    elif n == 'free': sc = Scene(D, [wall(), B([rect(4.4, 2, 4.4 + a, 4)])], [(4.4 + a / 2, 3)])        # blade far from every wall
    elif n == 'disc': sc = Scene(D, [wall(), B([], circ=[(4.3, 1 + g, 1.)])], [(4.3, 1 + g)])
    elif n == 'nook': sc = Scene(D, [wall(), B([], circ=[(1 + 3 * g, 1 + g, 1.)])], [(1 + 3 * g, 1 + g)])
    elif n == 'three':
        r = 1.; s = 2 * r + g; c = [(3.4, 2.), (3.4 + s, 2.), (3.4 + s / 2, 2 + s * 3 ** .5 / 2)]
        sc = Scene(D, [wall()] + [B([], i, circ=[(*q, r)]) for i, q in enumerate(c)], c); pr = [(3.4 + s / 2, 2 + s / 2 / 3 ** .5)]
    elif n == 'pair': sc = Scene(D, [wall(), B([rect(2, g, 4.2, g + 1.6)]), B([rect(4.2 + g, 2 * g, 6 + g, 2 * g + 1.2)], 1)], [(3.1, g + .8), (5.1 + g, 2 * g + .6)])
    elif n == 'stack': sc = Scene(D, [wall(), B([], circ=[(4.3, 1 + g, 1.)]), B([], 1, circ=[(4.3, 3 + 2 * g, 1.)])], [(4.3, 1 + g), (4.3, 3 + 2 * g)])
    elif n == 'spin': sc = Scene(D, [wall(), B([], circ=[(4.3, 3.1, a)])], [(4.3, 3.1)])
    elif n == 'bit': sc = Scene(D, [wall(), B([turn(rect(4.3 - a, 3.1 - a, 4.3 + a, 3.1 + a), .3, (4.3, 3.1))])], [(4.3, 3.1)])
    elif n == 'comb':                                               # three teeth a thick, slots a wide, pointing down
        t = a or .25; x = 3 + t * np.arange(6); y0, y1, y2 = g, g + 1, g + 1.6
        o = [[x[0], y0], [x[1], y0], [x[1], y1], [x[2], y1], [x[2], y0], [x[3], y0], [x[3], y1], [x[4], y1], [x[4], y0], [x[5], y0], [x[5], y2], [x[0], y2]]
        sc = Scene(D, [wall(), B([rect(x[0], y1, x[5], y2)] + [rect(x[i], y0, x[i + 1], y1 + .1) for i in (0, 2, 4)], outline=[np.array(o)])], [((x[0] + x[5]) / 2, y0 + 1)])
        pr = [((x[1] + x[2]) / 2, y0 + .02), ((x[1] + x[2]) / 2, y0 + .5)]
    elif n == 'mouth':                                              # wall ledge and fixed island with a slot a wide; box above
        o = [[0, 0], [9, 0], [9, 6], [0, 6], [0, 2.4], [4.4, 2.4], [4.4, 1.8], [0, 1.8]]
        sc = Scene(D, [wall([rect(-1, 1.8, 4.4, 2.4)], o), Solid([rect(4.4 + a, 1.8, 7.5, 2.4)]), B([rect(3.2, 3., 5.6, 4.2)])], [(4.4, 3.6)])
        pr = [(4.4 + a / 2, y) for y in (2.4, 2.1, 1.8)] + [(4.4 + a / 4, 2.4)]
    elif n == 'hole':                                               # one rigid body of two boxes with a slot a wide between them
        sc = Scene(D, [wall(), B([rect(2.6, 1.5, 4.2, 2.9)]), B([rect(4.2 + a, 1.5, 5.8 + a, 2.9)])], [(4.2 + a / 2, 2.2)]); pr = [(4.2 + a / 2, y) for y in (1.5, 2.2)]
    elif n == 'hole1':                                              # the same, named as ONE solid
        sc = make('hole_%g' % a)[0]; q = sc.solids; sc = Scene(D, [q[0], B(q[1].conv + q[2].conv)], sc.centres); pr = [(4.2 + a / 2, y) for y in (1.5, 2.2)]
    elif n == 'seal':                                               # a wall of no thickness from floor to roof, g away from the box
        sc = Scene(D, [wall(lines=[[4.5, 0, 4.5, 6]]), B([rect(4.5 - g - 1.4, 2, 4.5 - g, 3.6)])], [(3.8 - g, 2.8)]); pr = [(4.6, 2.8), (4.8, 3.6), (5.2, 2.)]
    elif n == 'seal0':                                              # its truth: the left room alone
        sc = make('seal', g)[0]; d = rect(0, 0, 4.5, 6); sc = Scene(d, [Solid(outline=[d]), sc.solids[1]], sc.centres)
    else: raise KeyError(name)
    return sc, np.array(pr, float).reshape(-1, 2)
