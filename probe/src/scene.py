"""scenes: a container polygon and solid polygons (counter-clockwise), flat faces and sharp edges"""
import math
import numpy as np


def rect(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def turn(P, a, c):
    s, k = math.sin(a), math.cos(a); Q = P - c
    return np.stack([k * Q[:, 0] - s * Q[:, 1], s * Q[:, 0] + k * Q[:, 1]], 1) + c


def scene(kind, g):
    """container, list of solids, indices of the solids that move"""
    if kind == 'plates':                     # two plates, faces overlapping by 1.6
        return rect(0, 7.2, 0, 5.4), [rect(1.6, 4.2, 1.8, 2.3), rect(2.6, 5.4, 2.3 + g, 2.8 + g)], [1]
    if kind.startswith('box'):               # box over the floor, tilted by so many degrees about its lowest corner
        a = math.radians(float(kind[3:] or 0)); P = rect(2.2, 4.8, g, g + 1.3)
        return rect(0, 7.0, 0, 5.0), [turn(P, a, P[0])], [0]
    if kind == 'edge':                       # thin plate on its edge
        return rect(0, 6.0, 0, 5.0), [rect(2.92, 3.08, g, g + 2.0)], [0]
    if kind == 'chamber':                    # box over a pit: closed by two edges against two edges, both gaps g
        e = g / math.sqrt(2); C = np.array([[2, 0], [4.4, 0], [4.4, 1.5], [6.4, 1.5], [6.4, 5], [0, 5], [0, 1.5], [2, 1.5]], float)
        return C, [rect(2 + e, 4.4 - e, 1.5 + e, 3.0 + e)], [0]
    if kind == 'nook':                       # box in the corner of floor and side wall, gaps g and 3 g
        return rect(0, 6.5, 0, 5.0), [rect(3 * g, 3 * g + 2.1, g, g + 1.4)], [0]
    if kind == 'blade':                      # very thin plate on its edge
        return rect(0, 6.0, 0, 5.0), [rect(2.99, 3.01, g, g + 2.0)], [0]
    if kind == 'gate':                       # two fixed plates end to end, a slot g between, a box moving above the slot at height 0.7
        return rect(0, 7.0, 0, 6.0), [rect(.8, 3.4, 1.7, 1.95), rect(3.4 + g, 6.1, 1.7, 1.95), rect(2.5, 4.5, 2.65, 3.6)], [2]
    if kind == 'pair':                       # two boxes side by side over the floor, all three gaps g, both move
        return rect(0, 7.5, 0, 4.5), [rect(1.9, 3.6, g, g + 1.1), rect(3.6 + g, 5.2 + g, g, g + 1.6)], [0, 1]
    if kind == 'plug':                       # box part way in a pit: two side films, a closed chamber below
        C = np.array([[2, 0], [4.4, 0], [4.4, 1.5], [6.4, 1.5], [6.4, 5], [0, 5], [0, 1.5], [2, 1.5]], float)
        return C, [rect(2 + g, 4.4 - g, .75, 2.65)], [0]
    if kind == 'far':                        # ordinary pose: g is a seed
        r = np.random.default_rng(int(g)); c = r.uniform([2.6, 2.6], [4.4, 3.4]); P = rect(c[0] - .8, c[0] + .8, c[1] - .5, c[1] + .5)
        return rect(0, 7.0, 0, 6.0), [turn(P, r.uniform(0, math.pi), c)], [0]
    if kind == 'slot':                       # box with a dead-end slot of width g open to the film below
        x = 3.5; return rect(0, 7.0, 0, 5.0), [np.array([[2.2, g], [x - g / 2, g], [x - g / 2, g + .9], [x + g / 2, g + .9], [x + g / 2, g], [4.8, g], [4.8, g + 1.4], [2.2, g + 1.4]])], [0]
    if kind == 'comb':                       # three teeth, slots of width g between them, over the floor at g
        w = .55; P = [[2.2, g]]; x = 2.2
        for i in range(3):
            P.append([x + w, g]); x += w
            if i < 2: P += [[x, g + .8], [x + g, g + .8], [x + g, g]]; x += g
        return rect(0, 7.0, 0, 5.0), [np.array(P + [[x, g + 1.3], [2.2, g + 1.3]])], [0]
    if kind == 'combw':                      # the comb with slots .25 wide whatever the gap
        w = .55; v = .25; P = [[2.2, g]]; x = 2.2
        for i in range(3):
            P.append([x + w, g]); x += w
            if i < 2: P += [[x, g + .8], [x + v, g + .8], [x + v, g]]; x += v
        return rect(0, 7.0, 0, 5.0), [np.array(P + [[x, g + 1.3], [2.2, g + 1.3]])], [0]
    if kind == 'dam':                        # bar across a channel, side gaps g / 20, one straight hole of width g through it: one body, two curves
        return rect(0, 5, 0, 5.), [rect(g / 20, 2.4 - g / 2, 2, 2.8), rect(2.4 + g / 2, 5 - g / 20, 2, 2.8)], [0, 1]
    if kind == 'cee':                        # ring shut but for a mouth of width g at the right, a loose box in it at g from the lower inner face
        a, b, m = .4, 1.3, 1.7 + g / 2; P = np.array([[2, .8], [4.6, .8], [4.6, 1.7 - g / 2], [4.2, 1.7 - g / 2], [4.2, 1.2], [2.4, 1.2], [2.4, 2.4], [4.2, 2.4], [4.2, m], [4.6, m], [4.6, 2.8], [2, 2.8]])
        return rect(0, 7.0, 0, 5.0), [P, rect(2.85, 3.75, 1.2 + g, 1.8 + g)], [0, 1]
    if kind == 'fins':                       # core with four fins below and above in a tube, clearance g, fins 0.25 thick and 0.25 apart
        y = 1.5; h = .75 - g; P = [[2.4, y - .25]]; n = 4; t = .25; x = 2.4; lo = []
        for i in range(n): lo += [[x, y - .25], [x, g], [x + t, g], [x + t, y - .25]]; x += 2 * t
        lo = [[2.4, g]] + lo[2:]; lo = lo[:-1]; hi = [[a, 3.0 - b] for a, b in lo][::-1]
        return rect(0, 6.0, 0, 3.0), [np.array(lo + hi)], [0]
    if kind == 'valve':                      # plug part way in a shut pit, slit g through it, side gaps g / 2; its two halves move as one body
        C = np.array([[2, 0], [4.4, 0], [4.4, 1.5], [6.4, 1.5], [6.4, 5], [0, 5], [0, 1.5], [2, 1.5]], float)
        a = np.array([[2 + g / 2, .75], [3.2 - g / 2, .75], [3.2 - g / 2, .9], [2.8, .9], [2.8, 2.65], [2 + g / 2, 2.65]])   # the slit is a mouth between two lips .15 thick, a chimney .8 wide above
        return C, [a, (a * [-1, 1] + [6.4, 0])[::-1]], [0, 1]
    raise ValueError(kind)
