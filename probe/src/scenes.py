"""random axis-aligned scenes: room polygon, solid polygons (counter-clockwise), moving ones; kinds D: slots, O: ordinary, H: other slots"""
import numpy as np


def R(x0, x1, y0, y1): return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def draw(kind, seed):
    r = np.random.default_rng([seed, sum(map(ord, kind)) * 7919 + len(kind)]); U = r.uniform; lg = lambda a, b: float(np.exp(U(np.log(a), np.log(b)))); w = lg(.004, .5); W, H = U(5, 6.5), U(4, 5.5); C = R(0, W, 0, H); info = dict(w=w)
    if kind == 'side':                       # piston in the room, slot w at one side, w2 at the other
        w2 = lg(.004, .5); y = U(1.2, 1.9); info['w2'] = w2; S, mv = [R(w, W - w2, y, y + U(.4, 1.3))], [0]
    elif kind == 'tgate':                    # as gate, thin film between the body and the slotted plate
        x = U(2., W - 2.4); y = U(1.2, 1.8); t = lg(.1, .8); e = lg(.05, .5); v = lg(.08, .5); g = lg(.0004, .02); S = [R(e, x, y, y + t), R(x + v, W - e, y, y + t)]; a = U(.6, 1.1); c = x + U(-.5, .5); z = y + t + g; S.append(R(c - a, c + a, z, z + U(.4, .8))); mv = [2]; info.update(w=g, v=v)
    elif kind == 'tcomb':                    # as comb, thinner films
        n = int(r.integers(2, 4)); v = lg(.08, .5); a = U(.3, .7); g = lg(.0004, .02); x = U(.8, 1.4); d = U(.4, 1.); P = [[x, g]]
        for i in range(n):
            P.append([x + a, g]); x += a
            if i < n - 1: P += [[x, g + d], [x + v, g + d], [x + v, g]]; x += v
        S, mv = [np.array(P + [[x, g + d + .5], [P[0][0], g + d + .5]])], [0]; info.update(w=g, v=v)
    elif kind == 'gate':                     # fixed plate across part of the room with a slot; a body moves near it
        x = U(1.8, W - 2.2); y = U(1.2, 1.8); t = lg(.05, .8); e = lg(.02, .5); S = [R(e, x, y, y + t), R(x + w, W - e, y, y + t)]; a = U(.6, 1.1); c = U(1.5, W - 1.5); z = y + t + lg(.05, .8); S.append(R(c - a, c + a, z, z + U(.4, .8))); mv = [2]; info.update(t=t, z=z - y - t)
    elif kind == 'comb':                     # teeth over a film, slots of their own width
        n = int(r.integers(2, 4)); v = lg(.08, .5); a = U(.3, .7); g = min(w, .1); x = U(.8, 1.4); d = U(.4, 1.); P = [[x, g]]
        for i in range(n):
            P.append([x + a, g]); x += a
            if i < n - 1: P += [[x, g + d], [x + v, g + d], [x + v, g]]; x += v
        S, mv = [np.array(P + [[x, g + d + .5], [P[0][0], g + d + .5]])], [0]; info.update(w=g, v=v)
    elif kind == 'hole':                     # wall with a hole, box pushed in the chamber below it
        x = U(1.5, W - 1.5); y = U(2., 2.6); t = lg(.05, .6); e = lg(.004, .05); S = [R(e, x, y, y + t), R(x + w, W - e, y, y + t), R(.8, W - U(.8, 1.8), .5, 1.2)]; mv = [2]; info.update(t=t, e=e)
    elif kind == 'box': c, y = U(1.6, W - 1.6), U(1.2, H - 1.8); S, mv = [R(c - U(.5, 1), c + U(.5, 1), y, y + U(.4, 1.1))], [0]
    elif kind == 'two':                      # two boxes, moderate gaps
        y = U(.6, 1.); x = U(.6, 1.); a = U(.9, 1.4); b = U(.5, 1.); S = [R(x, x + a, y, y + U(.6, 1.2)), R(x + a + b, min(x + a + b + U(.9, 1.3), W - .5), y + U(-.2, .8), y + U(1., 1.6))]; mv = [0, 1]
    elif kind == 'near':                     # box over a wall, film .05 to .4
        g = lg(.05, .4); c = U(1.8, W - 1.8); S, mv = [R(c - U(.6, 1.1), c + U(.6, 1.1), g, g + U(.5, 1.2))], [0]; info['w'] = g
    elif kind == 'plate': c, y = U(1.5, W - 1.5), U(1., 1.6); S, mv = [R(c - U(.05, .2), c + U(.05, .2), y, y + U(1., 1.8))], [0]
    elif kind == 'fins':                     # finned body in a tube of its width, held-out
        H = U(2.2, 3.); C = R(0, W, 0, H); n = 3; t = U(.12, .3); d = U(.3, .6); x = x0 = U(.9, 1.4); lo = []
        for i in range(n):
            lo += [[x, w], [x + t, w]]; x += t
            if i < n - 1: lo += [[x, H / 2 - .25], [x + d, H / 2 - .25]]; x += d
        S, mv = [np.array(lo + [[a, H - b] for a, b in lo[::-1]])], [0]
    elif kind == 'cup':                      # cup with a mouth w at the top, a loose box in it, held-out
        a = U(.12, .4); x = U(.9, 1.3); X = x + U(2.6, 3.2); y = U(.7, 1.); Y = y + U(1.6, 2.2); m = U(x + a + .5, X - a - .6); e = lg(.03, min(.4, Y - y - 2 * a - .6)); info['e'] = e; S = [np.array([[x, y], [X, y], [X, Y], [m + w, Y], [m + w, Y - a], [X - a, Y - a], [X - a, y + a], [x + a, y + a], [x + a, Y - a], [m, Y - a], [m, Y], [x, Y]]), R(x + a + .5, X - a - .5, y + a + e, y + a + e + .5)]; mv = [0, 1]
    elif kind == 'step':                     # stepped slot between two fixed blocks, piston above pushes through it, held-out
        x = U(1.8, W - 2.4); y = U(1., 1.5); k = U(.3, .6); s = U(.15, .5); q = .02; S = [np.array([[q, y], [x, y], [x, y + k], [x + s, y + k], [x + s, y + 2 * k], [q, y + 2 * k]]), np.array([[x + w, y], [W - q, y], [W - q, y + 2 * k], [x + s + w, y + 2 * k], [x + s + w, y + k - w], [x + w, y + k - w]])]; z = y + 2 * k + U(.4, .8); S.append(R(q, W - q, z, z + .5)); mv = [2]
    else: raise ValueError(kind)
    return C, S, mv, info


SLOT = ('side', 'gate', 'comb', 'hole', 'tcomb', 'tgate'); PLAIN = ('box', 'two', 'near', 'plate'); HELD = ('fins', 'cup', 'step')
