"""scenes drawn from a seed, small helpers"""
import math, json, numpy as np
r3 = lambda a: [float('%.3g' % x) for x in np.ravel(a)]
def turn(P, t, c=(0., 0.)): c = np.array(c); return (np.array(P, float)-c)@np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])+c
def area(P): q = np.roll(P, -1, 0); return .5*float((P[:, 0]*q[:, 1]-q[:, 0]*P[:, 1]).sum())
def cen(P): q = np.roll(P, -1, 0); c = P[:, 0]*q[:, 1]-q[:, 0]*P[:, 1]; return ((P+q)*c[:, None]).sum(0)/(3*c.sum())
def body(g, kind):
    L, B = g.uniform(1., 1.9), g.uniform(.5, 1.)
    if kind == 'box': P = [[0, 0], [L, 0], [L, B], [0, B]]
    if kind == 'bar': P = [[0, 0], [L, 0], [L, .2], [0, .2]]
    if kind == 'wedge': P = [[0, 0], [L, .1*B], [L*.9, B]]
    if kind == 'ell': a, b = g.uniform(.35, .6, 2); P = [[0, 0], [L, 0], [L, a*B], [b*L, a*B], [b*L, B*1.3], [0, B*1.3]]
    P = turn(P, g.uniform(0, 2*math.pi)); return P
class Scene:
    """one body, `gap` over the floor of a 5.5 x 3 room; everything turned; lattice shifted"""
    def __init__(s, seed, kind=None, gap=None):
        g = s.g = np.random.default_rng(seed); s.kind = kind or ['box', 'ell', 'wedge', 'bar'][seed % 4]; s.gap = gap or float(np.exp(g.uniform(np.log(.03), np.log(.4)))); P = body(g, s.kind); P += [2.75+g.uniform(-.5, .5)-(P[:, 0].min()+P[:, 0].max())/2, s.gap-P[:, 1].min()]; s.t = g.uniform(0, .75); s.room = turn([[0, 0], [5.5, 0], [5.5, 3.], [0, 3.]], s.t); s.P = turn(P, s.t); s.shift = g.uniform(0, 1, 2); s.c = cen(s.P)
def worst(A, B):
    """largest error of any mixture of loads: A against B, both symmetric energy tables"""
    import scipy.linalg as sl
    d = 1/np.sqrt(np.diag(B)); return float(abs(sl.eigh((A+A.T)/2*d*d[:, None], (B+B.T)/2*d*d[:, None])[0]-1).max())
def say(d): print(json.dumps(d), flush=True)
