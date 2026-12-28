"""Attack scenes from a seed: FAM:SEED. Own shapes and places, not the bench's generator."""
import math, numpy as np, mscene as ms
from mscene import rot, mat, scene, area, segd, PLAIN, swell
R0 = np.array(PLAIN, float)
def hull(r, n, a, b):
    """random convex body: points on an ellipse, turned"""
    while True:
        t = np.sort(r.uniform(0, 2*math.pi, n)); g = np.diff(np.r_[t, t[0]+2*math.pi])
        if g.min() > .5 and g.max() < 2.6: return rot(np.stack([a*np.cos(t), b*np.sin(t)], 1), r.uniform(0, math.pi))
def ell(a, b, t, n=100): s = np.arange(n)*2*math.pi/n; return rot(np.stack([a*np.cos(s), b*np.sin(s)], 1), t)
def low(P, x, g): P = P-P.mean(0); return P+[x, g-P[:, 1].min()]
def corner(P, g):
    """into the left lower corner: distance g to both walls"""
    return P-P.min(0)+[g, g]
class Old:
    """an old flow: curl of a smooth potential that dies at the walls, plus nothing"""
    def __init__(s, sc, r, size=1.): s.th, s.sh = sc['frame']; s.c = r.uniform(-1, 1, 5); s.A = size
    def __call__(s, X):
        Y = rot(np.asarray(X, float)-s.sh, -s.th); x, y = Y.T; a, b = math.pi/ms.W, math.pi/ms.H; c = s.c; q = 1+c[0]*np.cos(a*x)+c[1]*np.cos(2*b*y)+c[2]*np.sin(3*a*x+c[3])*np.cos(2*b*y+c[4]); qx = -a*c[0]*np.sin(a*x)+3*a*c[2]*np.cos(3*a*x+c[3])*np.cos(2*b*y+c[4]); qy = -2*b*c[1]*np.sin(2*b*y)-2*b*c[2]*np.sin(3*a*x+c[3])*np.sin(2*b*y+c[4])
        f = np.sin(a*x)**2*np.sin(b*y)**2; fx = a*np.sin(2*a*x)*np.sin(b*y)**2; fy = b*np.sin(a*x)**2*np.sin(2*b*y); return rot(s.A*np.stack([fy*q+f*qy, -(fx*q+f*qx)], 1), s.th)
def make(name):
    fam, seed = name.split(':'); seed = int(seed); r = np.random.default_rng([seed, sum(map(ord, fam))]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); kw = dict(th=u(-.7, .7), sh=(u(.4, 1.6), u(.4, 1.6))); old = None; O = [1]; x = u(1.8, 4.2)
    shape = lambda s=1.: [lambda: hull(r, 3, .75*s, .55*s), lambda: hull(r, 4, .8*s, .5*s), lambda: ell(u(.4, .8)*s, u(.2, .4)*s, u(0, 3)), lambda: rot(ms.bar(0, 0, u(1., 1.7)*s, u(.2, .5)*s), u(-.6, .6))][seed % 4]()
    if fam == 'mid': S = [(low(shape(), x, lg(.02, .3)), mat(lg(5, 200)))]; sc = scene(name, PLAIN, S, **kw)
    elif fam == 'tip':                                                # a corner over the floor, or a block pushed in the room's corner, gaps .001 to .004
        g = lg(.001, .004); P = low(rot(hull(r, 3, .7, .5), u(0, 3)), x, g) if seed % 2 else corner(rot(ms.bar(0, 0, u(.6, 1.2), u(.3, .7)), u(.05, .7)), g); sc = scene(name, PLAIN, [(P, mat(None if seed % 4 < 2 else lg(5, 200)))], **kw)
    elif fam == 'thin':
        t = lg(.03, .2); c = seed % 2; P = low(rot(ms.bar(0, 0, u(1.2, 2.2), t), u(-.08, .08) if seed % 3 else u(-1.4, 1.4)), x, lg(.01, .3)); sc = scene(name, PLAIN, [(P, mat(lg(1, 200), lam=lg(1, 50) if c else None))], O if c else (), **kw)
    elif fam == 'por': sc = scene(name, PLAIN, [(low(shape(1.2), x, lg(.02, .3)), mat(1., k=lg(5, 3e3)))], **kw)
    elif fam == 'swd': R = u(.2, .45); g = lg(.02, .2); P = ms.disc(R+g, R+lg(.02, .2), R) if seed % 2 else ms.drop(ms.disc(x, 0, R), g); sc = scene(name, PLAIN, [swell(P, mat(lg(.3, 30)))], O, **kw)
    elif fam == 'swp': sc = scene(name, PLAIN, [swell(low(shape(), x, lg(.02, .2)), mat(lg(.3, 30), lam=lg(5, 50) if seed % 2 else None), float(r.choice([-1, 1])))], O, **kw)
    elif fam == 'big': P = shape(1.5); P = P-P.mean(0)+[3+u(-.5, .5), 2.25+u(-.3, .3)]; sc = scene(name, PLAIN, [(P, mat(None))], **kw)
    elif fam in ('stp', 'hst'):
        A = [30., 300., 3e3, 1e4][seed % 4]; P = shape() if seed % 3 else rot(ms.bar(0, 0, u(1., 1.6), lg(.03, .1)), u(-.6, .6)); P = low(P, x, lg(.03, .5)); t = u(0, 6.28); g = [math.cos(t), math.sin(t)*.3, u(-1, 1)]; sc = scene(name, PLAIN, [(P, mat(None))], a=A, given=[g], noload=True, **kw); old = Old(sc, r, u(.3, 1.))
        if fam == 'hst':                                              # the past: the same body a little earlier, moved from rest by one step
            d = np.array(rot([g[:2]], kw['th'])[0])*min(.03, 1/A); s0 = scene(name, PLAIN, [(P-np.array(g[:2])*min(.03, 1/A), mat(None))], a=A, given=[g], noload=True, **kw); old = s0
    else: raise KeyError(fam)
    p = np.array(sc['bodies'][0]['poly']); room = np.array(sc['room']); assert ms.inpoly(p, room).all() and area(p) > 0 and segd(p, room).min() > 9e-4, name; return sc, old
if __name__ == '__main__':
    import sys
    for f in 'mid tip thin por swd swp big stp hst'.split():
        for s in range(int(sys.argv[1]), int(sys.argv[2])):
            try: sc, o = make('%s:%d' % (f, s))
            except AssertionError: print('bad', f, s)
