"""Fresh scenes (seat R7SIN), drawn from one seed. get(seed, name, f, **form options) -> scene, facts, prying load or None
names: s0..s23 slotted blocks (r7co2's generator fresh2, unchanged); b0..b11 fins, bent L's, wedge notches, crosses in turn; c0..c5 round-bottomed slots and slots off the grid's direction in turn;
o<n> r7co2's first generator fresh (n % 4: 0 two bodies, 2 bent sheet, 3 post over a soft face); r<k> the reach study: slotted blocks of seed + 1, the k-th with stiffness 300 to 1e5"""
import numpy as np, foot, fresh, fresh2, slot
from fresh2 import *
import shapes as sh_
gen1 = __import__('importlib').util
def first():                                       # fresh.make as r7co2 froze it (fresh2 overwrites the name on import)
    s = gen1.spec_from_file_location('fresh_first', fresh.__file__); m = gen1.module_from_spec(s); s.loader.exec_module(m); return m
F1 = first(); F1.gen = F1.make
def rot(P, a): c, s = np.cos(a), np.sin(a); return np.asarray(P, float)@np.array([[c, s], [-s, c]])
def opened(Pinv, c, y0, y1):                       # both sides of a slot pushed apart, more towards the mouth. Pinv: rest place -> block's own axes
    def load(b):
        def f(x):
            X, Y = b.mp.inv(x); q = Pinv(np.stack([X[0], Y[0]], 1)); a = Pinv(np.array([[1., 0], [0, 1.]]))-Pinv(np.zeros((1, 2))); e = np.stack([a[0, 0]*X[1]+a[1, 0]*Y[1], a[0, 0]*X[2]+a[1, 0]*Y[2]], 1); return e*(np.sign(q[:, 0]-c)*np.clip((q[:, 1]-y0)/(y1-y0), 0, 1))[:, None]
        return f
    return load
def get(seed, name, f=1., **kw):
    k, n = name[0], int(name[1:]); foot_ = lambda *a, **q: foot.Foot(*a, **{**q, **kw}); fresh2.Foot = F1.Foot = foot_
    if k == 'r':
        j = -1
        for m in range(400):
            if 300 < slot.geom(seed+1, m)['mu'] < 1e5:
                j += 1
                if j == n: return get(seed+1, 's%d' % m, f, **kw)
    if k == 's':
        sc, d = fresh2.make(seed, n, f); g = slot.geom(seed, n); assert np.allclose(np.array(g['P']), sc.b[0].sh.poly); c, w, y = g['S'][0]; return sc, dict(kind='slot', gap=d['gap'], mu=d['mu'], rho=d['rho']), opened(lambda q: q, c, y, g['H']/2)
    if k == 'o': sc, d = F1.gen(seed, n, f); return sc, dict(kind=('two', 'odd', 'bent', 'post')[n % 4], gap=round(d['gap'], 4), mu=d['mu'], rho=d['rho']), None
    r = np.random.default_rng([seed, 5000 if k == 'b' else 7000, n]); phi = r.uniform(0, 2*np.pi); mu = 10**r.uniform(1.5, 5); rho = 10**r.uniform(2, 4) if n % 2 == (n//4) % 2 else 0.; off = tuple(r.uniform(0, 1, 2)); th = r.uniform(0, 2*np.pi); C = np.array([4.2, 3.05])+r.uniform(-.2, .2, 2); pry = None
    A, H = r.uniform(1.4, 2.4), r.uniform(.8, 1.4); e = {}
    if k == 'b' and n % 4 == 0: t = r.uniform(.06, .16); m = int(r.integers(2, 6)); s = sh_.rotor(r.uniform(.3, .5), r.uniform(.5, 1.), t, m); e = dict(kind='fins', gap=t, fins=m)
    if k == 'b' and n % 4 == 1:                    # two arms meeting at an inner corner of any angle
        al = np.radians(r.uniform(50, 150)); t = r.uniform(.25, .5); a1, a2 = r.uniform(.8, 1.4, 2); d1 = np.array([1., 0]); d2 = np.array([np.cos(al), np.sin(al)]); n1 = np.array([0, -1.]); n2 = np.array([-np.sin(al), np.cos(al)]); P = np.array([-t/np.sin(al)*(d1+d2), a1*d1+t*n1, a1*d1, 0*d1, a2*d2, a2*d2+t*n2]); P = rot(P-(P.min(0)+P.max(0))/2, phi); s = Shape(P); e = dict(kind='bent L', gap=t, angle=round(float(np.degrees(al))))
    if k == 'b' and n % 4 == 2:                    # wedge-shaped notch
        w = r.uniform(.1, .8); c = r.uniform(-A/2+.45, A/2-.45); w = min(w, 2*(A/2-abs(c)-.12)); y = H/2-r.uniform(.3, .8)*H; P = [[-A/2, -H/2], [A/2, -H/2], [A/2, H/2], [c+w/2, H/2], [c+r.uniform(-.3, .3)*w, y], [c-w/2, H/2], [-A/2, H/2]]; s = Shape(rot(P, phi)); e = dict(kind='wedge', gap=w); pry = opened(lambda q: rot(q, -phi), c, y, H/2)
    if k == 'b' and n % 4 == 3:                    # T: a thin stem on a bar
        t, u = r.uniform(.1, .4, 2); L, S = r.uniform(1.4, 2.4), r.uniform(.6, 1.4); c = r.uniform(-.25, .25)*L; P = np.array([[-L/2, 0], [L/2, 0], [L/2, u], [c+t/2, u], [c+t/2, u+S], [c-t/2, u+S], [c-t/2, u], [-L/2, u]]); s = Shape(rot(P-(P.min(0)+P.max(0))/2, phi)); e = dict(kind='T', gap=min(t, u))
    if k == 'c':                                   # even: round bottom, along the grid; odd: square bottom, slot 15 to 75 degrees off the grid
        w = 10**r.uniform(-2, -.5); c = r.uniform(-A/2+.35, A/2-.35); w = min(w, 2*(A/2-abs(c)-.12)); y = H/2-r.uniform(.3, .8)*H; phi = 0. if n % 2 == 0 else np.radians(r.uniform(15, 75)); a = np.pi*np.arange(1, 16)/16; low = [[c+w/2, y], [c-w/2, y]] if n % 2 else [[c+w/2, y+w/2]]+[[c+w/2*np.cos(q), y+w/2-w/2*np.sin(q)] for q in a]+[[c-w/2, y+w/2]]
        P = [[-A/2, -H/2], [A/2, -H/2], [A/2, H/2], [c+w/2, H/2]]+low+[[c-w/2, H/2], [-A/2, H/2]]; s = Shape(rot(P, phi)); e = dict(kind='off grid' if n % 2 else 'round', gap=w, tilt=round(float(np.degrees(phi)))); pry = opened(lambda q: rot(q, -phi), c, y, H/2)
    e['gap'] = float(e['gap']); return FScene([foot_(s, Rigid(C, th), mu, hb=.5*f, loc=f)], h=f, rho=rho, off=off), dict(**e, mu=[float('%.3g' % mu)], rho=float('%.3g' % rho)), pry
