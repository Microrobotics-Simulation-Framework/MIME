"""Shapes and scenes for the plane bench. A scene name: SHAPE-MOTION, SHAPE = box | rbR (box with edges rounded by R) | sqN (|x|^N + |y|^N = 1) | dsc | rnd shapes 'fK' (drawn, see fresh), MOTION = go | turn.
All bodies about 2 x 1.6 in a room 5 x 4; soft start over .4."""
import numpy as np, scenes as Z
ROOM = [[0., 0.], [5., 0.], [5., 4.], [0., 4.]]
def cen(P):
    P = np.array(P, float); q = np.roll(P, -1, 0); c = P[:, 0]*q[:, 1]-q[:, 0]*P[:, 1]; return P-((P+q)*c[:, None]).sum(0)/(3*c.sum())
def rbox(lx, ly, r, k=5):
    o = []
    for i, (sx, sy) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1))):
        a0 = -np.pi/2+i*np.pi/2
        for a in a0+np.pi/2*np.arange(k+1)/k: o.append([sx*(lx/2-r)+r*np.cos(a), sy*(ly/2-r)+r*np.sin(a)])
    return o
def squir(n, k=32):
    t = 2*np.pi*(np.arange(k)+.5)/k; c, s = np.cos(t), np.sin(t); r = (abs(c)**n+abs(s)**n)**(-1/n); return np.stack([r*c, r*s], 1).tolist()
def shape(s):
    if s == 'box': return Z.rect(2., 1.6)
    if s == 'dsc': return squir(2)
    if s[:2] == 'rb': return rbox(2., 1.6, float(s[2:]))
    if s[:2] == 'sq': return squir(float(s[2:]))
    if s[0] == 'f': return fresh(int(s[1:]))[0]
    raise ValueError(s)
def fresh(seed):
    """a drawn body and its motion: polygon of 3 to 6 corners, a notched box, a slab, a rounded box or an oval; way, speed and turn drawn"""
    r = np.random.default_rng(seed); u = lambda a, b: round(float(r.uniform(a, b)), 3); k = int(r.integers(5))
    if k == 0:
        n = int(r.integers(3, 7)); a = np.sort(2*np.pi*(np.arange(n)+r.uniform(-.25, .25, n))/n); P = [[u(.85, 1.1)*np.cos(x), u(.85, 1.1)*np.sin(x)] for x in a]
    elif k == 1: a, b, c, d = u(1.7, 2.1), u(1.5, 1.9), u(.5, .9), u(.5, .8); P = [[0, 0], [a, 0], [a, b-d], [a-c, b-d], [a-c, b], [0, b]]
    elif k == 2: P = Z.rect(u(1.7, 2.1), u(.6, 1.))
    elif k == 3: P = rbox(u(1.7, 2.1), u(1.2, 1.7), u(.15, .5))
    else: a, b = u(.8, 1.05), u(.5, .8); P = [[a*np.cos(z), b*np.sin(z)] for z in 2*np.pi*(np.arange(32)+.5)/32]
    return cen(P).tolist(), k, u(-1.5, 1.5), u(.7, 1.), u(-1.5, 1.5)
def scene(n, rho):
    if '-' not in n: return Z.scene(n, rho)
    s, m = n.split('-'); P = shape(s); ram = ['ramp', .4]; th = 0.
    if s[0] == 'f': _, k, th, v, w = fresh(int(s[1:])); V = dict(go=(v, 0, 0), turn=(0, 0, 2*np.sign(w)), both=(v, 0, w))[m]
    else: V = dict(go=(1, 0, 0), turn=(0, 0, 2.))[m]
    c = (2.4, 2.07) if m == 'turn' else (1.9, 2.07)
    return dict(name=n, room=ROOM, T=.6, start='rest', rho=float(rho), bodies=[Z.told(P, c, th, V, ram)], what='')
