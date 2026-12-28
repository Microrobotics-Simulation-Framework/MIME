"""Scenes of the card. get(name) -> bodies as dict(P rest outline, mp map, mu, ...). Room 8 x 6."""
import numpy as np
from form import Aff, Bent, Hair
def rect(a, b): return np.array([[-a/2, -b/2], [a/2, -b/2], [a/2, b/2], [-a/2, b/2]])
def disc(R, n=200): t = np.arange(n)*2*np.pi/n; return np.stack([R*np.cos(t), R*np.sin(t)], 1)
def rotor(R=.4, L=.9, t=.08, k=3):                 # hub and k fins: one outline
    o = []; b = np.arcsin(t/2/R)
    for i in range(k):
        a = 2*np.pi*i/k; e = lambda s, q: np.array([s*np.cos(a)-q*np.sin(a), s*np.sin(a)+q*np.cos(a)]); o += [e(R*np.cos(b), -t/2), e(R+L, -t/2), e(R+L, t/2), e(R*np.cos(b), t/2)]
        an = np.linspace(a+b, a+2*np.pi/k-b, 26)[1:-1]; o += [R*np.array([np.cos(q), np.sin(q)]) for q in an]
    return np.array(o)
def B(P, c, mu, th=0., k=None, **kw): return dict(P=np.asarray(P, float), mp=Aff(c, th) if k is None else Bent(c, th, k), mu=mu, **kw)
def get(nm):
    a = nm.split('-'); g = lambda i: float(a[i])
    if a[0] == 'box': return [B(rect(1.6, 1.2), (3.9, 3.1), g(1), .2)]
    if a[0] == 'dfloor': return [B(disc(.8), (3.9, .8+g(1)), 1e6)]
    if a[0] == 'discs': return [B(disc(.8), (3.05, 3.1), 1e6), B(disc(.8), (4.65+g(1), 3.1), 1e6)]
    if a[0] == 'sdisc': return [B(disc(.8), (3.9, .8+g(1)), g(2))]
    if a[0] == 'bars': return [B(rect(2, .3), (3.9, 3.1), 1e6), B(rect(2, .3), (3.9, 3.4+g(1)), 1e6)]
    if a[0] == 'rotor': return [B(rotor(), (3.9, 3.1), g(1), .3)]
    if a[0] == 'bent': return [B(rect(g(1), g(2)), (3.9, 2.4), g(3), .1, 1/g(4))]          # length, thickness, stiffness, radius
    if a[0] == 'hair': q = np.pi*g(1)/2; t = g(2)/2; return [dict(P=np.array([[-2.5, -t], [-q, -t], [q, -t], [2.5, -t], [2.5, t], [q, t], [-q, t], [-2.5, t]]), mp=Hair((4.6, 3.1), .1, g(1)), mu=g(3))]            # radius, thickness, stiffness
    if a[0] == 'mid':                              # thin stiff plate end over a soft block's face, half way along
        return [B(rect(2, 1.2), (3.6, 2.6), g(2)), B(rect(1.6, .3), (4.4+.03, 3.35+g(1)), 1e6)]
    if a[0] == 'slot':                             # width, depth, stiffness: block 2 x 1.2 with a slot from the top
        w, h = g(1)/2, .6-g(2); return [B([[-1, -.6], [1, -.6], [1, .6], [w, .6], [w, h], [-w, h], [-w, .6], [-1, .6]], (3.9, 3.1), g(3), .2, pry=1)]
    if a[0] == 'cut':                              # the same block cut right through: two bodies
        w, l = g(1)/2, 1-g(1)/2; c = np.array([(w+l/2), 0.]); R = np.array([[np.cos(.2), -np.sin(.2)], [np.sin(.2), np.cos(.2)]]); return [B(rect(l, 1.2), R@(e*c)+[3.9, 3.1], g(2), .2, pry=e) for e in (-1, 1)]
    if a[0] == 'solid': return [B(rect(2, 1.2), (3.9, 3.1), g(1), .2, pry=1)]
    if a[0] == 'lone': return [B(rect(2, 1.2), (3.6, 2.6), g(1))]
    raise KeyError(nm)
