"""Stuffs written by the scorer; nothing in march.py, carry.py, laws.py is touched.
hurt: a spring that is damaged by its largest stretch and turns the lost stored energy into heat; both stay with the matter. soft0: the same with no damage (must equal Spring). name: Spring whose stiffness is called k, not m"""
import numpy as np, laws as W
class Hurt(W.Spring):
    stores = dict(F='stretch', dam='mass', heat='mass')
    def __init__(s, m, w0, w1): super().__init__(m, 1.); s.w0, s.w1 = w0, w1
    def start(s, X, u): return dict(super().start(X, u), dam=np.zeros(len(X)), heat=np.zeros(len(X)))
    def left(s, v): return s.m*(1-v['dam'])
    def give(s, v, T, G, g, end):
        Fm = np.linalg.solve(np.eye(2)-T/2*G, v['F']); B = s.left(v)[:, None, None]*(Fm@Fm.transpose(0, 2, 1)); t = T/4*(B[:, 0, 0]+B[:, 1, 1]); e = 2*G[:, 0, 0]; q = G[:, 0, 1]+G[:, 1, 0]
        return dict(eta=t*(1+s.e*end), sig=np.stack([B[:, 0, 0]-B[:, 1, 1]-2*t*e, B[:, 0, 1]-t*q], 1))
    def loss(s, v, T, G): return super().loss(v, T, G)*(1-v['dam'])
    def energy(s, v): return .5*s.left(v)*((v['F']**2).sum((1, 2))-2)
    def after(s, v, T): w = .5*((v['F']**2).sum((1, 2))-2); d = np.maximum(v['dam'], 1-np.exp(-np.maximum(w-s.w0, 0)/s.w1)); return dict(dam=d, heat=v['heat']+s.m*(d-v['dam'])*w)
class Named(W.Spring):
    def __init__(s, k): s.k, s.e, s.F0 = k, 1., np.eye(2)
    def give(s, *q): return W.Spring(s.k, 1.).give(*q)
    def loss(s, *q): return W.Spring(s.k, 1.).loss(*q)
    def energy(s, v): return W.Spring(s.k, 1.).energy(v)
def stuff(law, z, c, Own):
    m = z['G']
    if law in ('nameR', 'springR'): return [W.Speed(z['rhos']), W.Rub(z['mu']), Named(m) if law == 'nameR' else W.Spring(m, 1.), Own(c, z['f'])]
    L = dict(hurt=lambda: Hurt(m, .01, .1), soft0=lambda: Hurt(m, 1e9, 1.), name=lambda: Named(m))[law](); return [W.Speed(z['rhos']), L, Own(c, z['f'])]
