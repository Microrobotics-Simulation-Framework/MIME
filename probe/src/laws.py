"""What a stuff declares. No law names another or the body it sits in. All weights and densities per REST volume: mass a point is fixed, so the density is rho / det F by itself.
Stored law: energy = half k |y(state)|^2; rate(q) = rows of dy/dt in the unknown speeds. Rub: dissipation half w |rows|^2. wants: 'rest' = velocity functions that may change volume.
q: U[c] speeds, L[c][d] slopes d u_c / d x_d (rows in the unknowns), F stretch at the middle of the step, J its det, X rest place"""
import numpy as np, scipy.sparse as sp
d = sp.diags
class Law: wants = (); stores = False; k = 0.
class Speed(Law):
    """momentum. rho: density at rest"""
    stores = True
    def __init__(s, rho): s.k = rho
    def y(s, z): return [z['u'][:, 0], z['u'][:, 1]]
class Shape(Law):
    """energy G/2 (|F|^2 - 2 det F)"""
    stores = True
    def __init__(s, G): s.k = G
    def y(s, z): F = z['F']; return [F[:, 0, 0]-F[:, 1, 1], F[:, 0, 1]+F[:, 1, 0]]
    def rate(s, q): a = lambda i, j: d(q.F[:, 0, j])@q.L[i][0]+d(q.F[:, 1, j])@q.L[i][1]; return [a(0, 0)-a(1, 1), a(0, 1)+a(1, 0)]
class Volume(Law):
    """energy K/2 (det F - 1)^2. K: number or function of the rest place"""
    stores = True; wants = ('rest',)
    def __init__(s, K): s.k = K
    def y(s, z): F = z['F']; return [F[:, 0, 0]*F[:, 1, 1]-F[:, 0, 1]*F[:, 1, 0]-1]
    def rate(s, q): return [d(q.J)@(q.L[0][0]+q.L[1][1])]
class Rub(Law):
    def __init__(s, mu): s.mu = mu
    def rows(s, q): return s.mu*q.J, [q.L[0][0]-q.L[1][1], q.L[0][1]+q.L[1][0], q.L[0][0]+q.L[1][1]]
class Push(Law):
    """push per rest volume"""
    def __init__(s, f): s.f = f
