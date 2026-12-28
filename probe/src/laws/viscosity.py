"""rubbing by the rate of shape change: mu (1 + 2 D:D / g0^2)^((n - 1) / 2). mu: Pa s"""
from lawbase import Law, Row
class Viscosity(Law):
    role = 'dissipation'
    def __init__(s, mu, n=1., g0=.3, field='v'):
        s.mu, s.n, s.g0, s.f = mu, n, g0, field
        if n != 1: s.again = lambda y: (1+sum(a*a for a in y)/g0**2)**((n-1)/2)
    def scale(s, rate): return {s.f: (0., s.mu)}
    def rows(s, q): D = q.slope(s.f); return [Row({s.f: A}, s.mu) for A in (D[0, 0]-D[1, 1], D[0, 1]+D[1, 0], D[0, 0]+D[1, 1])]
