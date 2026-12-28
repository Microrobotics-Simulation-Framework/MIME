"""drag between two motions at one place: what flows through (total) and the skeleton. k: Pa s / m^2"""
from lawbase import Law, Row
class Sieve(Law):
    role = 'dissipation'
    def __init__(s, k, total, frame): s.k, s.a, s.b = k, total, frame
    def scale(s, rate): return {s.a: (s.k, 0.), s.b: (s.k, 0.)}
    def rows(s, q): return [Row({s.a: A, s.b: -B}, s.k) for A, B in zip(q.value(s.a), q.value(s.b))]
