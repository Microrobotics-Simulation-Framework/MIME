"""drag of a skeleton at rest on what flows through it. k: Pa s / m^2"""
from core import Law, Row
class Drag(Law):
    role = 'dissipation'
    def __init__(s, k, field='v'): s.k, s.f = k, field
    def scale(s, rate): return {s.f: (s.k, 0.)}
    def rows(s, q): return [Row({s.f: A}, s.k) for A in q.value(s.f)]
