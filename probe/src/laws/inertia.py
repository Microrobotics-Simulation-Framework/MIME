"""momentum kept from the step before. rho: kg / m^3"""
from core import Law, Row
class Inertia(Law):
    def __init__(s, rho, field='v'): s.rho, s.f = rho, field
    def scale(s, rate): return {s.f: (s.rho*rate, 0.)}
    def rows(s, q): return [Row({s.f: A}, s.rho*q.rate, w) for A, w in zip(q.value(s.f), q.old(s.f))] if s.rho*q.rate else []
