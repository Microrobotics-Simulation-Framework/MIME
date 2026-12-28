"""amount c x field stored in the matter from the step before. c: amount per volume and unit of the field"""
from core import Law, Row
class Keep(Law):
    def __init__(s, c, field): s.c, s.f = c, field
    def scale(s, rate): return {s.f: (s.c*rate, 0.)}
    def rows(s, q): return [Row({s.f: q.value(s.f)}, s.c*q.rate, q.old(s.f))] if s.c*q.rate else []
